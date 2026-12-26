#!/usr/bin/env python3
"""
sim/simulate.py - Discrete-event CPU simulator for the biomimetic hierarchical
memory + atomized weight-loading architecture (defensive publication prior art).

Models:
  * PCIe 3.0 x16 host->device link (HP Z640) as a single copy engine, FIFO,
    with demand-transfer preemption over queued prefetches.
  * 16 GB VRAM (Intel Arc B50): always-resident hot set ("VNC") + circular
    cold buffer + compute reserve.
  * Token stream: Markov topic chain, Zipf top-k expert routing, Zipf
    within-expert unit (neuron-group) activation, Gumbel-top-k sampling.
  * Policies:
      - baseline: monolithic expert blocks, exact LRU, no prefetch, no veto.
      - proposed: atomized chunks, weighted LFRU eviction, lookahead prefetch
        with relative threshold gamma_fetch and a noisy topic predictor,
        GABA-like veto with threshold epsilon_conf.

Units are decimal: MB = 1e6 bytes, GB = 1000 MB, time in ms.
Bandwidth: 1 GB/s == 1 MB/ms, therefore mb_per_ms == pcie_gbps.
"""
from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from dataclasses import dataclass, asdict, field, replace

import numpy as np

from fly_router import FlyRouter

GB = 1000.0  # MB per GB (decimal, keeps bandwidth math trivial)


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
@dataclass
class Config:
    # --- hardware ---
    pcie_gbps: float = 12.5        # effective GB/s, PCIe 3.0 x16 (Z640)
    vram_gb: float = 16.0          # Arc B50
    compute_reserve_gb: float = 4.0
    t_compute_ms: float = 3.0      # compute of the resident path per token

    # --- model ---
    n_experts: int = 256
    units_per_expert: int = 64
    unit_mb: float = 1.0
    top_k: int = 2
    units_active: int = 4          # units demanded per active expert
    zipf_expert: float = 1.1
    zipf_unit: float = 1.3
    n_topics: int = 16
    topic_persist: float = 0.70
    topic_boost: float = 5.0

    # --- stratification (shared by both policies: profiling is common) ---
    hot_gb: float = 4.0            # resident hot experts (VNC)
    cache_gb: float = 4.0          # cold circular buffer in VRAM

    # --- proposed policy ---
    policy: str = "proposed"       # baseline | proposed
    chunk_units: int = 4           # units per transfer/cache block
    tiered: bool = False           # mid experts chunked at mid_chunk_units
    mid_chunk_units: int = 16
    alpha: float = 1.0             # LFRU: frequency weight
    beta: float = 1.0              # LFRU: recency weight
    delta: float = 1.0             # LFRU: transfer-cost penalty
    prefetch: bool = True
    lookahead: int = 4             # tokens of prefetch horizon
    gamma: float = 0.05            # gamma_fetch, relative to max chunk prob
    prefetch_margin: float = 0.5   # budget = margin * expected cold demand
    sigma: float = 1.0             # predictor noise (log space)
    veto: bool = True
    epsilon: float = 0.25          # epsilon_conf on the VNC impurity proxy
    sample_k: int = 64             # sampled-eviction fanout for LFRU

    # --- biomimetic strata (Drosophila hybrid control plane) ---
    aferent_gb: float = 1.0        # Estrato Aferente: embeddings + first
    #                               # projection, permanently resident in VRAM
    router: str = "oracle"         # prefetch predictor: oracle | fly
    n_kc: int = 2048               # Kenyon cells (Cuerpo Fungiforme)
    kc_sparsity: float = 0.07      # simultaneous KC activity (< 5-10%)
    memory_bank: int = 64          # recent KC codes -> familiarity/novelty
    n_domains: int = 2048           # MBON winner-take-all domain units
    novelty_scale: float = 0.5     # how much novelty widens gamma_fetch
    mb_readout: str = "counts"     # counts | kernel | both (associative bank)
    mb_smooth: float = 0.0         # decay of the recent-domain blend (0 = off)

    # --- run ---
    tokens: int = 30000
    seed: int = 7

    @property
    def expert_mb(self) -> float:
        return self.units_per_expert * self.unit_mb

    @property
    def n_hot(self) -> int:
        return int(self.hot_gb * GB // self.expert_mb)


# --------------------------------------------------------------------------
# Workload model
# --------------------------------------------------------------------------
def zipf(n: int, a: float) -> np.ndarray:
    w = np.arange(1, n + 1, dtype=np.float64) ** (-a)
    return w / w.sum()


def build_model(cfg: Config, rng: np.random.Generator) -> dict:
    E, U, S = cfg.n_experts, cfg.units_per_expert, cfg.n_topics
    base_e = zipf(E, cfg.zipf_expert)
    unit_w = zipf(U, cfg.zipf_unit)
    P_U_E = np.tile(unit_w, (E, 1))                     # (E, U)

    # topic affinity: each expert has exactly one dominant topic -> the
    # marginal over topics stays proportional to base_e (hot = rank order).
    dominant = rng.integers(0, S, size=E)
    boost = np.ones((S, E))
    boost[dominant, np.arange(E)] += cfg.topic_boost
    P_E_S = base_e[None, :] * boost
    P_E_S /= P_E_S.sum(axis=1, keepdims=True)           # (S, E)

    # p(unit | topic)
    p_unit_topic = P_E_S[:, :, None] * P_U_E[None, :, :]  # (S, E, U)

    n_hot = cfg.n_hot
    hot_experts = np.arange(n_hot)

    return {
        "P_E_S": P_E_S,
        "P_U_E": P_U_E,
        "p_unit_topic": p_unit_topic,
        "hot_experts": hot_experts,
        "base_e": base_e,
    }


_SEQ_CACHE: dict = {}


def generate_sequence(cfg: Config, model: dict, rng: np.random.Generator):
    """Pre-generate the full token sequence (same workload for every policy)."""
    key = (cfg.tokens, cfg.seed, cfg.n_experts, cfg.units_per_expert,
           cfg.top_k, cfg.units_active, cfg.zipf_expert, cfg.zipf_unit,
           cfg.n_topics, cfg.topic_persist, cfg.topic_boost)
    if key in _SEQ_CACHE:
        return _SEQ_CACHE[key]

    T, E, U, S = cfg.tokens, cfg.n_experts, cfg.units_per_expert, cfg.n_topics
    P_E_S, P_U_E = model["P_E_S"], model["P_U_E"]

    # topic Markov chain (sticky)
    topics = np.empty(T, dtype=np.int32)
    topics[0] = rng.integers(S)
    same = rng.random(T - 1) < cfg.topic_persist
    for t in range(1, T):
        topics[t] = topics[t - 1] if same[t - 1] else rng.integers(S)

    # Gumbel-top-k: exact sampling without replacement from categorical
    g1 = -np.log(-np.log(rng.random((T, E))))
    scores = np.log(P_E_S[topics]) + g1                  # (T, E)
    experts = np.argpartition(-scores, cfg.top_k, axis=1)[:, :cfg.top_k]

    g2 = -np.log(-np.log(rng.random((T, cfg.top_k, U))))
    sc2 = np.log(P_U_E[experts]) + g2                    # (T, k, U)
    units = np.argpartition(-sc2, cfg.units_active, axis=2)[:, :, :cfg.units_active]
    # promote to global unit ids: expert_id * units_per_expert + within-expert id
    units = experts[:, :, None] * U + units

    seq = {
        "topics": topics,
        "experts": experts.astype(np.int32),
        "units": units.astype(np.int32),                 # global unit ids
    }
    if len(_SEQ_CACHE) < 8:
        _SEQ_CACHE[key] = seq
    return seq


def predicted_topics(cfg: Config, topics: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Noisy L-step-ahead topic prediction: argmax_s [log P^L[s_t, s] + N(0, sigma)]."""
    S = cfg.n_topics
    p = cfg.topic_persist
    c = (1.0 - p) / (S - 1)
    P = np.full((S, S), c)
    np.fill_diagonal(P, p)
    PL = np.linalg.matrix_power(P, max(cfg.lookahead, 1))
    noise = rng.normal(0.0, cfg.sigma, size=(cfg.tokens, S))
    return np.argmax(np.log(PL)[topics] + noise, axis=1).astype(np.int32)


# --------------------------------------------------------------------------
# Transfer queue (single copy engine, FIFO, demand preemption)
# --------------------------------------------------------------------------
class TransferQueue:
    def __init__(self, mb_per_ms: float):
        self.mb_per_ms = mb_per_ms
        self.entries: list[dict] = []
        self.inflight: dict[int, dict] = {}

    def recalc(self, now: float) -> None:
        cursor = now
        for e in self.entries:
            if e["cancelled"]:
                continue
            if e["end"] <= now:
                continue
            if e["start"] < now:
                cursor = max(cursor, e["end"])   # running transfer, frozen
                continue
            s = max(cursor, e["not_before"])
            e["start"] = s
            e["end"] = s + e["mb"] / self.mb_per_ms
            cursor = e["end"]

    def enqueue(self, chunk: int, mb: float, kind: str, now: float,
                preempt: bool = False) -> dict | None:
        e = {"chunk": chunk, "mb": mb, "kind": kind, "not_before": now,
             "start": now, "end": now + mb / self.mb_per_ms,
             "cancelled": False, "done": False}
        if preempt:
            idx = len(self.entries)
            for i, x in enumerate(self.entries):
                if not x["cancelled"] and x["start"] >= now:
                    idx = i
                    break
            self.entries.insert(idx, e)
        else:
            self.entries.append(e)
        self.inflight[chunk] = e
        self.recalc(now)
        return e

    def cancel_pending_prefetch(self, now: float) -> float:
        saved = 0.0
        for e in self.entries:
            if e["kind"] == "prefetch" and not e["cancelled"] and not e["done"] \
                    and e["start"] >= now:
                e["cancelled"] = True
                saved += e["mb"]
                self.inflight.pop(e["chunk"], None)
        if saved:
            self.recalc(now)
        return saved

    def collect_done(self, now: float) -> list[dict]:
        done = []
        for e in self.entries:
            if not e["done"] and not e["cancelled"] and e["end"] <= now:
                e["done"] = True
                done.append(e)
                self.inflight.pop(e["chunk"], None)
        if done:
            self.entries = [e for e in self.entries
                            if not (e["done"] or e["cancelled"])]
        return done

    def pending_prefetch_mb(self, now: float) -> float:
        return sum(e["mb"] for e in self.entries
                   if e["kind"] == "prefetch" and not e["cancelled"]
                   and not e["done"] and e["start"] >= now)


# --------------------------------------------------------------------------
# Policies
# --------------------------------------------------------------------------
class BaselineCache:
    """Monolithic experts, exact LRU, byte capacity in MB."""

    def __init__(self, cfg: Config, q: TransferQueue, stats: dict):
        self.cfg, self.q, self.stats = cfg, q, stats
        self.cap = cfg.cache_gb * GB
        self.lru: OrderedDict[int, dict] = OrderedDict()
        self.total = 0.0
        self.evicted_at: dict[int, float] = {}

    def chunk_of(self, unit: int) -> int:
        return unit // self.cfg.units_per_expert

    def resident(self, chunk: int) -> bool:
        return chunk in self.lru

    def touch(self, chunk: int, now: float) -> None:
        meta = self.lru.pop(chunk)
        meta["freq"] += 1
        meta["last"] = now
        if meta["pref"] and not meta["used"]:
            meta["used"] = True
            self.stats["prefetch_used"] += 1
        meta["used"] = True
        self.lru[chunk] = meta

    def insert(self, e: dict, now: float) -> None:
        chunk = e["chunk"]
        if chunk in self.lru:
            self.touch(chunk, now)
            return
        while self.total + self.cfg.expert_mb > self.cap and self.lru:
            victim, meta = self.lru.popitem(last=False)
            self.total -= self.cfg.expert_mb
            self.evicted_at[victim] = now
            if meta["pref"] and not meta["used"]:
                self.stats["prefetch_wasted_mb"] += self.cfg.expert_mb
        self.lru[chunk] = {"freq": 1 if e["kind"] == "demand" else 0,
                           "last": now, "used": e["kind"] == "demand",
                           "pref": e["kind"] == "prefetch"}
        self.total += self.cfg.expert_mb
        if chunk in self.evicted_at and now - self.evicted_at[chunk] < 200.0:
            self.stats["thrash"] += 1

    def evict_for(self, mb: float, now: float) -> None:
        while self.total + mb > self.cap and self.lru:
            victim, meta = self.lru.popitem(last=False)
            self.total -= self.cfg.expert_mb
            self.evicted_at[victim] = now
            if meta["pref"] and not meta["used"]:
                self.stats["prefetch_wasted_mb"] += self.cfg.expert_mb


class ProposedCache:
    """Atomized chunks + weighted LFRU with sampled eviction."""

    def __init__(self, cfg: Config, q: TransferQueue, stats: dict,
                 unit_chunk: np.ndarray, chunk_mb: np.ndarray):
        self.cfg, self.q, self.stats = cfg, q, stats
        self.unit_chunk = unit_chunk
        self.chunk_mb = chunk_mb
        self.cap = cfg.cache_gb * GB
        self.res: dict[int, dict] = {}
        self.total = 0.0
        self.evicted_at: dict[int, float] = {}
        self.keys: list[int] = []        # resident chunk ids (swap-remove)
        self.pos: dict[int, int] = {}    # chunk -> index in keys
        self.rng = np.random.default_rng(cfg.seed + 7)
        # hot counters for the vectorized utility (LFRU)
        n = len(chunk_mb)
        self.freq = np.zeros(n, dtype=np.float64)
        self.last = np.zeros(n, dtype=np.float64)

    def chunk_of(self, unit: int) -> int:
        return int(self.unit_chunk[unit])

    def resident(self, chunk: int) -> bool:
        return chunk in self.res

    def touch(self, chunk: int, now: float) -> None:
        meta = self.res[chunk]
        self.freq[chunk] += 1.0
        self.last[chunk] = now
        if meta["pref"] and not meta["used"]:
            meta["used"] = True
            self.stats["prefetch_used"] += 1
        meta["used"] = True

    def _u_vec(self, cand: np.ndarray, now: float) -> np.ndarray:
        a, b, d = self.cfg.alpha, self.cfg.beta, self.cfg.delta
        f = np.minimum(self.freq[cand] / 64.0, 1.0)
        r = np.exp(-(now - self.last[cand]) / 500.0)
        c = self.chunk_mb[cand] / self.cfg.expert_mb
        return a * f + b * r - d * c

    def insert(self, e: dict, now: float) -> None:
        chunk = e["chunk"]
        mb = float(self.chunk_mb[chunk])
        if chunk in self.res:
            self.touch(chunk, now)
            return
        self.evict_for(mb, now)
        if chunk in self.evicted_at and now - self.evicted_at[chunk] < 200.0:
            self.stats["thrash"] += 1
        self.res[chunk] = {"used": e["kind"] == "demand",
                           "pref": e["kind"] == "prefetch"}
        self.freq[chunk] = 1.0 if e["kind"] == "demand" else 0.0
        # recency counts from the last USE, not from arrival: an unused
        # prefetch is born old -> LFRU evicts it before any used chunk
        self.last[chunk] = now if e["kind"] == "demand" else now - 1500.0
        self.pos[chunk] = len(self.keys)
        self.keys.append(chunk)
        self.total += mb

    def evict_for(self, mb: float, now: float) -> None:
        cfg = self.cfg
        while self.total + mb > self.cap and self.keys:
            # sampled eviction: min-U among sample_k random residents
            n = len(self.keys)
            if n > cfg.sample_k:
                idx = self.rng.choice(n, size=cfg.sample_k, replace=False)
                cand = np.fromiter((self.keys[i] for i in idx),
                                   dtype=np.int64, count=cfg.sample_k)
            else:
                cand = np.fromiter(self.keys, dtype=np.int64, count=n)
            victim = int(cand[int(np.argmin(self._u_vec(cand, now)))])
            meta = self.res.pop(victim)
            i = self.pos.pop(victim)
            last = self.keys.pop()
            if i < len(self.keys):          # swap-remove
                self.keys[i] = last
                self.pos[last] = i
            self.total -= float(self.chunk_mb[victim])
            self.evicted_at[victim] = now
            if meta["pref"] and not meta["used"]:
                self.stats["prefetch_wasted_mb"] += float(self.chunk_mb[victim])


# --------------------------------------------------------------------------
# Chunking maps
# --------------------------------------------------------------------------
def build_chunk_map(cfg: Config, model: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns (unit_chunk, chunk_mb, eligible_unit_mask, exp_of_chunk).

    Hot experts are excluded (resident in the VNC stratum). Non-hot experts are
    split into uniform chunks, or into mid/tail tiers when --tiered.
    """
    E, U = cfg.n_experts, cfg.units_per_expert
    n_hot = cfg.n_hot
    unit_chunk = np.full(E * U, -1, dtype=np.int64)
    chunk_units_list: list[int] = []
    chunk_id = 0
    for e in range(n_hot, E):
        if cfg.policy == "baseline":
            cu = U
        elif cfg.tiered and e < n_hot + (E - n_hot) // 2:
            cu = cfg.mid_chunk_units
        else:
            cu = cfg.chunk_units
        for s in range(0, U, cu):
            lo = e * U + s
            hi = min(lo + cu, e * U + U)
            unit_chunk[lo:hi] = chunk_id
            chunk_units_list.append(hi - lo)
            chunk_id += 1
    chunk_mb = np.asarray(chunk_units_list, dtype=np.float64) * cfg.unit_mb
    eligible = unit_chunk >= 0
    # global expert id of each chunk (units of a chunk share their expert)
    units_el = np.nonzero(eligible)[0]                   # ascending
    first = np.searchsorted(unit_chunk[units_el], np.arange(len(chunk_mb)))
    exp_of_chunk = (units_el[first] // U).astype(np.int64)
    return unit_chunk, chunk_mb, eligible, exp_of_chunk


def chunk_probs(cfg: Config, model: dict, unit_chunk: np.ndarray,
                eligible: np.ndarray) -> np.ndarray:
    """p(chunk | topic) aggregated over eligible units, shape (S, n_chunks)."""
    S = cfg.n_topics
    n_chunks = int(unit_chunk[eligible].max()) + 1
    idx = unit_chunk[eligible]
    out = np.zeros((S, n_chunks), dtype=np.float64)
    for s in range(S):
        w = model["p_unit_topic"][s].reshape(-1)[eligible]
        out[s] = np.bincount(idx, weights=w, minlength=n_chunks)
    return out


# --------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------
def simulate(cfg: Config, seq: dict | None = None, model: dict | None = None,
             pred_topics: np.ndarray | None = None) -> dict:
    rng = np.random.default_rng(cfg.seed + 101)
    # VRAM fit: aferent + hot(VNC) + cache + compute reserve must fit in vram.
    # The cold buffer absorbs any overflow (reported as cache_gb_requested).
    cache_gb_requested = cfg.cache_gb
    fit = max(0.0, cfg.vram_gb - cfg.aferent_gb - cfg.hot_gb - cfg.compute_reserve_gb)
    if cache_gb_requested > fit:
        cfg = replace(cfg, cache_gb=fit)
    if model is None:
        model = build_model(cfg, np.random.default_rng(cfg.seed))
    if seq is None:
        seq = generate_sequence(cfg, model, np.random.default_rng(cfg.seed))
    if pred_topics is None:
        pred_topics = predicted_topics(
            cfg, seq["topics"], np.random.default_rng(cfg.seed + 55))

    unit_chunk, chunk_mb, eligible, exp_of_chunk = build_chunk_map(cfg, model)
    p_chunk = chunk_probs(cfg, model, unit_chunk, eligible) if cfg.policy == "proposed" else None
    pref_cmax = None
    if p_chunk is not None:
        pref_cmax = p_chunk.max(axis=1)

    # Cuerpo Fungiforme router (realizable, no access to the latent topic)
    fly = None
    if cfg.policy == "proposed" and cfg.router == "fly":
        fly = FlyRouter(cfg, exp_of_chunk, np.random.default_rng(cfg.seed + 313))

    mb_per_ms = cfg.pcie_gbps          # 1 GB/s == 1 MB/ms
    q = TransferQueue(mb_per_ms)
    stats = dict(hits_hot=0, hits_res=0, covered=0, misses=0,
                 prefetch_wasted_mb=0.0, demand_mb=0.0, prefetch_mb=0.0,
                 saved_veto_mb=0.0, thrash=0, evictions=0, reflex=0,
                 prefetch_issued=0, prefetch_used=0)
    cache = (BaselineCache(cfg, q, stats) if cfg.policy == "baseline"
             else ProposedCache(cfg, q, stats, unit_chunk, chunk_mb))

    hot = set(int(x) for x in model["hot_experts"])
    n_units = cfg.n_experts * cfg.units_per_expert
    stall_total = 0.0
    now = 0.0
    T = cfg.tokens
    dem_total = 0
    prefetch_budget_used = 0
    novelty_sum = 0.0
    cold_rate = 1.0                # EMA of demanded cold chunks per token
    mean_chunk_mb = float(chunk_mb.mean()) if len(chunk_mb) else cfg.expert_mb

    units_seq = seq["units"]
    experts_seq = seq["experts"]

    for t in range(T):
        # 0) completed transfers -> cache
        for e in q.collect_done(now):
            cache.insert(e, now)

        demand_units = units_seq[t].reshape(-1)
        dem_total += demand_units.size

        # 0.5) Cuerpo Fungiforme: code the *observable* expert activation of
        # this token (multi-hot over experts) -> domain, novelty
        dom, nov, score = None, None, None
        if fly is not None:
            x = np.zeros(cfg.n_experts, dtype=np.float32)
            x[experts_seq[t]] = 1.0
            dom, nov = fly.predict(x)
            novelty_sum += nov

        # 1) veto (GABA-like): VNC impurity proxy H = 1 - hot_demand_fraction
        if cfg.policy == "proposed" and cfg.veto:
            hot_frac = np.mean([int(u // cfg.units_per_expert) in hot
                                for u in demand_units])
            if (1.0 - hot_frac) < cfg.epsilon:
                stats["reflex"] += 1
                stats["saved_veto_mb"] += q.cancel_pending_prefetch(now)

        # 2) resolve demand
        needed: dict[int, float] = {}
        dem_chunks: list[int] = []
        for u in demand_units:
            e_id = int(u) // cfg.units_per_expert
            if e_id in hot:
                stats["hits_hot"] += 1
                continue
            ch = cache.chunk_of(int(u))
            if cfg.policy == "proposed":
                dem_chunks.append(ch)
            if cache.resident(ch):
                cache.touch(ch, now)
                stats["hits_res"] += 1
                continue
            ent = q.inflight.get(ch)
            if ent is not None and not ent["cancelled"]:
                if ent["kind"] == "prefetch":
                    stats["covered"] += 1
                else:
                    stats["misses"] += 1
                needed[ch] = ent["end"]
                continue
            # absent -> demand transfer (preempts queued prefetches)
            mb = (cfg.expert_mb if cfg.policy == "baseline"
                  else float(chunk_mb[ch]))
            stats["misses"] += 1
            stats["demand_mb"] += mb
            ent = q.enqueue(ch, mb, "demand", now, preempt=True)
            cache.evict_for(mb, now)       # free capacity up-front
            needed[ch] = ent["end"]

        q.recalc(now)
        stall = max([end - now for end in needed.values()] + [0.0])
        stall_total += stall

        # 2.5) causal bookkeeping: distinct cold chunks demanded this token
        # feed the MB hierarchical counts and the expected-demand EMA that
        # sizes the prefetch budget (never more than margin x future demand)
        if cfg.policy == "proposed":
            if dem_chunks:
                dem_chunks = sorted(set(dem_chunks))
            cold_rate += 0.02 * (len(dem_chunks) - cold_rate)
        if fly is not None:
            fly.commit([int(exp_of_chunk[c]) for c in dem_chunks])
            fly.update_counts(dem_chunks)
            score = fly.score(int(dom))

        # 3) lookahead prefetch (relative threshold gamma_fetch)
        if cfg.policy == "proposed" and cfg.prefetch and p_chunk is not None:
            if fly is not None:
                # Mushroom Body: p(chunk | domain), novelty widens gamma_fetch
                row = score
                thr = fly.gamma_effective(nov) * float(row.max())
            else:
                # Oracle upper bound: noisy latent-topic argmax
                s_hat = int(pred_topics[t])
                row = p_chunk[s_hat]
                thr = cfg.gamma * pref_cmax[s_hat]
            cand = np.flatnonzero(row >= thr)
            order = cand[np.argsort(-row[cand])]
            bw_window_mb = cfg.lookahead * cfg.t_compute_ms * 0.8 * mb_per_ms
            dem_cap_mb = cold_rate * cfg.lookahead * cfg.prefetch_margin * mean_chunk_mb
            dem_cap_mb = max(dem_cap_mb, mean_chunk_mb)   # granularity floor: >=1 chunk
            budget_mb = min(bw_window_mb, dem_cap_mb) - q.pending_prefetch_mb(now)
            if budget_mb > 0 and order.size:
                scanned = 0
                for ci in order:
                    ci = int(ci)
                    if scanned >= 512:
                        break
                    scanned += 1
                    mb = float(chunk_mb[ci])
                    if mb > budget_mb:
                        break
                    if cache.resident(ci) or ci in q.inflight:
                        continue
                    q.enqueue(ci, mb, "prefetch", now, preempt=False)
                    stats["prefetch_mb"] += mb
                    stats["prefetch_issued"] += 1
                    budget_mb -= mb
                    prefetch_budget_used += 1

        # 4) advance time
        now += cfg.t_compute_ms + stall

    # end-of-run: pending prefetches never used count as waste
    for e in q.entries:
        if e["kind"] == "prefetch" and not e["cancelled"] and not e["done"]:
            pass  # never inserted -> not counted as resident waste

    dems = float(dem_total)
    served = stats["hits_hot"] + stats["hits_res"] + stats["covered"]
    tokens_per_s = 1000.0 / (cfg.t_compute_ms + stall_total / T)
    return {
        **asdict(cfg),
        "expert_mb": cfg.expert_mb,
        "n_hot_experts": cfg.n_hot,
        "hit_rate": served / dems,
        "hit_rate_resident_only": (stats["hits_hot"] + stats["hits_res"]) / dems,
        "hot_share": stats["hits_hot"] / dems,
        "prefetch_coverage": stats["covered"] / dems,
        "stall_ms_per_token": stall_total / T,
        "stall_ms_per_1k": stall_total / T * 1000.0,
        "tokens_per_s_est": tokens_per_s,
        "demand_mb_per_token": stats["demand_mb"] / T,
        "prefetch_mb_per_token": stats["prefetch_mb"] / T,
        "prefetch_wasted_mb": stats["prefetch_wasted_mb"],
        "prefetch_wasted_pct": (100.0 * stats["prefetch_wasted_mb"] / stats["prefetch_mb"]
                                if stats["prefetch_mb"] else 0.0),
        "saved_veto_mb": stats["saved_veto_mb"],
        "reflex_rate": stats["reflex"] / T,
        "thrash": stats["thrash"],
        "prefetch_issued": stats["prefetch_issued"],
        "prefetch_usefulness": (stats["prefetch_used"] / stats["prefetch_issued"]
                                if stats["prefetch_issued"] else 0.0),
        "cache_gb_requested": cache_gb_requested,
        "cold_chunks_per_token": cold_rate,
        "mean_novelty": (novelty_sum / T) if fly is not None else None,
        "mb_count_updates": fly.n_count_updates if fly is not None else 0,
    }


def run(cfg: Config) -> dict:
    model = build_model(cfg, np.random.default_rng(cfg.seed))
    seq = generate_sequence(cfg, model, np.random.default_rng(cfg.seed))
    pred = predicted_topics(cfg, seq["topics"], np.random.default_rng(cfg.seed + 55))
    return simulate(cfg, seq=seq, model=model, pred_topics=pred)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["baseline", "proposed"], default="proposed")
    ap.add_argument("--chunk-units", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=30000)
    ap.add_argument("--cache-gb", type=float, default=4.0)
    ap.add_argument("--gamma", type=float, default=0.05)
    ap.add_argument("--prefetch-margin", type=float, default=0.5)
    ap.add_argument("--lookahead", type=int, default=4)
    ap.add_argument("--epsilon", type=float, default=0.25)
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--no-prefetch", action="store_true")
    ap.add_argument("--no-veto", action="store_true")
    ap.add_argument("--tiered", action="store_true")
    ap.add_argument("--zipf", type=float, default=1.1)
    ap.add_argument("--router", choices=["oracle", "fly"], default="oracle")
    ap.add_argument("--n-kc", type=int, default=2048)
    ap.add_argument("--kc-sparsity", type=float, default=0.07)
    ap.add_argument("--novelty-scale", type=float, default=0.5)
    ap.add_argument("--aferent-gb", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    cfg = Config(policy=a.mode, chunk_units=a.chunk_units, tokens=a.tokens,
                 cache_gb=a.cache_gb, gamma=a.gamma, lookahead=a.lookahead,
                 prefetch_margin=a.prefetch_margin,
                 epsilon=a.epsilon, sigma=a.sigma,
                 prefetch=not a.no_prefetch, veto=not a.no_veto,
                 tiered=a.tiered, zipf_expert=a.zipf, seed=a.seed,
                 router=a.router, n_kc=a.n_kc, kc_sparsity=a.kc_sparsity,
                 novelty_scale=a.novelty_scale, aferent_gb=a.aferent_gb)
    print(json.dumps(run(cfg), indent=2, default=str))
