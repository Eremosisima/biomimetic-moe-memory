#!/usr/bin/env python3
"""
sim/fly_router.py - Mushroom Body (Cuerpo Fungiforme) inspired router.

Biological mapping implemented here:
  * Kenyon cells (KC): random projection of the *observable* expert-activation
    vector x_t of the current token, sparsified to top-kc_sparsity by lateral
    inhibition (winner-take-most). Sparsity target < 5-10% simultaneous.
  * Memory bank of recent sparse codes -> familiarity / semantic novelty
    (1 - max Jaccard against recent KC patterns).
  * MBON layer: fixed random readout over KCs, winner-take-all -> domain
    estimate (coarse quantization of the input manifold).
  * Online hierarchical conditional counts, strictly causal (learned only
    from observed cold-chunk demands, never from the latent topic):
        p(chunk | domain) = p(expert | domain) * p(chunk | expert)
    The expert-level table (256 rows) learns fast from few samples; the
    within-expert split is pooled across domains (the atomization profile is
    domain-independent, cf. section 4 of the document: profiling D_cal).
  * Novelty gates gamma_fetch: novel input -> broader prefetch, familiar
    input -> narrower prefetch (the MB "evaluates semantic novelty and emits
    preload signals").

The oracle predictor in simulate.py (noisy latent-topic argmax) is kept as an
upper bound; this router is the realizable one.
"""
from __future__ import annotations

import numpy as np


class FlyRouter:
    def __init__(self, cfg, exp_of_chunk: np.ndarray, rng: np.random.Generator):
        self.cfg = cfg
        self.exp_of_chunk = np.asarray(exp_of_chunk, dtype=np.int64)
        self.n_chunks = int(self.exp_of_chunk.size)
        self.n_kc = int(cfg.n_kc)
        self.sparsity = float(cfg.kc_sparsity)

        # Kenyon cell projection (fixed random, biologically plausible)
        self.W = rng.normal(0.0, 1.0, size=(self.n_kc, cfg.n_experts))
        self.W /= np.sqrt(cfg.n_experts)

        # MBON readout (fixed random, winner-take-all -> domain id).
        # Stored transposed (n_kc, n_domains): gathering the active KC rows is
        # a contiguous copy, unlike column-gathering the row-major matrix.
        self.Mt = rng.normal(0.0, 1.0, size=(self.n_kc, cfg.n_domains))
        self.Mt /= np.linalg.norm(self.Mt, axis=0, keepdims=True)
        self.Mt = self.Mt.astype(np.float32)     # half the gather bandwidth

        # associative memory bank: (KC index set, cold experts demanded by the
        # NEXT token after that code) -> kernel (Nadaraya-Watson) readout,
        # cf. olfactory associative learning in the Mushroom Body
        self.bank: list[tuple[set[int], np.ndarray]] = []
        self.bank_cap = int(cfg.memory_bank)
        self._cur: set[int] | None = None     # KC code of the current token
        self._prev: set[int] | None = None    # KC code of the previous token
        self.readout = str(getattr(cfg, "mb_readout", "counts"))

        # hierarchical online counts (Laplace-smoothed, +1 prior)
        self.c_e = np.ones((cfg.n_domains, cfg.n_experts), dtype=np.float64)
        self.c_c = np.ones(self.n_chunks, dtype=np.float64)
        # sum of c_c over the chunks of each expert (for p(chunk|expert))
        self.gsum = np.bincount(self.exp_of_chunk,
                                minlength=cfg.n_experts).astype(np.float64)

        self.prev_domain: int | None = None
        self.n_count_updates = 0
        self.dom_hist: list[int] = []        # recent domains (topic persistence)
        self.smooth = float(getattr(cfg, "mb_smooth", 0.0))

    # -- KC coding ---------------------------------------------------------
    def _code(self, x: np.ndarray):
        """Sparse-aware random projection + lateral inhibition top-k."""
        nz = np.nonzero(x)[0]
        if nz.size == 0:
            h = np.zeros(self.n_kc, dtype=np.float64)
        else:
            h = self.W[:, nz].sum(axis=1)               # x is few-sparse
        k = max(1, int(self.n_kc * self.sparsity))
        idx = np.argpartition(-np.abs(h), k - 1)[:k]
        sgn = np.sign(h[idx])
        sgn[sgn == 0] = 1.0
        return idx, sgn

    # -- one step: fold observed cold-chunk demands into the counts --------
    def update_counts(self, demanded_chunks, domain: int | None = None) -> None:
        """domain defaults to the last predicted domain (same-token fold);
        pass an explicit domain to learn the transition domain(t)->demands(t+1)."""
        d = self.prev_domain if domain is None else domain
        if d is None or not len(demanded_chunks):
            return
        row = self.c_e[d]
        for ch in demanded_chunks:
            ch = int(ch)
            e = int(self.exp_of_chunk[ch])
            row[e] += 1.0
            self.c_c[ch] += 1.0
            self.gsum[e] += 1.0
        self.n_count_updates += 1

    # -- predict from the current observable activation --------------------
    def predict(self, x: np.ndarray) -> tuple[int, float]:
        """Returns (domain, novelty in [0,1])."""
        idx, sgn = self._code(x)
        cur = set(int(i) for i in idx)
        # novelty: 1 - max Jaccard similarity against the memory bank
        novelty = 1.0
        if self.bank:
            best = 0
            for b, _tgt in self.bank:
                inter = len(cur.intersection(b))
                if inter:
                    j = inter / (len(cur) + len(b) - inter)
                    if j > best:
                        best = j
            novelty = 1.0 - best

        # domain: MBON winner-take-all (sparse: only active KCs contribute)
        domain = int(np.argmax(sgn.astype(np.float32) @ self.Mt[idx]))

        # recent-domain history (for the temporal blend in score())
        self.dom_hist.append(domain)
        if len(self.dom_hist) > 8:
            self.dom_hist.pop(0)

        # associative bank update: previous code + THIS token's cold experts
        # (done in commit(), called once the demands of this token are known)
        self._prev, self._cur = self._cur, cur

        self.prev_domain = domain
        return domain, float(novelty)

    def commit(self, cold_experts) -> None:
        """Store (previous KC code -> cold experts of this token) in the bank."""
        if self._prev is None:
            return
        self.bank.append((self._prev, np.asarray(sorted(set(int(e) for e in cold_experts)),
                                                  dtype=np.int64)))
        if len(self.bank) > self.bank_cap:
            self.bank.pop(0)

    # -- prefetch score ----------------------------------------------------
    def score(self, domain: int) -> np.ndarray:
        """p(chunk | domain): associative-kernel readout and/or hierarchical
        counts, multiplied by the within-expert atomization profile."""
        pc = self.c_c / self.gsum[self.exp_of_chunk]

        # associative kernel readout (Nadaraya-Watson over the bank)
        sc_k = None
        if self.readout in ("kernel", "both") and self.bank and self._cur is not None:
            sc_k = np.zeros(self.cfg.n_experts, dtype=np.float64)
            for codes, tgt in self.bank:
                if not tgt.size:
                    continue
                inter = len(self._cur.intersection(codes))
                if inter:
                    w = inter / (len(self._cur) + len(codes) - inter)
                    sc_k[tgt] += w
            if sc_k.max() <= 0.0:
                sc_k = None
            else:
                sc_k /= sc_k.sum()

        # hierarchical counts readout (optionally blended over the recent
        # domain history: topic persistence acts as extra evidence)
        sc_c = None
        if self.readout in ("counts", "both"):
            if self.smooth > 0.0 and self.dom_hist:
                pe = np.zeros(self.cfg.n_experts, dtype=np.float64)
                wsum = 0.0
                for j, d in enumerate(reversed(self.dom_hist)):
                    w = self.smooth ** j
                    pe += w * self.c_e[d]
                    wsum += w
                pe /= wsum
            else:
                pe = self.c_e[domain]
            sc_c = pe / pe.sum()

        if sc_k is None:
            sc = sc_c if sc_c is not None else np.ones(self.cfg.n_experts)
        elif sc_c is None or self.readout == "kernel":
            sc = sc_k
        else:                                   # both
            sc = sc_k + sc_c
        return sc[self.exp_of_chunk] * pc

    def gamma_effective(self, novelty: float) -> float:
        """gamma_fetch modulated by novelty: novel -> broader prefetch."""
        return float(self.cfg.gamma) * (1.0 - float(self.cfg.novelty_scale) * novelty)
