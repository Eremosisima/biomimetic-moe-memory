"""Probe: next-token chunk-ranking quality of the Mushroom Body router.

precision@k = fraction of next-token demanded cold chunks found in the top-k
of the score computed at token t (strictly causal).

Variants of the online count fold:
  same  - counts[dom(t)]  += dems(t)      (current behavior: persistence)
  trans - counts[dom(t-1)] += dems(t)     (transition: what prefetch needs)
  both  - fold into both domains

Usage: probe_rank.py [same|trans|both] [n_domains ...]
"""
import sys
sys.path.insert(0, r"F:\ia\projects\neuromem-atomized\sim")
import numpy as np
from simulate import Config, build_model, generate_sequence, build_chunk_map, chunk_probs
from fly_router import FlyRouter

args = sys.argv[1:]
MODES = ("same", "trans", "both", "kernel", "kboth", "smooth", "bayes")
mode = args[0] if args and args[0] in MODES else "same"
nd_list = [int(a) for a in args if a.isdigit()] or [32]
READOUT = {"kernel": "kernel", "kboth": "both"}.get(mode, "counts")
SMOOTH = 0.5 if mode == "smooth" else 0.0

cfg = Config(tokens=5000, router="fly", mb_readout=READOUT, mb_smooth=SMOOTH)
model = build_model(cfg, np.random.default_rng(cfg.seed))
seq = generate_sequence(cfg, model, np.random.default_rng(cfg.seed))
unit_chunk, chunk_mb, eligible, exp_of_chunk = build_chunk_map(cfg, model)
p_chunk = chunk_probs(cfg, model, unit_chunk, eligible)
hot = set(int(x) for x in model["hot_experts"])
U = cfg.units_per_expert
T = cfg.tokens
ks = [10, 30, 100]


def cold_chunks(units):
    out = set()
    for u in units:
        e = int(u) // U
        if e in hot:
            continue
        out.add(int(unit_chunk[int(u)]))
    return out


dems = [cold_chunks(seq["units"][t].reshape(-1)) for t in range(T)]

# oracle reference: score at t (latent topic) vs demands at t+1 and window
orc = {k: 0 for k in ks}
orcw = {k: 0 for k in ks}
nxt = nw_orc = 0
for t in range(T - cfg.lookahead - 1):
    s = p_chunk[seq["topics"][t]]
    top_by_k = {k: set(np.argpartition(-s, k - 1)[:k].tolist()) for k in ks}
    if dems[t + 1]:
        nxt += len(dems[t + 1])
        for k in ks:
            orc[k] += len(dems[t + 1] & top_by_k[k])
    win = set()
    for j in range(1, cfg.lookahead + 1):
        win |= dems[t + j]
    if win:
        nw_orc += len(win)
        for k in ks:
            orcw[k] += len(win & top_by_k[k])

print(f"mode={mode} tokens={T} next-token cold-chunk demands={nxt}")
print("  oracle (latent topic): 1step " +
      "  ".join(f"p@{k}={orc[k]/nxt:.3f}" for k in ks) +
      " | window4 " +
      "  ".join(f"p@{k}={orcw[k]/nw_orc:.3f}" for k in ks))

if mode == "bayes":
    # Bayes-optimal predictor given ONLY the observable expert pair:
    # posterior over the latent topic, propagated lookahead steps, blended
    # over p(chunk|topic). This is the ceiling for any realizable router.
    P_E_S = model["P_E_S"]                       # (S, E)
    S = cfg.n_topics
    p = cfg.topic_persist
    c = (1.0 - p) / (S - 1)
    P = np.full((S, S), c)
    np.fill_diagonal(P, p)
    PL = np.linalg.matrix_power(P, cfg.lookahead)
    bayes = {k: 0 for k in ks}
    bayesw = {k: 0 for k in ks}
    nb = 0
    for t in range(T - cfg.lookahead - 1):
        e1, e2 = (int(v) for v in seq["experts"][t])
        lik = P_E_S[:, e1] * P_E_S[:, e2]
        post = lik / lik.sum()                   # uniform prior over topics
        pred = post @ PL @ p_chunk               # (n_chunks,)
        top_by_k = {k: set(np.argpartition(-pred, k - 1)[:k].tolist()) for k in ks}
        if dems[t + 1]:
            nb += len(dems[t + 1])
            for k in ks:
                bayes[k] += len(dems[t + 1] & top_by_k[k])
        win = set()
        for j in range(1, cfg.lookahead + 1):
            win |= dems[t + j]
        if win:
            for k in ks:
                bayesw[k] += len(win & top_by_k[k])
    print("  bayes (observable ceiling): 1step " +
          "  ".join(f"p@{k}={bayes[k]/nb:.3f}" for k in ks) +
          " | window4 " +
          "  ".join(f"p@{k}={bayesw[k]/nw_orc:.3f}" for k in ks))
    sys.exit(0)

for nd in nd_list:
    cfg_nd = Config(tokens=5000, router="fly", n_domains=nd,
                    mb_readout=READOUT, mb_smooth=SMOOTH)
    fly = FlyRouter(cfg_nd, exp_of_chunk, np.random.default_rng(cfg.seed + 313))
    hit = {k: 0 for k in ks}
    hitw = {k: 0 for k in ks}
    nw = 0
    prev_dom = None
    for t in range(T - cfg.lookahead - 1):
        x = np.zeros(cfg.n_experts, dtype=np.float32)
        x[seq["experts"][t]] = 1.0
        dom, nov = fly.predict(x)
        if mode in ("same", "both", "kernel", "kboth"):
            fly.update_counts(list(dems[t]), domain=dom)
        if mode == "trans" and prev_dom is not None:
            fly.update_counts(list(dems[t]), domain=prev_dom)
        if mode in ("kernel", "kboth"):
            cold_e = [int(e) for e in seq["experts"][t] if int(e) not in hot]
            fly.commit(cold_e)
        score_t = fly.score(dom)
        # 1-step target: next token's cold chunks
        if dems[t + 1]:
            for k in ks:
                top = set(np.argpartition(-score_t, k - 1)[:k].tolist())
                hit[k] += len(dems[t + 1] & top)
        # lookahead-window target: union of t+1 .. t+lookahead demands
        win = set()
        for j in range(1, cfg.lookahead + 1):
            win |= dems[t + j]
        if win:
            nw += len(win)
            for k in ks:
                top = set(np.argpartition(-score_t, k - 1)[:k].tolist())
                hitw[k] += len(win & top)
        prev_dom = dom
    print(f"  fly n_domains={nd:5d}: 1step " +
          "  ".join(f"p@{k}={hit[k]/nxt:.3f}" for k in ks) +
          " | window4 " +
          "  ".join(f"p@{k}={hitw[k]/nw:.3f}" for k in ks))
