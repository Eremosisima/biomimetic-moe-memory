# Biomimetic Hierarchical Memory + Atomized Weight Loading — CPU Simulator

Discrete-event CPU simulator (Python + NumPy, no GPU required) that validates the
defensive-publication architecture:

> **Arquitectura Biomimética de Gestión Jerárquica de Memoria y Carga Dinámica
> de Pesos Atomizados para Inferencia de Redes Neuronales en Hardware Restringido**
> (CC0 1.0 / CC-BY 4.0 prior art)

## What it models

| Document (Drosophila) | Simulator |
|---|---|
| Estrato Aferente (embeddings + proyección) | `aferent_gb` permanently resident in VRAM |
| VNC / Sistema Nervioso Periférico (núcleo caliente) | `hot_gb` resident expert set (`n_hot` experts) |
| Cuerpo Fungiforme (Kenyon cells <5-10%, MBON, novedad) | `fly_router.FlyRouter` (router `fly`) |
| Complejo Central (almacén frío atomizado) | cold chunks in `cache_gb` circular buffer + host RAM |
| DMA prefetch con umbral γ_fetch | lookahead prefetch, relative threshold `gamma` |
| Inhibición lateral GABAérgica (veto H(y)<ε_conf) | `veto`/`epsilon` cancels queued prefetches |
| LFRU ponderado `U = α·freq + β·rec − δ·costo` | `ProposedCache` with sampled eviction |

Hardware: PCIe 3.0 x16 (12.5 GB/s effective), 16 GB VRAM (Intel Arc B50),
4 GB compute reserve. Workload: Markov topic chain + Zipf top-k expert routing
+ Gumbel-top-k sampling, identical workload for every policy (paired runs).

## Predictors compared (E12)

- **oracle** — noisy latent-topic argmax: uses the *unobservable* ground-truth
  topic. Upper bound only; not implementable.
- **fly** — realizable Mushroom Body router: random-projection Kenyon cells
  sparsified by lateral inhibition, MBON winner-take-all domain estimate,
  familiarity/novelty memory bank, and **strictly causal** online hierarchical
  counts `p(chunk|domain) = p(expert|domain) · p(chunk|expert)` learned only
  from observed demands.
- **bayes ceiling** (see `probe_rank.py bayes`) — Bayes-optimal predictor given
  only the observable expert pair. Bounds what *any* realizable router can do.

## Files

- `simulate.py` — core simulator (`Config`, `TransferQueue`, `BaselineCache`,
  `ProposedCache`, `simulate`, `run`). CLI entry point.
- `fly_router.py` — Cuerpo Fungiforme router.
- `run_experiments.py` — matrix E0–E12 → `../results/experiments.csv` +
  `../results/resumen.md`.
- `run_e12b.py`, `make_resumen.py` — append E12b/E13 rows and regenerate the
  summary without re-running the matrix.
- `probe_rank.py` — ranking-quality probes (precision@k, Bayes ceiling).
- `bench_fly.py`, `profile_fly.py` — micro-benchmarks.

## Quick start

```bash
python simulate.py --tokens 30000                 # proposed, oracle router
python simulate.py --tokens 30000 --mode baseline # baseline
python simulate.py --tokens 30000 --router fly    # realizable MB router
python run_experiments.py                         # full matrix E0-E12 (~15 min CPU)
python run_e12b.py                               # appends E12b/E13 rows + resumen
python probe_rank.py bayes                        # observable ceiling
```

Units are decimal (MB = 1e6 bytes, GB = 1000 MB, time in ms); 1 GB/s == 1 MB/ms.

## License

CC0 1.0 Universal (public domain dedication) — see `LICENSE-CC0`.
