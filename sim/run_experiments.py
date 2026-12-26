#!/usr/bin/env python3
"""
sim/run_experiments.py - Experiment matrix for the defensive-publication
simulator. Writes results/experiments.csv and results/resumen.md.

Every experiment compares the same pre-generated workload (paired runs).
"""
from __future__ import annotations

import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simulate import Config, run  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")

KEY_COLS = [
    "experiment", "policy", "router", "chunk_units", "tiered", "cache_gb",
    "pcie_gbps", "zipf_expert", "gamma", "lookahead", "prefetch_margin",
    "epsilon", "sigma", "prefetch", "veto", "delta",
]
METRIC_COLS = [
    "hit_rate", "hit_rate_resident_only", "hot_share", "prefetch_coverage",
    "stall_ms_per_token", "tokens_per_s_est", "demand_mb_per_token",
    "prefetch_mb_per_token", "prefetch_wasted_pct", "prefetch_usefulness",
    "saved_veto_mb", "reflex_rate", "thrash", "mean_novelty",
    "cold_chunks_per_token", "cache_gb_requested",
]

BASE = Config(tokens=30000)


def C(**kw) -> Config:
    d = dict(BASE.__dict__)
    d.update(kw)
    return Config(**d)


def main() -> None:
    rows: list[dict] = []

    def add(experiment: str, cfg: Config) -> None:
        t0 = time.time()
        m = run(cfg)
        m["experiment"] = experiment
        rows.append(m)
        print(f"  [{experiment}] {m['policy']}/{cfg.router} chunk={cfg.chunk_units} "
              f"cache={cfg.cache_gb} hit={m['hit_rate']:.3f} "
              f"stall={m['stall_ms_per_token']:.3f}ms "
              f"tok/s={m['tokens_per_s_est']:.1f} ({time.time()-t0:.1f}s)",
              flush=True)

    print("E0 + E1: atomization sweep", flush=True)
    add("E0_baseline", C(policy="baseline"))
    for cu in (64, 32, 16, 8, 4, 2, 1):
        add("E1_atom", C(chunk_units=cu))

    print("E2: cache-size sweep", flush=True)
    for gb in (1.0, 2.0, 4.0, 8.0):
        add("E2_cache", C(policy="baseline", cache_gb=gb))
        add("E2_cache", C(cache_gb=gb))

    print("E3: ablations (atom+LFRU vs +prefetch vs +veto)", flush=True)
    for gb in (1.0, 4.0):
        add("E3_ablation", C(cache_gb=gb,
                                  prefetch=False, veto=False))
        add("E3_ablation", C(cache_gb=gb,
                                  prefetch=True, veto=False))
        add("E3_ablation", C(cache_gb=gb,
                                  prefetch=True, veto=True))

    print("E4: gamma_fetch sweep", flush=True)
    for gb in (1.0, 4.0):
        for g in (0.01, 0.02, 0.05, 0.10, 0.20, 0.50):
            add("E4_gamma", C(cache_gb=gb, gamma=g))

    print("E5: lookahead sweep", flush=True)
    for la in (1, 2, 4, 8, 16):
        add("E5_lookahead", C(cache_gb=1.0, lookahead=la))

    print("E6: Zipf skew robustness", flush=True)
    for a in (0.9, 1.1, 1.3):
        add("E6_zipf", C(policy="baseline", zipf_expert=a))
        add("E6_zipf", C(zipf_expert=a))

    print("E7: epsilon_conf (veto) sweep", flush=True)
    for e in (0.0, 0.10, 0.25, 0.50, 0.90):
        add("E7_epsilon", C(cache_gb=1.0, epsilon=e))

    print("E8: predictor noise sigma sweep", flush=True)
    for s in (0.0, 0.5, 1.0, 2.0, 4.0):
        add("E8_sigma", C(cache_gb=1.0, sigma=s))

    print("E9: tiered granularity + transfer-cost penalty delta", flush=True)
    for d in (0.0, 1.0, 3.0):
        add("E9_delta", C(cache_gb=1.0, tiered=True, delta=d))
        add("E9_delta", C(cache_gb=1.0, tiered=False, delta=d))

    print("E10: PCIe bandwidth sensitivity", flush=True)
    for bw in (7.875, 12.5, 25.0):
        add("E10_pcie", C(policy="baseline", pcie_gbps=bw))
        add("E10_pcie", C(pcie_gbps=bw))

    print("E11: end-to-end gain vs. resident-path compute time", flush=True)
    for tc in (1.0, 1.5, 3.0, 6.0):
        add("E11_compute", C(policy="baseline", t_compute_ms=tc))
        add("E11_compute", C(t_compute_ms=tc))

    print("E12: prefetch router - oracle (upper bound) vs fly (realizable)", flush=True)
    for gb in (1.0, 4.0):
        add("E12_router", C(cache_gb=gb, router="oracle"))
        add("E12_router", C(cache_gb=gb, router="fly"))
    add("E12_router", C(router="fly", prefetch=False))
    add("E12_router", C(router="oracle", prefetch=False))

    os.makedirs(OUT, exist_ok=True)
    cols = KEY_COLS + METRIC_COLS + ["tokens", "seed", "n_hot_experts", "expert_mb"]
    csv_path = os.path.join(OUT, "experiments.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"\nWrote {csv_path} ({len(rows)} runs)", flush=True)

    def cell(r: dict, key: str, fmt: str = "{:.3f}") -> str:
        v = r.get(key)
        if v is None:
            return "-"
        if isinstance(v, float):
            return fmt.format(v)
        return str(v)

    md_path = os.path.join(OUT, "resumen.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Resultados del simulador CPU (30 000 tokens, trabajo pareado)\n\n")
        f.write("Políticas: `baseline` = expertos monolíticos + LRU; `proposed` = "
                "chunks atomizados + LFRU ponderado + prefetch + veto GABAérgico. "
                "Router de prefetch: `oracle` = cota superior (tema latente ruidoso), "
                "`fly` = Cuerpo Fungiforme realizable (Kenyon cells + MBON + conteos "
                "en línea, sin acceso al futuro).\n\n")
        f.write("| exp | política | router | chunk | cache GB | hit resid. | stall ms/tok "
                "| tok/s est | MB demanda/tok | prefetch útil % | novedad | veto MB | thrash |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n".format(
                        r["experiment"], r["policy"], r.get("router", "-"),
                        r["chunk_units"], r["cache_gb"],
                        cell(r, "hit_rate_resident_only"),
                        cell(r, "stall_ms_per_token"),
                        cell(r, "tokens_per_s_est", "{:.1f}"),
                        cell(r, "demand_mb_per_token", "{:.2f}"),
                        cell(r, "prefetch_usefulness"),
                        cell(r, "mean_novelty"),
                        cell(r, "saved_veto_mb", "{:.0f}"),
                        r["thrash"]))
    print(f"Wrote {md_path}", flush=True)


if __name__ == "__main__":
    main()
