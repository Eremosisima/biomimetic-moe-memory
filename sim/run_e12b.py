"""E12b (fly margin fine sweep) + E13 (aggressive prefetch budget +/- veto).

Appends rows to results/experiments.csv and regenerates resumen.md.
The demand-cap floor added here never binds at margin >= 0.5, so the existing
E0-E12 rows remain valid.
"""
import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simulate import Config, run  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
CSV = os.path.join(OUT, "experiments.csv")

BASE = Config(tokens=30000)


def C(**kw) -> Config:
    d = dict(BASE.__dict__)
    d.update(kw)
    return Config(**d)


def main() -> None:
    rows = []

    def add(experiment: str, cfg: Config) -> None:
        t0 = time.time()
        m = run(cfg)
        m["experiment"] = experiment
        rows.append(m)
        print(f"  [{experiment}] {m['policy']}/{cfg.router} margin={cfg.prefetch_margin} "
              f"veto={cfg.veto} hit={m['hit_rate']:.4f} "
              f"stall={m['stall_ms_per_token']:.3f} prefuse={m['prefetch_usefulness']:.3f} "
              f"prefMB/tok={m['prefetch_mb_per_token']:.2f} "
              f"vetoMB={m['saved_veto_mb']:.0f} thrash={m['thrash']} "
              f"({time.time()-t0:.0f}s)", flush=True)

    print("E12b: fly prefetch-margin fine sweep (cache 4 GB)", flush=True)
    for g in (0.15, 0.25, 1.0, 2.0):
        add("E12b_margin", C(router="fly", prefetch_margin=g))

    print("E13: aggressive prefetch budget (gamma window only) +/- veto", flush=True)
    for router in ("oracle", "fly"):
        for veto in (True, False):
            add("E13_aggressive", C(router=router, prefetch_margin=100.0, veto=veto))

    with open(CSV, newline="", encoding="utf-8") as f:
        old = list(csv.DictReader(f))
        fields = f.fieldnames if False else None
    fields = list(old[0].keys())
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in old:
            w.writerow(r)
        for r in rows:
            w.writerow(r)
    print(f"Appended {len(rows)} rows to {CSV}", flush=True)


if __name__ == "__main__":
    main()
