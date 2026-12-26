import sys, time
sys.path.insert(0, r"F:\ia\projects\neuromem-atomized\sim")
from simulate import Config, run

cases = [
    ("baseline", Config(tokens=3000, policy="baseline")),
    ("oracle",   Config(tokens=3000)),
    ("fly",      Config(tokens=3000, router="fly")),
]
for name, cfg in cases:
    t0 = time.time()
    m = run(cfg)
    print(f"{name:9s} {time.time()-t0:5.1f}s hit={m['hit_rate']:.3f} "
          f"stall={m['stall_ms_per_token']:.3f} prefuse={m['prefetch_usefulness']:.3f} "
          f"novelty={m['mean_novelty']} reflex={m['reflex_rate']:.3f}", flush=True)
