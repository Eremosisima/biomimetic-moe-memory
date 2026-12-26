import sys, time
sys.path.insert(0, r"F:\ia\projects\neuromem-atomized\sim")
from simulate import Config, run

for g in (0.25, 0.5, 1.0, 2.0):
    cfg = Config(tokens=3000, router="fly", prefetch_margin=g)
    t0 = time.time()
    m = run(cfg)
    print(f"fly margin={g:<4} {time.time()-t0:5.1f}s hit={m['hit_rate']:.4f} "
          f"stall={m['stall_ms_per_token']:.3f} prefuse={m['prefetch_usefulness']:.3f} "
          f"issued={m['prefetch_issued']} thrash={m['thrash']} "
          f"wasted={m['prefetch_wasted_pct']:.0f}%", flush=True)

cfg = Config(tokens=3000)
t0 = time.time()
m = run(cfg)
print(f"oracle default  {time.time()-t0:5.1f}s hit={m['hit_rate']:.4f} "
      f"stall={m['stall_ms_per_token']:.3f} prefuse={m['prefetch_usefulness']:.3f} "
      f"issued={m['prefetch_issued']} thrash={m['thrash']}", flush=True)
