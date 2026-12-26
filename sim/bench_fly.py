import sys, time
sys.path.insert(0, r"F:\ia\projects\neuromem-atomized\sim")
import numpy as np
from simulate import Config, build_model, generate_sequence, build_chunk_map
from fly_router import FlyRouter

cfg = Config(tokens=100, router="fly")
model = build_model(cfg, np.random.default_rng(cfg.seed))
seq = generate_sequence(cfg, model, np.random.default_rng(cfg.seed))
_, _, _, exp_of_chunk = build_chunk_map(cfg, model)
fly = FlyRouter(cfg, exp_of_chunk, np.random.default_rng(cfg.seed + 313))

# fill the bank
x = np.zeros(cfg.n_experts, dtype=np.float32)
for t in range(100):
    x[:] = 0
    x[seq["experts"][t]] = 1.0
    fly.predict(x)
    fly.commit([int(e) for e in seq["experts"][t]])

N = 1000
t0 = time.perf_counter()
for _ in range(N):
    fly.predict(x)
t_pred = (time.perf_counter() - t0) / N * 1000

t0 = time.perf_counter()
for _ in range(N):
    fly.score(int(fly.prev_domain))
t_score = (time.perf_counter() - t0) / N * 1000

# pieces
idx, sgn = fly._code(x)
t0 = time.perf_counter()
for _ in range(N):
    fly._code(x)
t_code = (time.perf_counter() - t0) / N * 1000
t0 = time.perf_counter()
for _ in range(N):
    np.argmax(sgn @ fly.Mt[idx])
t_mbon = (time.perf_counter() - t0) / N * 1000
cur = set(int(i) for i in idx)
bank = fly.bank
t0 = time.perf_counter()
for _ in range(N):
    best = 0
    for b, _t in bank:
        inter = len(cur.intersection(b))
        if inter:
            j = inter / (len(cur) + len(b) - inter)
            if j > best:
                best = j
t_nov = (time.perf_counter() - t0) / N * 1000

print(f"predict total : {t_pred:.3f} ms")
print(f"  _code       : {t_code:.3f} ms")
print(f"  MBON argmax : {t_mbon:.3f} ms")
print(f"  novelty     : {t_nov:.3f} ms  (bank={len(bank)})")
print(f"score total   : {t_score:.3f} ms")
