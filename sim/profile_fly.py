import cProfile
import pstats
import sys
sys.path.insert(0, r"F:\ia\projects\neuromem-atomized\sim")
from simulate import Config, run

out = r"F:\ia\projects\neuromem-atomized\sim\prof.out"
cProfile.run("run(Config(tokens=2000, router='fly'))", out)
p = pstats.Stats(out)
p.sort_stats("cumulative").print_stats(15)
