"""First check: false-alarm rate of classic tests on one-cluster data of many shapes."""
import time, warnings
import numpy as np
from shapes import TRAIN_NULLS, HELDOUT_NULLS, ALTS, two_gaussians, make
from classic_tests import TESTS
warnings.filterwarnings("ignore")
REPS, N = 40, 250
fams = {**TRAIN_NULLS, **HELDOUT_NULLS}
print(f"{'family':24s}" + "".join(f"{t[:14]:>16s}" for t in TESTS))
t0 = time.time()
for name, fn in {**fams, **{f"2 Gaussians d={d}": two_gaussians(d) for d in (0, 2, 3, 4)}, **ALTS}.items():
    r = np.random.default_rng(sum(map(ord, name)))
    data = [make(fn, N, r) for _ in range(REPS)]
    row = [np.mean([bool(f(x)) for x in data]) for f in TESTS.values()]
    print(f"{name:24s}" + "".join(f"{v:16.0%}" for v in row), flush=True)
print(f"{time.time()-t0:.0f}s")
