"""Section 7.1: Algorithm 1 (../dense_prim_fjp.py) against the other exact
algorithms on 200 random data sets and on the 26 benchmark data sets."""
import os
import sys
import numpy as np
from sklearn.metrics import adjusted_rand_score as ari
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import fjp_algos as F
from bench import DATA, load_arff, minmax
from dense_prim_fjp import dp_fjp, label_segments
from quality import datasets

rng = np.random.default_rng(0)
agree = dict(tree_version=0, RSFJP=0, OFJP=0)
mfjp = [0, 0]
for t in range(200):
    d = [2, 3, 5, 10][t % 4]
    n = int(rng.integers(20, 400))
    X = rng.normal(size=(n, d)) + 4 * rng.integers(0, 3, size=(n, 1))
    if t % 5 == 0:
        X = np.round(X)  # ties and duplicated points
    r = dp_fjp(X)
    agree["tree_version"] += ari(r.labels, F.dpfjp(X)[0]) == 1
    agree["RSFJP"] += ari(r.labels, F.rsfjp(X)[0]) == 1
    agree["OFJP"] += ari(r.labels, F.ofjp(X)[0]) == 1
    if n <= 200:
        mfjp[0] += ari(r.labels, F.mfjp(X)[0]) == 1
        mfjp[1] += 1
    eu, ev, ew = F._prim_dense(np.ascontiguousarray(X))
    for w in np.unique(ew)[::max(1, n // 10)]:  # Proposition 2 at other levels
        assert ari(label_segments(r.order, r.rho, w), F.cut_tree(n, eu, ev, ew, w)[0]) == 1
print("random sets with identical partitions (of 200):", {k: int(v) for k, v in agree.items()})
print("MFJP, sets with n <= 200: %d of %d" % tuple(mfjp))
ok = [ari(dp_fjp(X).labels, F.dpfjp(X)[0]) == 1
      for X in (minmax(load_arff(os.path.join(DATA, f))[0]) for _, _, f in datasets())]
print("benchmark sets with identical partitions: %d of %d" % (sum(ok), len(ok)))
