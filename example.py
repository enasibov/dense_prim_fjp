"""Minimal example: three well-separated Gaussian clusters."""
import numpy as np
from dense_prim_fjp import dp_fjp

rng = np.random.default_rng(0)
X = np.vstack([rng.normal(c, 0.3, (100, 2)) for c in [(0, 0), (4, 0), (0, 4)]])

result = dp_fjp(X)
print("clusters found:", result.n_clusters)
print("cluster sizes: ", np.bincount(result.labels))
print("cutting distance w_z: %.3f" % result.w_z)
