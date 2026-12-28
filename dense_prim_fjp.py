"""DP-FJP: exact Fuzzy Joint Points (FJP) clustering based on dense Prim.

The visiting order u_1, ..., u_n of the dense (array-based) version of Prim's
algorithm and the joining distances rho_1 = 0, rho_2, ..., rho_n represent the
max-min transitive closure of the fuzzy neighbourhood relation without loss.
FJP is obtained by cutting the order wherever rho_k exceeds w_z, the lower end
point of the maximal gap of the joining distances.

Time O(n^2 d), working space O(n). No parameters, no n x n matrix.
"""
import math
from typing import NamedTuple

import numpy as np
from numba import njit


class DPFJPResult(NamedTuple):
    labels: np.ndarray  # cluster label (0, 1, ...) of every point
    n_clusters: int
    w_z: float          # cutting distance (lower end point of the maximal gap)
    order: np.ndarray   # visiting order of the points (indices into X)
    rho: np.ndarray     # joining distances, rho[k] belongs to order[k]


@njit(cache=True)
def prim_sequence(X):
    """Lines 1-8 of Algorithm 1: visiting order and joining distances."""
    n, d = X.shape
    key = np.full(n, np.inf)
    seen = np.zeros(n, dtype=np.bool_)
    order = np.empty(n, dtype=np.int64)
    rho = np.empty(n)
    u = 0
    seen[0] = True
    order[0] = 0
    rho[0] = 0.0
    for k in range(1, n):
        b = np.inf
        vmin = -1
        for v in range(n):
            if not seen[v]:
                s = 0.0
                for j in range(d):
                    t = X[u, j] - X[v, j]
                    s += t * t
                delta = math.sqrt(s)
                if delta < key[v]:
                    key[v] = delta
                if key[v] < b:
                    b = key[v]
                    vmin = v
        order[k] = vmin
        rho[k] = b
        seen[vmin] = True
        u = vmin
    return order, rho


@njit(cache=True)
def max_gap(values):
    """Procedure MaxGap: end points (lower, upper) of the maximal gap between
    consecutive values, in linear time. The first of several equal gaps wins."""
    h = values.shape[0]
    lo = values.min()
    hi = values.max()
    if h < 2 or lo == hi:
        return lo, hi
    nb = h - 1
    width = (hi - lo) / nb
    bmin = np.full(nb, np.inf)
    bmax = np.full(nb, -np.inf)
    for x in values:
        i = min(int((x - lo) / width), nb - 1)
        bmin[i] = min(bmin[i], x)
        bmax[i] = max(bmax[i], x)
    best = -1.0
    lower = lo
    upper = hi
    prev = lo
    for i in range(nb):
        if bmin[i] == np.inf:
            continue
        if bmin[i] - prev > best:
            best = bmin[i] - prev
            lower = prev
            upper = bmin[i]
        prev = bmax[i]
    return lower, upper


@njit(cache=True)
def label_segments(order, rho, w):
    """Lines 10-13 of Algorithm 1: a new cluster starts where rho_k > w.
    With any w >= 0 this gives the single-linkage partition at distance w."""
    labels = np.empty(order.shape[0], dtype=np.int64)
    c = 0
    for k in range(order.shape[0]):
        if k > 0 and rho[k] > w:
            c += 1
        labels[order[k]] = c
    return labels


def dp_fjp(X, trivial_level=True):
    """Cluster the rows of X with DP-FJP.

    trivial_level : keep the level alpha = 1 (every point its own cluster) in
        the gap search, as in the original FJP method. Set it to False to
        ignore this level, as RSFJP does; this avoids the all-singletons
        partition that FJP can return for high-dimensional data.
    """
    X = np.ascontiguousarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError("X must be a non-empty array of shape (n, d)")
    if not np.isfinite(X).all():
        raise ValueError("X contains NaN or infinite values")
    order, rho = prim_sequence(X)
    levels = rho if trivial_level or len(rho) == 1 else rho[1:]
    w_z = float(max_gap(levels)[0])
    labels = label_segments(order, rho, w_z)
    return DPFJPResult(labels, int(labels.max()) + 1, w_z, order, rho)
