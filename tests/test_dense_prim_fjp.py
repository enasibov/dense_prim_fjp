import os
import sys

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score as ari

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "experiments")]
import fjp_algos as F
from dense_prim_fjp import dp_fjp, label_segments, prim_sequence


def sample(seed, integer=False):
    rng = np.random.default_rng(seed)
    n, d = int(rng.integers(20, 110)), [2, 3, 5, 10][seed % 4]
    X = rng.normal(size=(n, d)) + 4 * rng.integers(0, 3, size=(n, 1))
    return np.round(X) if integer else X


@pytest.mark.parametrize("seed", range(8))
def test_same_partition_as_other_exact_algorithms(seed):
    X = sample(seed)
    labels = dp_fjp(X).labels
    for f in (F.fjp_original, F.mfjp, F.ofjp, F.rsfjp, F.dpfjp):
        assert ari(labels, f(X)[0]) == 1


@pytest.mark.parametrize("seed", range(8))
def test_ties_and_duplicates(seed):
    X = sample(seed, integer=True)
    assert ari(dp_fjp(X).labels, F.rsfjp(X)[0]) == 1


@pytest.mark.parametrize("seed", range(4))
def test_proposition_2_contiguity_at_every_level(seed):
    X = sample(seed)
    order, rho = prim_sequence(X)
    eu, ev, ew = F._prim_dense(X)
    for w in np.unique(rho):
        assert ari(label_segments(order, rho, w), F.cut_tree(len(X), eu, ev, ew, w)[0]) == 1


@pytest.mark.parametrize("seed", range(4))
def test_corollary_3_closure_from_two_arrays(seed):
    X = sample(seed)
    n = len(X)
    T, dmax = F.relation_direct(X)
    for _ in range(int(np.ceil(np.log2(n)))):
        T = F.maxmin_compose(T, T)
    u, rho = prim_sequence(X)
    for i in range(n):
        for j in range(i + 1, n):
            assert T[u[i], u[j]] == pytest.approx(1 - rho[i + 1:j + 1].max() / dmax, abs=1e-12)


def test_trivial_level_option():
    X = sample(3)
    assert ari(dp_fjp(X, trivial_level=False).labels, F.dpfjp(X, False)[0]) == 1


def test_small_and_degenerate_input():
    assert dp_fjp([[1.0, 2.0]]).n_clusters == 1
    assert dp_fjp(np.zeros((5, 2))).n_clusters == 1
    with pytest.raises(ValueError):
        dp_fjp([[np.nan, 0.0]])
