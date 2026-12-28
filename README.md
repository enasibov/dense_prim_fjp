# Dense-Prim Fuzzy Joint Points clustering (DP-FJP)

Code and raw measurements for the paper

> R. Nasiboglu, E. Nasibov, *A new efficient dense Prim approach to Fuzzy Joint Points clustering* (manuscript, 2026).

Fuzzy Joint Points (FJP) is a parameter-free fuzzy clustering method. It returns the partition that is stable over the widest range of fuzzy neighbourhood levels. Most of its algorithms compute the max–min transitive closure of an n × n fuzzy relation and need Θ(n²) memory.

DP-FJP computes exactly the same partition without the relation and without its closure. The order in which the dense version of Prim's algorithm visits the points, and the distance at which each point joins the tree, determine the whole closure. Clusters at every level are contiguous segments of this order.

- **Time:** O(n²d), every pairwise distance is evaluated once
- **Working space:** O(n), no matrix, no heap, no stored tree
- **Parameters:** none

## Quick start

Python 3.9 or later is required.

```bash
pip install -r requirements.txt
python example.py
```

```python
from dense_prim_fjp import dp_fjp

result = dp_fjp(X)          # X: array of shape (n, d)
result.labels               # cluster label of every point
result.n_clusters
result.w_z                  # cutting distance
result.order, result.rho    # visiting order and joining distances
```

DP-FJP does not scale the features. The experiments in the paper apply min–max scaling first (`minmax` in `experiments/bench.py`). For high-dimensional data, FJP can return one cluster per point; `dp_fjp(X, trivial_level=False)` ignores this trivial level in the gap search.

FJP behaves like single linkage: it finds clusters separated by a clear gap, but noise and bridges between clusters can merge them.

## Contents

| Path | Purpose |
|---|---|
| `dense_prim_fjp.py` | DP-FJP, Algorithm 1 of the paper |
| `example.py` | minimal example |
| `tests/` | comparison with the other exact FJP algorithms; checks of Proposition 2 and Corollary 3 |
| `experiments/fjp_algos.py` | FJP, MFJP, OFJP, αScan, RSFJP, FN-DBSCAN, NoiseFilter, and the DP-FJP version used in the measurements |
| `experiments/bench.py` | runs one algorithm in a fresh process and measures time and peak memory |
| `experiments/results/` | raw measurements; `tables.md` contains Tables 4–9 generated from them |
| `experiments/figs/` | figures of the paper |

The measured version of DP-FJP (`dpfjp` in `experiments/fjp_algos.py`) stores the tree and labels the points with a disjoint-set forest. It returns the same partition as `dense_prim_fjp.py`.

## Tests

```bash
python -m pytest
```

## Reproducing the paper

Run the commands inside `experiments/`.

Tables and figures from the stored measurements:

```bash
python download_data.py     # 26 benchmark data sets, saved in data/
python make_tables.py       # Tables 4-9
python make_fig1.py         # Fig. 1
python figures.py           # Figs. 2-5
python sequence_check.py    # equivalence checks of Section 7.1
```

New measurements:

```bash
python run_scaling.py n     # time and memory against n
python run_scaling.py d     # time and memory against d
python quality.py           # clustering quality and parameter tuning
python run_sets.py          # time and memory on the benchmark data (after quality.py)
python memfix.py            # separate memory measurement
python extra.py             # TC-heap deletions and the αScan step
python nontrivial.py        # gap search without the trivial level
```

The scripts append to the files in `results/` and skip finished runs. Move the stored files elsewhere to measure from scratch. The complete set of measurements takes several hours, and the largest runs need more than 10 GB of memory. Peak memory is read from `/proc`, so the memory measurements require Linux. In the paper, `watchdog.sh` ran in parallel and stopped every process that exceeded about 10.5 GB.

The published measurements were made on an Intel Xeon processor at 2.30 GHz with 15 GB of RAM, using a single thread. Times are wall-clock times; 1 MB = 2²⁰ bytes.

## Data

The data sets come from the public [clustering-benchmark](https://github.com/deric/clustering-benchmark) collection and are not redistributed here. The original sources are cited in the paper.

## Contact

Efendi Nasibov, efendi.nasibov@deu.edu.tr
