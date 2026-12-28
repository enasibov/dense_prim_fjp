"""Prints Tables 4-9 of the paper (Markdown) from the files in results/."""
import json
import numpy as np
from figures import load, slope

NAMES = {"aScan": "αScan", "SingleLink": "Single linkage"}
ORDER = ["FJP", "MFJP", "OFJP", "aScan", "RSFJP", "DP-FJP", "SingleLink", "DBSCAN", "FN-DBSCAN", "HDBSCAN"]


def fmt(v, small=0.001):
    if v is None:
        return "–"
    if v < small:
        return f"<{small:g}"
    return f"{v:,.0f}" if v >= 99.95 else f"{v:.1f}" if v >= 9.995 else f"{v:.2f}" if v >= 0.0995 else f"{v:.3f}"


def mb(v):
    return fmt(v, 1) if v is None or v < 1 or v >= 9.995 else f"{v:.1f}"


def show(title, header, rows):
    print(f"\n**{title}**\n\n| " + " | ".join(header) + " |\n|" + "---|" * len(header))
    for r in rows:
        print("| " + " | ".join(map(str, r)) + " |")


def lines(name):
    return [json.loads(l) for l in open(f"results/{name}")]


S = load("results/scaling_n.jsonl")
rows = []
for a in ORDER:
    p = sorted((k[1], v["time"], max(v["mem"], 0.05)) for k, v in S.items() if k[0] == a)
    t = [(n, x) for n, x, _ in p if x > 0.05]
    m = [(n, x) for n, _, x in p if x > 1]
    rows.append([NAMES.get(a, a), f"{p[-1][0]:,}", fmt(p[-1][1]), mb(p[-1][2]),
                 "%.2f" % slope(*zip(*t)), "%.2f" % slope(*zip(*m))])
show("Table 4", ["Algorithm", "largest n", "time (s)", "memory (MB)", "time exponent", "memory exponent"], rows)

base = S["OFJP", 10000, 2]["time"]
rows = []
for a in ["OFJP", "aScan", "RSFJP", "DP-FJP"]:
    x, y = S[a, 10000, 2], S.get((a, 200000, 2), dict(time=None, mem=None))
    rows.append([NAMES.get(a, a), fmt(x["time"]), mb(x["mem"]), f"{base / x['time']:.0f}×",
                 fmt(y["time"]), mb(y["mem"])])
show("Table 5", ["Algorithm", "time, n=10⁴", "memory", "speed-up", "time, n=2×10⁵", "memory"], rows)

D = load("results/scaling_d.jsonl")
rows = []
for a, n in [("OFJP", 5000), ("aScan", 5000), ("RSFJP", 20000), ("DP-FJP", 20000), ("DBSCAN", 20000), ("HDBSCAN", 20000)]:
    rows.append([NAMES.get(a, a), f"{n:,}"] + [fmt(D[a, n, d]["time"]) for d in (2, 8, 32, 128)]
                + [mb(D[a, n, d]["mem"]) for d in (2, 128)])
show("Table 6", ["Algorithm", "n", "t (d=2)", "t (d=8)", "t (d=32)", "t (d=128)", "mem (d=2)", "mem (d=128)"], rows)

T, M = {}, {}
for r in lines("sets.jsonl"):
    if r["status"] == "ok":
        T.setdefault((r["algo"], r["data"]["file"]), []).append(r)
for r in lines("memfix.jsonl"):
    if r["status"] == "ok" and r["file"] == "sets.jsonl":
        M[r["algo"], r["data"]["file"]] = r["mem_mb"]
Q = lines("quality.jsonl")
file = lambda q: ("uci_" if q["source"] == "UCI" else "") + q["dataset"] + ".arff"


def cell(a, f, what):
    v = T.get((a, f))
    if v is None:
        return "–"
    if what == "time":
        return fmt(float(np.median([x["time"] for x in v])))
    return fmt(M.get((a, f), float(np.median([x["mem_mb"] for x in v]))), 1)


A7 = ["MFJP", "OFJP", "aScan", "RSFJP", "DP-FJP", "DBSCAN", "FN-DBSCAN", "HDBSCAN", "SingleLink"]
show("Table 7: time (s)", ["Data set", "n"] + [NAMES.get(a, a) for a in A7],
     [[q["dataset"], f"{q['n']:,}"] + [cell(a, file(q), "time") for a in A7] for q in Q])
A8 = A7[1:-1]
show("Table 8: memory (MB)", ["Data set"] + [NAMES.get(a, a) for a in A8],
     [[q["dataset"]] + [cell(a, file(q), "mem") for a in A8] for q in Q])

NT = {r["dataset"]: r for r in json.load(open("results/nontrivial.json"))}
K9 = ["FJP_NF_tuned", "DBSCAN_tuned", "FNDBSCAN_tuned", "HDBSCAN_tuned", "SingleLink_k"]
val = lambda q: [q["FJP"][0], NT[q["dataset"]]["ari_nontriv"]] + [q[k][0] for k in K9]
rows = []
for q in Q:
    v = ["%.2f" % x for x in val(q)]
    v[0] += f" ({q['FJP'][2]})"
    v[1] += f" ({NT[q['dataset']]['k_nontriv']})"
    rows.append([q["dataset"]] + v)
for s in ("artificial", "UCI"):
    rows.append([f"Mean ({s})"] + ["%.2f" % x for x in np.mean([val(q) for q in Q if q["source"] == s], 0)])
show("Table 9: ARI", ["Data set", "FJP", "FJP*", "FJP+NF", "DBSCAN", "FN-DBSCAN", "HDBSCAN", "SL (true k)"], rows)
