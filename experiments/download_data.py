"""Downloads the 26 benchmark data sets into data/ from the public collection
https://github.com/deric/clustering-benchmark"""
import os
import urllib.request
from bench import DATA, load_arff

BASE = "https://raw.githubusercontent.com/deric/clustering-benchmark/master/src/main/resources/datasets/"
ART = {"aggregation": 788, "compound": 399, "jain": 373, "flame": 240, "spiral": 1000, "R15": 600,
       "D31": 3100, "pathbased": 300, "2d-4c-no9": 876, "2d-10c": 2990, "smile1": 1000, "3-spiral": 312,
       "cluto-t4-8k": 8000, "cluto-t5-8k": 8000, "cluto-t7-10k": 10000, "cluto-t8-8k": 8000}
UCI = {"iris": 150, "wine": 178, "glass": 214, "ecoli": 336, "zoo": 101, "wdbc": 569, "yeast": 1484,
       "vowel": 990, "segment": 2310, "letter": 20000}

os.makedirs(DATA, exist_ok=True)
for folder, prefix, sets in (("artificial/", "", ART), ("real-world/", "uci_", UCI)):
    for name, n in sets.items():
        path = os.path.join(DATA, prefix + name + ".arff")
        if not os.path.exists(path):
            urllib.request.urlretrieve(BASE + folder + name + ".arff", path)
        found = len(load_arff(path)[0])
        print(f"{name}: {found} points" + ("" if found == n else f"  WARNING: the paper used {n}"))
