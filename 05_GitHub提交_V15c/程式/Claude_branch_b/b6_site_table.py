import collections
import json
import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ART = Path(__file__).resolve().parent / "artifacts_b"
site = pickle.load(open(ART / "site_knn.pkl", "rb"))
sub = json.load(open(ROOT / "產出/gemini/summit_v4_logo_e88_c48_w68_20261125_095331_v4.json", encoding="utf-8"))
TRAIN_RATE = {"G01": "7/288", "G02": "190/197", "G03": "31/23", "G04": "216/305", "G05": "0/11", "G06": "0/4", "G07": "0/58",
              "G08": "0/7", "G09": "0/18", "G10": "0/72", "G11": "0/40", "G12": "0/23"}
t = collections.defaultdict(lambda: [0, 0, 0, []])
for k, (g, s, top5) in site.items():
    n = sum(o["label"] == "hotspot" for o in sub[k])
    t[g][0] += 1
    t[g][1] += n
    t[g][2] += n > 0
    t[g][3].append(s)
for g in sorted(t):
    f, n, nf, s = t[g]
    print(f"{g}: test frames {f:3d}  V4 hs {n:3d} in {nf:3d} frames | train hs/frames {TRAIN_RATE[g]:>8s} | sim med {sorted(s)[len(s)//2]:.3f}")
