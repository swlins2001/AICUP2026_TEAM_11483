"""Compare module-level features between COLOR sets a/b (good) and c (poor) and all other modules."""
import glob
import json
import pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ART = Path(__file__).resolve().parent / "artifacts_b"
rows = pickle.load(open(ART / "color_scores.pkl", "rb"))["rows"]
blobs = {(r["key"], r["idx"]): r for r in pickle.load(open(ART / "color_blobs.pkl", "rb"))}
v1 = json.load(open(ROOT / "產出/gemini/summit_v1_s2trk_e88_i54_20261115_192113_v1.json", encoding="utf-8"))
from shapely.geometry import Polygon


def P(pts):
    p = np.array(pts, float)
    if len(p) == 2:
        (a, b), (c, d) = p
        p = np.array([[a, b], [c, b], [c, d], [a, d]])
    return Polygon(p).buffer(0)


v4 = json.load(open(ROOT / "產出/gemini/summit_v4_logo_e88_c48_w68_20261125_095331_v4.json", encoding="utf-8"))
lab = {}
for r in rows:
    k, j = r["key"], r["idx"]
    if r["v4_label"] == "hotspot":
        lab[(k, j)] = "a"
        continue
    p = P(v4[k][j]["points"])
    h1 = [P(o["points"]) for o in v1[k] if o["label"] == "hotspot"]
    hit = any(p.intersection(q).area / (p.area + q.area - p.intersection(q).area + 1e-9) >= 0.5 for q in h1)
    b = blobs.get((k, j))
    in5 = b is not None and b["contrast"] >= 50 and b["dedge"] >= 3.5
    lab[(k, j)] = "b" if (hit and in5) else "c" if in5 else ("v1only" if hit else "rest")
for r in rows:
    b = blobs.get((r["key"], r["idx"]))
    r["set"] = lab[(r["key"], r["idx"])]
    r["dot_minus_level"] = (r["peak_abs"] - r["level"])
    r["bcon"] = b["contrast"] if b else 0
for s in ["a", "b", "v1only", "c", "rest"]:
    sel = [r for r in rows if r["set"] == s]
    f = lambda name: np.round(np.percentile([x[name] for x in sel], [25, 50, 75]), 1)
    print(f"{s:7s} n={len(sel):5d} level {f('level')} peak {f('peak_abs')} peak-level {f('dot_minus_level')} annulus {f('bcon')}")
pickle.dump(rows, open(ART / "color_rows_sets.pkl", "wb"))
