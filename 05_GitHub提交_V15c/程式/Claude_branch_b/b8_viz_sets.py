"""Module crops (with 1-module context) for COLOR hotspot sets: a=V4, b=V1&V5 not V4, c=V5-only new. out_dir arg."""
import glob
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parents[2]
v1 = json.load(open(ROOT / "產出/gemini/summit_v1_s2trk_e88_i54_20261115_192113_v1.json", encoding="utf-8"))
v4 = json.load(open(ROOT / "產出/gemini/summit_v4_logo_e88_c48_w68_20261125_095331_v4.json", encoding="utf-8"))
v5 = json.load(open(sorted(glob.glob(str(ROOT / "產出/branch_b/summit_v5_colorcell_t50_*.json")))[-1], encoding="utf-8"))
import pickle
color = pickle.load(open(Path(__file__).parent / "artifacts_b/color_scores.pkl", "rb"))["color"]


def P(pts):
    p = np.array(pts, float)
    if len(p) == 2:
        (a, b), (c, d) = p
        p = np.array([[a, b], [c, b], [c, d], [a, d]])
    return Polygon(p).buffer(0)


def inside(p, lst):
    for q in lst:
        i = p.intersection(q).area
        if i / (p.area + q.area - i + 1e-9) >= 0.5:
            return True
    return False


sets = {"a": [], "b": [], "c": []}
for k in color:
    h1 = [P(o["points"]) for o in v1[k] if o["label"] == "hotspot"]
    h4 = [P(o["points"]) for o in v4[k] if o["label"] == "hotspot"]
    for o in v5[k]:
        if o["label"] != "hotspot":
            continue
        p = P(o["points"])
        s = "a" if inside(p, h4) else "b" if inside(p, h1) else "c"
        sets[s].append((k, o["points"]))
random.seed(3)
for s, items in sets.items():
    tiles = []
    for k, pts in random.sample(items, min(40, len(items))):
        im = cv2.imdecode(np.fromfile(str(ROOT / "資料/test/9_30_test_set" / k), np.uint8), 1)
        p = np.array(pts, np.float32)
        if len(p) == 2:
            (a, b), (c, d) = p
            p = np.array([[a, b], [c, b], [c, d], [a, d]], np.float32)
        x0, y0 = np.maximum(p.min(0) - 25, 0).astype(int)
        x1, y1 = np.minimum(p.max(0) + 25, [640, 512]).astype(int)
        c = im[y0:y1, x0:x1].copy()
        cv2.polylines(c, [(p - [x0, y0]).astype(np.int32)], True, (0, 255, 0), 1)
        c = cv2.resize(c, (120, 150), interpolation=cv2.INTER_NEAREST)
        tiles.append(c)
    while len(tiles) % 10:
        tiles.append(np.zeros((150, 120, 3), np.uint8))
    cv2.imwrite(str(Path(sys.argv[1]) / f"set_{s}.jpg"), np.vstack([np.hstack(tiles[i:i + 10]) for i in range(0, len(tiles), 10)]))
    print(s, len(items))
