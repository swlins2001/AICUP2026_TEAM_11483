"""How many solar_panel polygons look like merged multi-module blobs?  Compare area to the frame's 75th-pct
module area (robust to cut edge modules).  Also run the same statistic on TRAIN GT to see the natural rate."""
import collections
import glob
import json
import sys
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parents[2]


def area(pts):
    p = np.array(pts, float)
    if len(p) == 2:
        return abs((p[1, 0] - p[0, 0]) * (p[1, 1] - p[0, 1]))
    P = Polygon(p)
    return (P if P.is_valid else P.buffer(0)).area


def frame_stats(objs, c, tag):
    a = np.array([area(o["points"]) for o in objs])
    if len(a) < 3:
        return
    ref = np.percentile(a, 75)
    for o, x in zip(objs, a):
        c[(tag, o["label"], "all")] += 1
        if x > 1.7 * ref:
            c[(tag, o["label"], ">1.7x")] += 1
        if x > 2.5 * ref:
            c[(tag, o["label"], ">2.5x")] += 1


c = collections.Counter()
sub = json.load(open(sys.argv[1], encoding="utf-8"))
for k, objs in sub.items():
    frame_stats(objs, c, "TEST_" + k.split("/")[1])
for mod in ("EO", "IR"):
    for f in glob.glob(str(ROOT / f"資料/Train/9_16_train_set/train/{mod}/label/*.json")):
        frame_stats(json.load(open(f, encoding="utf-8"))["shapes"], c, "TRAIN_" + mod)
for k in sorted(c):
    print(k, c[k])
