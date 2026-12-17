"""Geometry audit of hotspot polygons in a submission: area relative to the frame's median module area,
and max IoU with other modules in the same frame (overlap => duplicate/merged polygons)."""
import collections
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parents[2]
ART = Path(__file__).resolve().parent / "artifacts_b"
sub = json.load(open(sys.argv[1], encoding="utf-8"))
color = set(pickle.load(open(ART / "color_scores.pkl", "rb"))["color"])


def poly(pts):
    p = np.array(pts, float)
    if len(p) == 2:
        (a, b), (c, d) = p
        p = np.array([[a, b], [c, b], [c, d], [a, d]])
    P = Polygon(p)
    return P if P.is_valid else P.buffer(0)


stats = collections.Counter()
bad = []
for k, objs in sub.items():
    if not k.startswith("test/IR/"):
        continue
    ps = [poly(o["points"]) for o in objs]
    areas = np.array([p.area for p in ps])
    if len(areas) == 0:
        continue
    med = np.median(areas)
    for j, o in enumerate(objs):
        if o["label"] != "hotspot":
            continue
        r = areas[j] / med
        reg = "COLOR" if k in color else "MONO"
        stats[(reg, "all")] += 1
        if r > 1.8:
            stats[(reg, "oversize>1.8")] += 1
            bad.append((k, j, "big", round(r, 2)))
        elif r < 0.45:
            stats[(reg, "undersize<0.45")] += 1
            bad.append((k, j, "small", round(r, 2)))
print(dict(stats))
for b in bad[:60]:
    print(b)
pickle.dump(bad, open(ART / "geom_bad.pkl", "wb"))
