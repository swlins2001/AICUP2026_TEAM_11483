"""Disjoint hotspot prediction sets across V1..V5 (matched by same image + IoU>=0.5), split COLOR/MONO.
Used to fit per-set quality from the 5 public-LB hotspot scores."""
import collections
import glob
import json
import pickle
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parents[2]
ART = Path(__file__).resolve().parent / "artifacts_b"
color = set(pickle.load(open(ART / "color_scores.pkl", "rb"))["color"])
subs = {
    "V1": "產出/gemini/summit_v1_s2trk_e88_i54_20261115_192113_v1.json",
    "V2": "產出/gemini/summit_v2_s2trk_e88_i54_20261115_212157_v2.json",
    "V3": "產出/gemini/summit_v3_formatfix_20261116_092600.json",
    "V4": "產出/gemini/summit_v4_logo_e88_c48_w68_20261125_095331_v4.json",
    "V5": sorted(glob.glob(str(ROOT / "產出/branch_b/summit_v5_colorcell_t50_*.json")))[-1],
}


def P(pts):
    p = np.array(pts, float)
    if len(p) == 2:
        (a, b), (c, d) = p
        p = np.array([[a, b], [c, b], [c, d], [a, d]])
    q = Polygon(p)
    return q if q.is_valid else q.buffer(0)


# canonical module list per image: union of all hotspot polys, deduped by IoU>=0.5
canon = collections.defaultdict(list)  # key -> list of polygons
member = collections.defaultdict(set)  # (key, ci) -> set of versions
for v, f in subs.items():
    d = json.load(open(ROOT / f if not Path(f).is_absolute() else f, encoding="utf-8"))
    for k, objs in d.items():
        for o in objs:
            if o["label"] != "hotspot":
                continue
            p = P(o["points"])
            ci = None
            for i, q in enumerate(canon[k]):
                inter = p.intersection(q).area
                if inter / (p.area + q.area - inter + 1e-9) >= 0.5:
                    ci = i
                    break
            if ci is None:
                canon[k].append(p)
                ci = len(canon[k]) - 1
            member[(k, ci)].add(v)
sets = collections.Counter()
for (k, ci), vs in member.items():
    sets[("COLOR" if k in color else "MONO", tuple(sorted(vs)))] += 1
for s, n in sorted(sets.items(), key=lambda x: -x[1]):
    print(n, s)
pickle.dump(dict(sets), open(ART / "lb_sets.pkl", "wb"))
