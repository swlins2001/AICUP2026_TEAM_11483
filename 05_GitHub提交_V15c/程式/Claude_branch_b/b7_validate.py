"""Validate b7_split on TRAIN: merge adjacent GT module pairs/triples (convex hull of union) and check that the
splitter recovers the originals.  Reports success rate and mean TIoU-style r(g)=IoU*cover before/after."""
import glob
import json
import random
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union

from b7_split import as_poly, split_polygon

ROOT = Path(__file__).resolve().parents[2]
random.seed(0)


def P(pts):
    q = Polygon(as_poly(pts))
    return q if q.is_valid else q.buffer(0)


def rg(g, preds):
    best = max(preds, key=lambda p: p.intersection(g).area)
    inter = best.intersection(g).area
    if inter <= 0:
        return 0.0
    return inter / (g.area + best.area - inter) * inter / g.area


res = {"EO": [], "IR": []}
single_split = {"EO": [0, 0], "IR": [0, 0]}
for mod in ("EO", "IR"):
    files = sorted(glob.glob(str(ROOT / f"資料/Train/9_16_train_set/train/{mod}/label/*.json")))
    random.shuffle(files)
    for f in files[:250]:
        sh = json.load(open(f, encoding="utf-8"))["shapes"]
        if len(sh) < 3:
            continue
        img = cv2.imdecode(np.fromfile(f.replace("label", "image").replace(".json", ".jpg"), np.uint8), 1)
        polys = [P(s["points"]) for s in sh]
        ref = float(np.percentile([p.area for p in polys], 75))
        # false-split check on single modules
        for s in random.sample(sh, min(3, len(sh))):
            single_split[mod][1] += 1
            if split_polygon(img, s["points"], ref) is not None:
                single_split[mod][0] += 1
        # merged groups: a module + its touching neighbours (1 or 2)
        i = random.randrange(len(polys))
        nb = [j for j in range(len(polys)) if j != i and polys[i].buffer(3).intersects(polys[j])]
        if not nb:
            continue
        grp = [i] + random.sample(nb, min(len(nb), random.choice([1, 1, 2])))
        hull = unary_union([polys[j].buffer(2) for j in grp]).convex_hull
        merged = np.array(hull.exterior.coords)[:-1].tolist()
        gts = [polys[j] for j in grp]
        before = np.mean([rg(g, [hull]) for g in gts])
        out = split_polygon(img, merged, ref)
        if out is None:
            res[mod].append((len(grp), before, before, 0))
            continue
        pieces = [P(q) for q in out]
        after = np.mean([rg(g, pieces) for g in gts])
        res[mod].append((len(grp), before, after, len(pieces)))
for mod, r in res.items():
    a = np.array(r)
    ok = (a[:, 3] == a[:, 0]).mean()
    print(f"{mod}: merged cases {len(a)}  split-count-correct {ok:.2%}  none {(a[:, 3] == 0).mean():.2%}  "
          f"mean r(g) before {a[:, 1].mean():.3f} -> after {a[:, 2].mean():.3f}")
    print(f"   false split on single GT modules: {single_split[mod][0]}/{single_split[mod][1]}")
