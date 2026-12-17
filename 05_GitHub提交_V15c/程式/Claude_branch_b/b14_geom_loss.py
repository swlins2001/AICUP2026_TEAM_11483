"""Where does module-geometry quality go?  Train OOF polygons (V1 pipeline, leave-group-out) vs ALL GT modules.
For each GT: best IoU with any prediction -> missed (<0.3) / merged-or-partial (0.3-0.75) / ok (>=0.75, mean IoU).
For each pred: best IoU with any GT -> spurious (<0.3).  python b14_geom_loss.py [step]"""
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon
from shapely.strtree import STRtree

ROOT = Path(__file__).resolve().parents[2]
TR = ROOT / "資料/Train/9_16_train_set"
oof = pickle.load(open(ROOT / "程式/Gemini/artifacts_v1/oof_polygons_v1.pkl", "rb"))
step = int(sys.argv[1]) if len(sys.argv) > 1 else 4


def P(p):
    p = np.array(p, float)
    if len(p) == 2:
        (a, b), (c, d) = p
        p = np.array([[a, b], [c, b], [c, d], [a, d]])
    g = Polygon(p)
    return g if g.is_valid else g.buffer(0)


acc = defaultdict(list)
for k in sorted(oof)[::step]:
    mod = k.split("/")[1]
    gts = [P(s["points"]) for s in json.load(open(TR / k.replace("image", "label").replace(".jpg", ".json"), encoding="utf-8"))["shapes"]]
    prs = [P(p) for p in oof[k]]
    if not prs:
        acc[(mod, "gt")] += [0.0] * len(gts)
        continue
    tree = STRtree(prs)
    for g in gts:
        best = max((g.intersection(prs[i]).area / g.union(prs[i]).area for i in tree.query(g)), default=0.0)
        acc[(mod, "gt")].append(best)
    gtree = STRtree(gts) if gts else None
    for p in prs:
        best = max((p.intersection(gts[i]).area / p.union(gts[i]).area for i in gtree.query(p)), default=0.0) if gtree else 0.0
        acc[(mod, "pr")].append(best)
for mod in ("EO", "IR"):
    g = np.array(acc[(mod, "gt")])
    p = np.array(acc[(mod, "pr")])
    ok = g[g >= 0.75]
    print(f"{mod}: GT n={len(g)}  missed(<0.3)={np.mean(g<0.3):.3f}  partial/merged(0.3-0.75)={np.mean((g>=0.3)&(g<0.75)):.3f}"
          f"  ok={np.mean(g>=0.75):.3f} meanIoU(ok)={ok.mean():.3f} | pred n={len(p)} spurious(<0.3)={np.mean(p<0.3):.3f}")
    print(f"     IoU deciles of ok: {np.round(np.quantile(ok,[.1,.25,.5,.75,.9]),3)}")
