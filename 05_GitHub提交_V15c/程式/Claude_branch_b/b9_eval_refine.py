"""OOF polygons (existing pipeline, label-agnostic) vs refined versions, official TIoU vs ALL GT modules, on train.
python b9_eval_refine.py <step> <grow> <off> <fill_thr>"""
import csv
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from b9_refine import refine
from b9_tiou import TIoU

ROOT = Path(__file__).resolve().parents[2]
TR = ROOT / "資料/Train/9_16_train_set"
oof = pickle.load(open(ROOT / "程式/Gemini/artifacts_v1/oof_polygons_v1.pkl", "rb"))
grp = {r["frame_id"]: r["group"] for r in csv.DictReader(open(ROOT / "資料/test/SolarDefectDataset_supplement/train_groups.csv", encoding="utf-8"))}
step, grow, off, ft = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
acc = defaultdict(TIoU)
for k in sorted(oof)[::step]:
    mod = k.split("/")[1]
    fid = Path(k).stem
    img = cv2.imdecode(np.fromfile(str(TR / k), np.uint8), 1)
    gts = [s["points"] for s in json.load(open(TR / k.replace("image", "label").replace(".jpg", ".json"), encoding="utf-8"))["shapes"]]
    base = oof[k]
    minn = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    ref = refine(img, base, grow=grow, off=off, fill_thr=ft) if len(base) >= minn else base
    for tag, pr in (("base", base), ("refined", ref)):
        acc[(mod, tag, "ALL")].add(gts, pr)
        acc[(mod, tag, grp[fid])].add(gts, pr)
for mod in ("EO", "IR"):
    for g in ["ALL"] + sorted(set(grp.values())):
        b = acc[(mod, "base", g)].f1()
        r = acc[(mod, "refined", g)].f1()
        print(f"{mod} {g:4s} base F1={b[0]:.4f} (R{b[1]:.3f} P{b[2]:.3f}) -> refined F1={r[0]:.4f} (R{r[1]:.3f} P{r[2]:.3f})  d={r[0]-b[0]:+.4f}")
