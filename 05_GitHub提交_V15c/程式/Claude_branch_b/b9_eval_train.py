"""Evaluate mask-derived module polygons against ALL train GT modules (label-agnostic geometry), per modality & group,
and compare with the existing pipeline's OOF polygons (artifacts_v1/oof_polygons_v1.pkl) when available."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from b9_maskmod import module_polys
from b9_tiou import TIoU

ROOT = Path(__file__).resolve().parents[2]
TR = ROOT / "資料/Train/9_16_train_set/train"
grp = {r["frame_id"]: r["group"] for r in csv.DictReader(open(ROOT / "資料/test/SolarDefectDataset_supplement/train_groups.csv", encoding="utf-8"))}
off = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
step = int(sys.argv[2]) if len(sys.argv) > 2 else 3
acc = defaultdict(TIoU)
for mod in ("EO", "IR"):
    for fid in sorted(grp)[::step]:
        img = cv2.imdecode(np.fromfile(str(TR / mod / "image" / f"{fid}.jpg"), np.uint8), 1)
        gts = [s["points"] for s in json.load(open(TR / mod / "label" / f"{fid}.json", encoding="utf-8"))["shapes"]]
        pr = module_polys(img, off=off)
        acc[(mod, "ALL")].add(gts, pr)
        acc[(mod, grp[fid])].add(gts, pr)
for k in sorted(acc):
    f, r, p = acc[k].f1()
    print(k, f"F1={f:.4f} R={r:.4f} P={p:.4f} GT={acc[k].ng} PR={acc[k].np}")
