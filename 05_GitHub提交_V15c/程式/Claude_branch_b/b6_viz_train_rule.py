"""Zoomed crops (x4) of train modules selected by the whole-module rule (green) + GT hotspot (red)."""
import collections
import json
import pickle
import random
import sys
from pathlib import Path

import cv2
import numpy as np

import b6_select_hotmod as R

ROOT = Path(__file__).resolve().parents[2]
TR = ROOT / "資料/Train/9_16_train_set/train/IR"
hits = [(k, R.pick(ms)) for k, ms in R.tr.items() if R.pick(ms)]
random.seed(0)
hits = random.sample(hits, 18)
tiles = []
for k, t in hits:
    im = cv2.imdecode(np.fromfile(str(TR / "image" / f"{k}.jpg"), np.uint8), 1)
    shapes = json.load(open(TR / "label" / f"{k}.json", encoding="utf-8"))["shapes"]
    big = cv2.resize(im, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
    p = np.array(shapes[t["idx"]]["points"], np.float32)
    for s in shapes:
        if s["label"] == "hotspot":
            cv2.polylines(big, [(np.array(s["points"]) * 4).astype(np.int32)], True, (0, 0, 255), 2)
    cv2.polylines(big, [(p * 4).astype(np.int32)], True, (0, 255, 0), 2)
    cx, cy = (p.mean(0) * 4).astype(int)
    x0, y0 = max(cx - 160, 0), max(cy - 120, 0)
    c = big[y0:y0 + 240, x0:x0 + 320]
    c = cv2.copyMakeBorder(c, 0, 240 - c.shape[0], 0, 320 - c.shape[1], cv2.BORDER_CONSTANT)
    cv2.putText(c, f"{k} {t['group']} zmed={t['z_med']:.1f}", (3, 14), 0, 0.45, (0, 255, 255), 1)
    tiles.append(c)
cv2.imwrite(sys.argv[1], np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, 18, 6)]))
