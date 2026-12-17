"""Zoomed views: python b6_zoom.py <out.jpg> <sub.json> test_607 test_469 ... | train frames via train_0005 (GT polygons)."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sub = json.load(open(sys.argv[2], encoding="utf-8"))
tiles = []
for t in sys.argv[3:]:
    if t.startswith("train"):
        im = cv2.imdecode(np.fromfile(str(ROOT / f"資料/Train/9_16_train_set/train/IR/image/{t}.jpg"), np.uint8), 1)
        lab = json.load(open(ROOT / f"資料/Train/9_16_train_set/train/IR/label/{t}.json", encoding="utf-8"))["shapes"]
    else:
        k = f"test/IR/image/{t}.jpg"
        im = cv2.imdecode(np.fromfile(str(ROOT / "資料/test/9_30_test_set" / k), np.uint8), 1)
        lab = sub[k]
    fg = im.max(2) > 15
    ys, xs = np.where(fg)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    big = cv2.resize(im, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    for o in lab:
        p = (np.array(o["points"], np.float32) * 3).astype(np.int32)
        cv2.polylines(big, [p], True, (0, 255, 0) if o["label"] == "hotspot" else (255, 160, 0), 2 if o["label"] == "hotspot" else 1)
    c = big[y0 * 3:(y1 + 1) * 3, x0 * 3:(x1 + 1) * 3]
    s = 900 / max(c.shape[:2])
    c = cv2.resize(c, None, fx=s, fy=s)
    c = cv2.copyMakeBorder(c, 0, 900 - c.shape[0], 0, 900 - c.shape[1], cv2.BORDER_CONSTANT)
    cv2.putText(c, t, (5, 20), 0, 0.6, (0, 255, 255), 1)
    tiles.append(c)
cv2.imwrite(sys.argv[1], np.hstack(tiles))
