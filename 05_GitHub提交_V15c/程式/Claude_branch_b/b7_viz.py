"""Audit split cases: original merged polygon (red) vs pieces (green). python b7_viz.py out.jpg EO|IR seed"""
import pickle
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ART = Path(__file__).resolve().parent / "artifacts_b"
log = [l for l in pickle.load(open(ART / "split_log.pkl", "rb")) if f"/{sys.argv[2]}/" in l[0]]
random.seed(int(sys.argv[3]))
log = random.sample(log, min(24, len(log)))
tiles = []
for k, lab, orig, pieces in log:
    img = cv2.imdecode(np.fromfile(str(ROOT / "資料/test/9_30_test_set" / k), np.uint8), 1)
    o = np.array(orig, np.float32)
    if len(o) == 2:
        (a, b), (c, d) = o
        o = np.array([[a, b], [c, b], [c, d], [a, d]], np.float32)
    x0, y0 = np.maximum(o.min(0) - 30, 0).astype(int)
    x1, y1 = np.minimum(o.max(0) + 30, [img.shape[1], img.shape[0]]).astype(int)
    c = img[y0:y1, x0:x1].copy()
    s = min(300 / c.shape[1], 240 / c.shape[0])
    c = cv2.resize(c, None, fx=s, fy=s)
    cv2.polylines(c, [((o - [x0, y0]) * s).astype(np.int32)], True, (0, 0, 255), 3)
    for q in pieces:
        cv2.polylines(c, [((np.array(q) - [x0, y0]) * s).astype(np.int32)], True, (0, 255, 0), 1)
    c = cv2.copyMakeBorder(c, 0, 240 - c.shape[0], 0, 300 - c.shape[1], cv2.BORDER_CONSTANT)
    cv2.putText(c, f"{Path(k).stem} {lab[:5]} n={len(pieces)}", (3, 14), 0, 0.45, (0, 255, 255), 1)
    tiles.append(c)
while len(tiles) % 6:
    tiles.append(np.zeros((240, 300, 3), np.uint8))
cv2.imwrite(sys.argv[1], np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]))
