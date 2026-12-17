"""Train G02 frames whose top-z_p90 module (green) >= 4, GT hotspot in red. Crops x3 around both."""
import collections
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ART = Path(__file__).resolve().parent / "artifacts_b"
TR = ROOT / "資料/Train/9_16_train_set/train/IR"
fr = collections.defaultdict(list)
for r in pickle.load(open(ART / "mono_feats_train.pkl", "rb")):
    fr[r["key"]].append(r)
grp = sys.argv[2]
tiles = []
for k, ms in sorted(fr.items()):
    if ms[0]["group"] != grp:
        continue
    t = max(ms, key=lambda r: r["z_p90"])
    if t["z_p90"] < float(sys.argv[3]):
        continue
    im = cv2.imdecode(np.fromfile(str(TR / "image" / f"{k}.jpg"), np.uint8), 1)
    shapes = json.load(open(TR / "label" / f"{k}.json", encoding="utf-8"))["shapes"]
    for s in shapes:
        if s["label"] == "hotspot":
            cv2.polylines(im, [np.array(s["points"], np.int32)], True, (0, 0, 255), 2)
    cv2.polylines(im, [np.array(shapes[t["idx"]]["points"], np.int32)], True, (0, 255, 0), 1)
    fg = im.max(2) > 15
    ys, xs = np.where(fg)
    c = im[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    s = min(480 / c.shape[1], 300 / c.shape[0])
    c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
    c = cv2.copyMakeBorder(c, 0, 300 - c.shape[0], 0, 480 - c.shape[1], cv2.BORDER_CONSTANT)
    cv2.putText(c, f"{k} zp90={t['z_p90']:.1f}", (3, 14), 0, 0.45, (0, 255, 255), 1)
    tiles.append(c)
tiles = tiles[:12]
print(len(tiles))
while len(tiles) % 3:
    tiles.append(np.zeros((300, 480, 3), np.uint8))
cv2.imwrite(sys.argv[1], np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]))
