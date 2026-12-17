"""Montage of MONO test IR frames with hotspots of a submission: python b6_viz_mono.py <sub.json> <out.jpg> <seed> [n]"""
import json
import pickle
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ART = Path(__file__).resolve().parent / "artifacts_b"
sub = json.load(open(sys.argv[1], encoding="utf-8"))
color = set(pickle.load(open(ART / "color_scores.pkl", "rb"))["color"])
keys = sorted(k for k in sub if k.startswith("test/IR/") and k not in color)
random.seed(int(sys.argv[3]))
n = int(sys.argv[4]) if len(sys.argv) > 4 else 24
sel = random.sample(keys, n)
tiles = []
for k in sel:
    im = cv2.imdecode(np.fromfile(str(ROOT / "資料/test/9_30_test_set" / k), np.uint8), 1)
    nh = 0
    for o in sub[k]:
        p = np.array(o["points"], np.int32)
        if o["label"] == "hotspot":
            cv2.polylines(im, [p], True, (0, 255, 0), 3)
            nh += 1
        else:
            cv2.polylines(im, [p], True, (255, 160, 0), 1)
    im = cv2.resize(im, (400, 320))
    cv2.putText(im, f"{Path(k).stem} n={len(sub[k])} hs={nh}", (4, 16), 0, 0.5, (0, 255, 255), 1)
    tiles.append(im)
cols = 4
g = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
cv2.imwrite(sys.argv[2], g)
