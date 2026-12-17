"""Crops (x2, with context) of every V4 MONO hotspot in frames assigned to given sites. python b6_viz_v4hs.py out.jpg G07 G09 ..."""
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ART = Path(__file__).resolve().parent / "artifacts_b"
site = pickle.load(open(ART / "site_knn.pkl", "rb"))
sub = json.load(open(ROOT / "產出/gemini/summit_v4_logo_e88_c48_w68_20261125_095331_v4.json", encoding="utf-8"))
tiles = []
for k in sorted(site):
    if site[k][0] not in sys.argv[2:]:
        continue
    im = cv2.imdecode(np.fromfile(str(ROOT / "資料/test/9_30_test_set" / k), np.uint8), 1)
    for o in sub[k]:
        if o["label"] != "hotspot":
            continue
        p = np.array(o["points"], np.float32)
        x0, y0 = np.maximum(p.min(0) - 40, 0).astype(int)
        x1, y1 = np.minimum(p.max(0) + 40, [640, 512]).astype(int)
        c = im[y0:y1, x0:x1].copy()
        cv2.polylines(c, [(p - [x0, y0]).astype(np.int32)], True, (0, 0, 255), 1)
        s = min(240 / c.shape[1], 200 / c.shape[0])
        c = cv2.resize(c, None, fx=s, fy=s)
        c = cv2.copyMakeBorder(c, 0, 200 - c.shape[0], 0, 240 - c.shape[1], cv2.BORDER_CONSTANT)
        cv2.putText(c, f"{Path(k).stem[5:]} {site[k][0]} {'STR' if '二極體' in o['reason'] else 'INT' if '隱裂' in o['reason'] else 'OTH'}", (3, 14), 0, 0.42, (0, 255, 255), 1)
        tiles.append(c)
print(len(tiles))
while len(tiles) % 8:
    tiles.append(np.zeros((200, 240, 3), np.uint8))
cv2.imwrite(sys.argv[1], np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]))
