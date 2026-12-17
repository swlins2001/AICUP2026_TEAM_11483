"""Full frames of test MONO frames assigned to a train site; hotspots of a submission in red. python ... out.jpg G03 sub.json [start] [n]"""
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ART = Path(__file__).resolve().parent / "artifacts_b"
site = pickle.load(open(ART / "site_knn.pkl", "rb"))
sub = json.load(open(sys.argv[3], encoding="utf-8"))
start = int(sys.argv[4]) if len(sys.argv) > 4 else 0
n = int(sys.argv[5]) if len(sys.argv) > 5 else 24
keys = sorted(k for k, v in site.items() if v[0] == sys.argv[2])[start:start + n]
tiles = []
for k in keys:
    im = cv2.imdecode(np.fromfile(str(ROOT / "資料/test/9_30_test_set" / k), np.uint8), 1)
    for o in sub[k]:
        if o["label"] == "hotspot":
            cv2.polylines(im, [np.array(o["points"], np.int32)], True, (0, 0, 255), 3)
    im = cv2.resize(im, (320, 256))
    cv2.putText(im, Path(k).stem, (3, 14), 0, 0.45, (0, 255, 255), 1)
    tiles.append(im)
while len(tiles) % 6:
    tiles.append(np.zeros((256, 320, 3), np.uint8))
cv2.imwrite(sys.argv[1], np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]))
print(len(keys))
