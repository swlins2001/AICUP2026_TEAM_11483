"""Show each geometry-flagged hotspot polygon (red) with all frame polygons (blue) on the full frame."""
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ART = Path(__file__).resolve().parent / "artifacts_b"
sub = json.load(open(sys.argv[2], encoding="utf-8"))
bad = [b for b in pickle.load(open(ART / "geom_bad.pkl", "rb")) if b[2] == sys.argv[3]]
tiles = []
for k, j, kind, r in bad:
    im = cv2.imdecode(np.fromfile(str(ROOT / "資料/test/9_30_test_set" / k), np.uint8), 1)
    for o in sub[k]:
        cv2.polylines(im, [np.array(o["points"], np.int32)], True, (255, 160, 0), 1)
    cv2.polylines(im, [np.array(sub[k][j]["points"], np.int32)], True, (0, 0, 255), 3)
    im = cv2.resize(im, (400, 320))
    cv2.putText(im, f"{Path(k).stem} r={r}", (3, 14), 0, 0.5, (0, 255, 255), 1)
    tiles.append(im)
while len(tiles) % 4:
    tiles.append(np.zeros((320, 400, 3), np.uint8))
cv2.imwrite(sys.argv[1], np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
print(len(bad))
