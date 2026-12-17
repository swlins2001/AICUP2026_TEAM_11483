"""Overlay a submission's hotspots on IR frames: python b5_viz_frames.py <sub.json> <out_dir> test_524 test_098 ..."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sub = json.load(open(sys.argv[1], encoding="utf-8"))
out = Path(sys.argv[2])
tiles = []
for t in sys.argv[3:]:
    k = f"test/IR/image/{t}.jpg"
    im = cv2.imdecode(np.fromfile(str(ROOT / "資料/test/9_30_test_set" / k), np.uint8), 1)
    raw = im.copy()
    for o in sub[k]:
        if o["label"] == "hotspot":
            cv2.polylines(im, [np.array(o["points"], np.int32)], True, (0, 255, 0), 2)
    tiles.append(np.hstack([raw, im]))
cv2.imwrite(str(out / "v5_frames.jpg"), np.vstack(tiles))
