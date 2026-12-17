"""Crops of the top-z_p90 module (green) for listed test frames; V4 hotspots red. python b6_viz_list.py out.jpg 176 593 ..."""
import collections
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ART = Path(__file__).resolve().parent / "artifacts_b"
sub = json.load(open(ROOT / "產出/gemini/summit_v4_logo_e88_c48_w68_20261125_095331_v4.json", encoding="utf-8"))
fr = collections.defaultdict(list)
for r in pickle.load(open(ART / "mono_feats_test.pkl", "rb")):
    fr[r["key"]].append(r)
tiles = []
for t in sys.argv[2:]:
    k = f"test/IR/image/test_{t}.jpg"
    ms = fr[k]
    top = max(ms, key=lambda r: r["z_p90"])
    im = cv2.imdecode(np.fromfile(str(ROOT / "資料/test/9_30_test_set" / k), np.uint8), 1)
    full = im.copy()
    for o in sub[k]:
        if o["label"] == "hotspot":
            cv2.polylines(full, [np.array(o["points"], np.int32)], True, (0, 0, 255), 3)
    cv2.polylines(full, [np.array(sub[k][top["idx"]]["points"], np.int32)], True, (0, 255, 0), 2)
    full = cv2.resize(full, (400, 320))
    cv2.putText(full, f"{t} zp90={top['z_p90']:.1f} hot={top['hot_frac']:.2f} zmed={top['z_med']:.1f}", (3, 14), 0, 0.45, (0, 255, 255), 1)
    tiles.append(full)
while len(tiles) % 4:
    tiles.append(np.zeros((320, 400, 3), np.uint8))
cv2.imwrite(sys.argv[1], np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
