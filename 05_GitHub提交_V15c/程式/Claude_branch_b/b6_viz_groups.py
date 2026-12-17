"""One sample frame per train group (with GT hotspots red). python b6_viz_groups.py out.jpg G05 G06 ..."""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TR = ROOT / "資料/Train/9_16_train_set/train/IR"
grp = {}
for r in csv.DictReader(open(ROOT / "資料/test/SolarDefectDataset_supplement/train_groups.csv", encoding="utf-8")):
    grp.setdefault(r["group"], []).append(r["frame_id"])
tiles = []
for g in sys.argv[2:]:
    for fid in (grp[g][0], grp[g][len(grp[g]) // 2]):
        im = cv2.imdecode(np.fromfile(str(TR / "image" / f"{fid}.jpg"), np.uint8), 1)
        for s in json.load(open(TR / "label" / f"{fid}.json", encoding="utf-8"))["shapes"]:
            if s["label"] == "hotspot":
                cv2.polylines(im, [np.array(s["points"], np.int32)], True, (0, 0, 255), 3)
        im = cv2.resize(im, (400, 320))
        cv2.putText(im, f"{g} {fid}", (3, 14), 0, 0.5, (0, 255, 255), 1)
        tiles.append(im)
while len(tiles) % 4:
    tiles.append(np.zeros((320, 400, 3), np.uint8))
cv2.imwrite(sys.argv[1], np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
