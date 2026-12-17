"""All test MONO frames with n>=NMIN, no V4 hotspot, top z>=ZMIN: crop around argmax module (x4) for audit."""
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
NMIN, ZMIN = float(sys.argv[2]), float(sys.argv[3])
tiles = []
for k, ms in sorted(fr.items()):
    if len(ms) < NMIN or any(m["v4_label"] == "hotspot" for m in ms):
        continue
    top = max(ms, key=lambda r: r["z_mx"])
    if top["z_mx"] < ZMIN:
        continue
    im = cv2.imdecode(np.fromfile(str(ROOT / "資料/test/9_30_test_set" / k), np.uint8), 1)
    p = np.array(sub[k][top["idx"]]["points"], np.float32)
    cx, cy = p.mean(0).astype(int)
    big = cv2.resize(im, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
    cv2.polylines(big, [(p * 4).astype(np.int32)], True, (0, 255, 0), 2)
    x0, y0 = max(cx * 4 - 160, 0), max(cy * 4 - 120, 0)
    c = big[y0:y0 + 240, x0:x0 + 320]
    c = cv2.copyMakeBorder(c, 0, 240 - c.shape[0], 0, 320 - c.shape[1], cv2.BORDER_CONSTANT)
    cv2.putText(c, f"{Path(k).stem} z={top['z_mx']:.1f} n={len(ms)}", (3, 14), 0, 0.45, (0, 255, 255), 1)
    tiles.append(c)
print(len(tiles))
while len(tiles) % 6:
    tiles.append(np.zeros((240, 320, 3), np.uint8))
cv2.imwrite(sys.argv[1], np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]))
