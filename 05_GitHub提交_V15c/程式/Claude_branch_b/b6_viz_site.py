"""Zoomed crops around argmax-z_mx module (green) for test frames assigned to a site. python b6_viz_site.py out.jpg G02 [max]"""
import collections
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
fr = collections.defaultdict(list)
for r in pickle.load(open(ART / "mono_feats_test.pkl", "rb")):
    fr[r["key"]].append(r)
keys = sorted(k for k, v in site.items() if v[0] == sys.argv[2])[: int(sys.argv[3]) if len(sys.argv) > 3 else 36]
tiles = []
for k in keys:
    top = max(fr[k], key=lambda r: r["z_mx"])
    im = cv2.imdecode(np.fromfile(str(ROOT / "資料/test/9_30_test_set" / k), np.uint8), 1)
    big = cv2.resize(im, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    for o in sub[k]:
        if o["label"] == "hotspot":
            cv2.polylines(big, [(np.array(o["points"]) * 3).astype(np.int32)], True, (0, 0, 255), 3)
    p = np.array(sub[k][top["idx"]]["points"], np.float32) * 3
    cv2.polylines(big, [p.astype(np.int32)], True, (0, 255, 0), 2)
    cx, cy = p.mean(0).astype(int)
    x0, y0 = max(cx - 160, 0), max(cy - 120, 0)
    c = big[y0:y0 + 240, x0:x0 + 320]
    c = cv2.copyMakeBorder(c, 0, 240 - c.shape[0], 0, 320 - c.shape[1], cv2.BORDER_CONSTANT)
    cv2.putText(c, f"{Path(k).stem} z={top['z_mx']:.1f} s={site[k][1]:.2f}", (3, 14), 0, 0.45, (0, 255, 255), 1)
    tiles.append(c)
while len(tiles) % 6:
    tiles.append(np.zeros((240, 320, 3), np.uint8))
cv2.imwrite(sys.argv[1], np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]))
print(len(keys))
