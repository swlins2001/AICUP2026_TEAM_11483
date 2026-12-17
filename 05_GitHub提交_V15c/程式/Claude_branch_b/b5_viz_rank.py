"""Visual audit by rank bins: python b5_viz_rank.py <out_dir> <field> [pkl]"""
import pickle
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TEST_DIR = ROOT / "資料" / "test" / "9_30_test_set"
ART = Path(__file__).resolve().parent / "artifacts_b"
OUT, FIELD = Path(sys.argv[1]), sys.argv[2]
rows = pickle.load(open(ART / (sys.argv[3] if len(sys.argv) > 3 else "color_blobs.pkl"), "rb"))
rows = sorted([r for r in rows if r.get("dedge", 99) >= 3.5], key=lambda r: -r[FIELD])
print("thresholds at ranks", [(i, round(rows[i][FIELD], 1)) for i in (300, 600, 900, 1200, 1600, 2200)])
cache = {}
random.seed(2)
for lo, hi in [(0, 300), (300, 600), (600, 900), (900, 1200), (1200, 1600), (1600, 2200)]:
    sel = random.sample(rows[lo:hi], 30)
    tiles = []
    for r in sel:
        k = r["key"]
        if k not in cache:
            cache[k] = cv2.imdecode(np.fromfile(str(TEST_DIR / k), np.uint8), 1)
        im = cache[k]
        cx, cy = int(r["cx"]), int(r["cy"])
        x0, y0 = max(cx - 40, 0), max(cy - 40, 0)
        c = im[y0:y0 + 80, x0:x0 + 80].copy()
        c = cv2.copyMakeBorder(c, 0, 80 - c.shape[0], 0, 80 - c.shape[1], cv2.BORDER_CONSTANT)
        c = cv2.resize(c, (160, 160), interpolation=cv2.INTER_NEAREST)
        cv2.circle(c, ((cx - x0) * 2, (cy - y0) * 2), 14, (0, 255, 0), 1)
        cv2.putText(c, f"{r[FIELD]:.0f}", (2, 12), 0, 0.4, (0, 255, 0) if r["v4_label"] == "hotspot" else (255, 255, 255), 1)
        tiles.append(c)
    g = np.vstack([np.hstack(tiles[i:i + 10]) for i in range(0, 30, 10)])
    cv2.imwrite(str(OUT / f"rank_{FIELD}_{lo}_{hi}.jpg"), g)
