"""Visual audit: random module crops per local-contrast bin (COLOR frames)."""
import pickle
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TEST_DIR = ROOT / "資料" / "test" / "9_30_test_set"
ART = Path(__file__).resolve().parent / "artifacts_b"
OUT = Path(sys.argv[1])
d = pickle.load(open(ART / "color_scores.pkl", "rb"))
rows = d["rows"]
cache = {}
bins = [(30, 40), (40, 50), (50, 60), (60, 75), (75, 95), (95, 999)]
random.seed(1)
for r in rows:
    r["z"], r["px"], r["py"] = r["contrast"], r["cx"], r["cy"]
for lo, hi in bins:
    sel = [r for r in rows if lo <= r["z"] < hi]
    sel = random.sample(sel, min(40, len(sel)))
    tiles = []
    for r in sel:
        k = r["key"]
        if k not in cache:
            cache[k] = cv2.imdecode(np.fromfile(str(TEST_DIR / k), np.uint8), 1)
        im = cache[k]
        cx, cy = int(r["px"]), int(r["py"])
        x0, y0 = max(cx - 40, 0), max(cy - 40, 0)
        c = im[y0:y0 + 80, x0:x0 + 80].copy()
        c = cv2.copyMakeBorder(c, 0, 80 - c.shape[0], 0, 80 - c.shape[1], cv2.BORDER_CONSTANT)
        c = cv2.resize(c, (160, 160), interpolation=cv2.INTER_NEAREST)
        cv2.circle(c, ((cx - x0) * 2, (cy - y0) * 2), 14, (0, 255, 0), 1)
        col = (0, 255, 0) if r["v4_label"] == "hotspot" else (255, 255, 255)
        cv2.putText(c, f"{r['z']:.0f} a{r['area']}", (2, 12), 0, 0.4, col, 1)
        tiles.append(c)
    while len(tiles) % 10:
        tiles.append(np.zeros((160, 160, 3), np.uint8))
    g = np.vstack([np.hstack(tiles[i:i + 10]) for i in range(0, len(tiles), 10)])
    cv2.imwrite(str(OUT / f"cbin_{lo}_{hi}.jpg"), g)
