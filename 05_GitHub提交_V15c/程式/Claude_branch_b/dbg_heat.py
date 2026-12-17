import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

import b5_color_scores as cs

d = pickle.load(open(cs.ART / "color_scores.pkl", "rb"))
k = f"test/IR/image/{sys.argv[2]}.jpg"
im = cv2.imdecode(np.fromfile(str(cs.TEST_DIR / k), np.uint8), 1)
heat = cs.invert(im, d["cube"])
hs = cv2.GaussianBlur(heat, (3, 3), 0)
hs = cv2.morphologyEx(hs, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
op = cv2.morphologyEx(hs, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
th = np.clip((hs - op) * 3, 0, 255)
cv2.imwrite(str(Path(sys.argv[1]) / "dbg_heat.jpg"), np.hstack([cv2.cvtColor(heat.astype(np.uint8), cv2.COLOR_GRAY2BGR), cv2.cvtColor(th.astype(np.uint8), cv2.COLOR_GRAY2BGR)]))
