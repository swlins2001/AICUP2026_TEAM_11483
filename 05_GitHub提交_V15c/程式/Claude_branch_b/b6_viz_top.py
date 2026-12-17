"""Test MONO frames: argmax-z module (green) vs V4 hotspots (red). python b6_viz_top.py <out.jpg> zlo zhi nmin nmax [seed]"""
import collections
import json
import pickle
import random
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
zlo, zhi, nmin, nmax = map(float, sys.argv[2:6])
cand = []
for k, ms in fr.items():
    top = max(ms, key=lambda r: r["z_mx"])
    if zlo <= top["z_mx"] < zhi and nmin <= len(ms) < nmax:
        cand.append((k, top))
random.seed(int(sys.argv[6]) if len(sys.argv) > 6 else 0)
cand = random.sample(cand, min(20, len(cand)))
tiles = []
for k, top in cand:
    im = cv2.imdecode(np.fromfile(str(ROOT / "資料/test/9_30_test_set" / k), np.uint8), 1)
    for o in sub[k]:
        if o["label"] == "hotspot":
            cv2.polylines(im, [np.array(o["points"], np.int32)], True, (0, 0, 255), 5)
    cv2.polylines(im, [np.array(sub[k][top["idx"]]["points"], np.int32)], True, (0, 255, 0), 2)
    im = cv2.resize(im, (400, 320))
    cv2.putText(im, f"{Path(k).stem} z={top['z_mx']:.1f} n={len(fr[k])}", (4, 16), 0, 0.5, (0, 255, 255), 1)
    tiles.append(im)
while len(tiles) % 5:
    tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(sys.argv[1], np.vstack([np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)]))
print(len(cand))
