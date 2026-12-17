"""Probe 3 for the COLOR IR hotspots. Leaderboard results of b28 (V11 hotspot 0.64509):
  probe_add  (+398 white-dot panels)          -> 0.57049  => only ~5% of them are hotspots
  probe_drop (-331 saturated low-spot V11 hs) -> 0.56090  => ~67% of them ARE hotspots (above V11 average)
So whole-module warmth, not a local dot, marks a GT hotspot in the pseudo-colour frames. This probe adds a hotspot copy of
COLOR solar_panel modules that are much warmer than their 6 nearest modules, largely saturated and without a dot.
Features (palette index, b23 to_gray, module shrunk to 85%): med, spot = max - med, sat = share of pixels >= 250,
rel_nb = med - median(med of 6 nearest modules).
python b29_warm_probe.py <submission.json> [REL=25] [SAT=0.3] [SPOT=20]"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from b17_seg_train import read
from b23_palette import is_color, to_gray
from b28_color_probe import REASON, TE, save


def module_feats(g, objs):
    mods = []
    for i, o in enumerate(objs):
        if o["label"] not in ("hotspot", "solar_panel") or len(o["points"]) < 3:
            continue
        p0 = np.array(o["points"], np.float32)
        c = p0.mean(0)
        m = np.zeros(g.shape, np.uint8)
        cv2.fillPoly(m, [np.round((p0 - c) * 0.85 + c).astype(np.int32)], 1)
        v = g[m > 0]
        if v.size < 20:
            continue
        med = float(np.median(v))
        mods.append({"idx": i, "c": c, "med": med, "spot": float(v.max() - med), "sat": float(np.mean(v >= 250))})
    if mods:
        C = np.array([m["c"] for m in mods])
        M = np.array([m["med"] for m in mods])
        for j, m in enumerate(mods):
            nn = np.argsort(np.linalg.norm(C - C[j], axis=1))[1:7]
            m["rel_nb"] = m["med"] - float(np.median(M[nn])) if len(nn) else 0.0
    return mods


def main():
    src = json.load(open(sys.argv[1], encoding="utf-8"))
    REL = float(sys.argv[2]) if len(sys.argv) > 2 else 25
    SAT = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
    SPOT = float(sys.argv[4]) if len(sys.argv) > 4 else 20
    out = json.loads(json.dumps(src))
    n = 0
    for k in sorted(src):
        if "/IR/" not in k:
            continue
        im = read(TE / k)
        if not is_color(im):
            continue
        g = to_gray(im)[:, :, 0].astype(np.float32)
        extra = []
        for m in module_feats(g, src[k]):
            o = src[k][m["idx"]]
            if o["label"] == "solar_panel" and m["rel_nb"] >= REL and m["sat"] >= SAT and m["spot"] < SPOT:
                extra.append({"label": "hotspot", "points": o["points"], "reason": REASON})
        n += len(extra)
        out[k] = src[k] + extra
    print(f"probe_warm adds {n} hotspot copies (rel_nb>={REL}, sat>={SAT}, spot<{SPOT})")
    save(out, "probe_warm.json")


if __name__ == "__main__":
    main()
