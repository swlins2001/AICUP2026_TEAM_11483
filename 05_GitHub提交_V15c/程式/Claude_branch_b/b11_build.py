"""Build hotspot measurement files on top of a base submission (the V6 edge file).
  add-mono  <thr> : flip MONO IR solar_panel modules with V4 cons >= thr to hotspot (one per V4 parent module)
  add-color <thr> : same on COLOR IR frames
  drop-mono       : flip every MONO hotspot back to solar_panel
Reason for added hotspots = V4 root-cause head (cause_ir te_cause) of that module.
Also reports how many added modules were already hotspot in V5 (set already measured on the leaderboard).
python b11_build.py <base.json> <mode> [thr]"""
import json
import pickle
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Gemini"))
import gemini_common as gc  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ART = Path(__file__).resolve().parent / "artifacts_b"
KIT = ROOT / "資料/test/author-kit_1012"
A1 = ROOT / "程式/Gemini/artifacts_v1"
A4 = ROOT / "程式/Gemini/artifacts_v4"
V5 = ROOT / "產出/branch_b/summit_v5_colorcell_t50_20261125_111356.json"

base = Path(sys.argv[1])
mode = sys.argv[2]
thr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
sub = json.load(open(base, encoding="utf-8"))
sc = pickle.load(open(ART / f"ir_scores_{base.stem}.pkl", "rb"))
pack = pickle.load(open(A1 / "features_IR_v1.pkl", "rb"))
cause = pickle.load(open(A4 / "v4_fusion_results.pkl", "rb"))["cause_ir"]["te_cause"]
v5 = json.load(open(V5, encoding="utf-8"))


def as_poly(pts):
    p = np.array(pts, np.float32)
    if len(p) == 2:
        (a, b), (c, d) = p
        p = np.array([[a, b], [c, b], [c, d], [a, d]], np.float32)
    return p


def in_v5_hot(k, pts):
    c = tuple(map(float, as_poly(pts).mean(0)))
    return any(o["label"] == "hotspot" and cv2.pointPolygonTest(as_poly(o["points"]), c, False) >= 0 for o in v5[k])


n = n_v5 = 0
for k, rows in sc.items():
    objs = sub[k]
    assert len(objs) == len(rows), k
    if mode == "drop-mono":
        for o, r in zip(objs, rows):
            if not r["color"] and o["label"] == "hotspot":
                o["label"] = "solar_panel"
                o.pop("reason", None)
                n += 1
        continue
    want_color = mode == "add-color"
    hot_parents = {r["v4i"] for o, r in zip(objs, rows) if o["label"] == "hotspot"}
    s = pack["te_slices"][k][0]
    for o, r in zip(objs, rows):
        if r["color"] != want_color or o["label"] != "solar_panel" or r["cons"] < thr or r["v4i"] in hot_parents:
            continue
        hot_parents.add(r["v4i"])
        o["label"] = "hotspot"
        o["reason"] = gc.REASONS[cause[s + r["v4i"]]]
        n += 1
        n_v5 += in_v5_hot(k, o["points"])
tag = mode + (f"{thr:g}".replace(".", "p") if mode != "drop-mono" else "")
out = ROOT / "產出/branch_b" / f"TEST_{tag}_{base.stem}.json"
with open(out, "w", encoding="utf-8") as f:
    json.dump(sub, f, ensure_ascii=False, allow_nan=False)
tot = sum(o["label"] == "hotspot" for objs in sub.values() for o in objs)
print(f"{mode} thr={thr}: changed {n} (already hotspot in V5: {n_v5}); total hotspots now {tot} -> {out.name}")
r = subprocess.run([sys.executable, str(KIT / "make_submission.py"), "--check", str(out), "--test-images", str(KIT / "test_images.csv")],
                   capture_output=True, text=True, encoding="utf-8")
print(r.stdout[-400:], r.stderr[-300:], "exit", r.returncode)
