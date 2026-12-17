"""Map V4 fused hotspot score (cons_te) + CNN scores to every IR module of a submission (by centroid-in-V4-polygon),
and summarise MONO candidates.  Writes artifacts_b/ir_scores_<stem>.pkl : {key: [score dict per object]}.
python b11_mono_rank.py <sub.json>"""
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ART = Path(__file__).resolve().parent / "artifacts_b"
A1 = ROOT / "程式/Gemini/artifacts_v1"
A4 = ROOT / "程式/Gemini/artifacts_v4"
pack = pickle.load(open(A1 / "features_IR_v1.pkl", "rb"))
te_polys = pickle.load(open(A1 / "test_polygons_v1.pkl", "rb"))
fus = pickle.load(open(A4 / "v4_fusion_results.pkl", "rb"))
cnn = pickle.load(open(A4 / "v4_cnn_preds.pkl", "rb"))
col = pickle.load(open(A4 / "v4_ir_data.pkl", "rb"))["col_te"]
cons = fus["cons_te"]
z = {m: cnn[m]["te_z_cal"] for m in ("convnext_tiny", "convnext_tiny_s2", "resnet34")}
n_p = np.expm1(np.maximum(pack["X_te"][:, 478], 0.0))


def as_poly(pts):
    p = np.array(pts, np.float32)
    if len(p) == 2:
        (a, b), (c, d) = p
        p = np.array([[a, b], [c, b], [c, d], [a, d]], np.float32)
    return p


sub = json.load(open(sys.argv[1], encoding="utf-8"))
out = {}
miss = 0
for k in pack["te_keys"]:
    s, e = pack["te_slices"][k]
    if e <= s:
        continue
    P = [as_poly(p) for p in te_polys[k]]
    rows = []
    for o in sub[k]:
        q = as_poly(o["points"])
        c = tuple(map(float, q.mean(0)))
        j = None
        for i, p in enumerate(P):
            if cv2.pointPolygonTest(p, c, False) >= 0:
                j = i
                break
        if j is None:
            d = [np.linalg.norm(p.mean(0) - q.mean(0)) for p in P]
            j = int(np.argmin(d))
            miss += 1
        r = s + j
        rows.append(dict(v4i=j, cons=float(cons[r]), color=bool(col[r]), n_p=float(n_p[r]),
                         zc=float(z["convnext_tiny"][r]), zc2=float(z["convnext_tiny_s2"][r]), zr=float(z["resnet34"][r]),
                         label=o["label"]))
    out[k] = rows
pickle.dump(out, open(ART / f"ir_scores_{Path(sys.argv[1]).stem}.pkl", "wb"))
print("frames", len(out), "centroid misses", miss)
# MONO summary
mono = [(k, i, r) for k, rs in out.items() for i, r in enumerate(rs) if not r["color"]]
hs = [r["cons"] for _, _, r in mono if r["label"] == "hotspot"]
ns = np.array([r["cons"] for _, _, r in mono if r["label"] != "hotspot"])
print("mono modules", len(mono), "hotspots", len(hs), "cons of hotspots: min %.3f med %.3f" % (min(hs), np.median(hs)))
for t in (0.2, 0.3, 0.4, 0.5, 0.6):
    sel = [(k, r) for k, _, r in mono if r["label"] != "hotspot" and r["cons"] >= t]
    print(f"non-hs mono cons>={t}: {len(sel)} modules in {len(set(k for k, _ in sel))} frames;"
          f" frames w/o any hs: {len(set(k for k, _ in sel) - set(k for k, _, r in mono if r['label']=='hotspot'))}")
fr = Counter(k for k, _, _ in mono)
nh = Counter(k for k, _, r in mono if r["label"] == "hotspot")
bins = Counter()
for k, n in fr.items():
    b = "<12" if n < 12 else ("12-27" if n < 28 else ("28-49" if n < 50 else ">=50"))
    bins[(b, "frames")] += 1
    bins[(b, "hs")] += nh[k]
    bins[(b, "frames_w_hs")] += nh[k] > 0
print(sorted(bins.items()))
