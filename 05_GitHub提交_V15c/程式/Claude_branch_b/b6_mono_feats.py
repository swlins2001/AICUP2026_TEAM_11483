"""Branch B v6: per-module thermal outlier features for MONO IR frames, identical code for train (GT polygons)
and test (V4/v5 polygons).  Output artifacts_b/mono_feats_{train,test}.pkl (list of per-module dicts).

Per module (frame-relative, robust):
  mx      = max of 3x3-blurred grey heat inside polygon (1px eroded)
  p90,med = 90th pct / median heat inside
  z_mx    = (mx - median_over_modules(mx)) / MAD_over_modules(mx)
  z_med   = same on module median  (whole-module / string-level heating)
  z_p90   = same on p90
  hot_frac= fraction of module pixels > frame-module-median-of-p90 + 3*MAD   (string/large hot area)
  rank_mx = rank of mx within frame (0 = hottest)
"""
import csv
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ART = Path(__file__).resolve().parent / "artifacts_b"
TR = ROOT / "資料/Train/9_16_train_set/train/IR"
TE = ROOT / "資料/test/9_30_test_set"
SUB = ROOT / "產出/gemini/summit_v4_logo_e88_c48_w68_20261125_095331_v4.json"


def as_poly(pts):
    p = np.array(pts, np.float32)
    if len(p) == 2:
        (a, b), (c, d) = p
        p = np.array([[a, b], [c, b], [c, d], [a, d]], np.float32)
    return p


def rz(v):
    v = np.asarray(v, np.float32)
    med = np.median(v)
    mad = np.median(np.abs(v - med)) * 1.4826 + 1e-3
    return (v - med) / mad, mad


def frame_feats(im, polys):
    g = cv2.GaussianBlur(im.mean(2).astype(np.float32) if im.ndim == 3 else im.astype(np.float32), (3, 3), 0)
    h, w = g.shape
    st = []
    for p in polys:
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1)
        me = cv2.erode(m, np.ones((3, 3), np.uint8))
        if me.sum() < 6:
            me = m
        v = g[me.astype(bool)]
        if v.size < 3:
            st.append(None)
            continue
        st.append(dict(mx=float(v.max()), p90=float(np.percentile(v, 90)), med=float(np.median(v)),
                       area=float(cv2.contourArea(p)), npx=int(v.size), vals=v))
    ok = [s for s in st if s is not None]
    if len(ok) < 2:
        return [None] * len(polys)
    zmx, mad_mx = rz([s["mx"] for s in ok])
    zmed, _ = rz([s["med"] for s in ok])
    zp90, mad_p90 = rz([s["p90"] for s in ok])
    ref = np.median([s["p90"] for s in ok])
    areas = np.array([s["area"] for s in ok])
    order = np.argsort(-np.array([s["mx"] for s in ok]))
    rank = np.empty(len(ok), int)
    rank[order] = np.arange(len(ok))
    out, i = [], 0
    for s in st:
        if s is None:
            out.append(None)
            continue
        hot_frac = float((s["vals"] > ref + 3 * mad_p90).mean())
        out.append(dict(z_mx=float(zmx[i]), z_med=float(zmed[i]), z_p90=float(zp90[i]), hot_frac=hot_frac,
                        rank_mx=int(rank[i]), mx_minus_p90=s["mx"] - s["p90"], area_rel=float(s["area"] / np.median(areas)),
                        n_mod=len(ok), mad_mx=float(mad_mx), mean_level=float(np.median([t["med"] for t in ok]))))
        i += 1
    return out


def is_color(im):
    fg = im.max(2) > 30
    if fg.sum() < 100:
        return False
    d = im.max(2).astype(np.int16) - im.min(2).astype(np.int16)
    return float(np.quantile(d[fg], 0.9)) > 25


def main(which):
    rows = []
    if which == "train":
        grp = {r["frame_id"]: r["group"] for r in csv.DictReader(open(ROOT / "資料/test/SolarDefectDataset_supplement/train_groups.csv", encoding="utf-8"))}
        for fid, gname in sorted(grp.items()):
            im = cv2.imdecode(np.fromfile(str(TR / "image" / f"{fid}.jpg"), np.uint8), 1)
            shapes = json.load(open(TR / "label" / f"{fid}.json", encoding="utf-8"))["shapes"]
            fs = frame_feats(im, [as_poly(s["points"]) for s in shapes])
            for j, (s, f) in enumerate(zip(shapes, fs)):
                if f is None:
                    continue
                f.update(key=fid, group=gname, idx=j, y=int(s["label"] == "hotspot"), reason=s.get("reason"))
                rows.append(f)
    else:
        sub = json.load(open(SUB, encoding="utf-8"))
        for k, objs in sub.items():
            if not k.startswith("test/IR/"):
                continue
            im = cv2.imdecode(np.fromfile(str(TE / k), np.uint8), 1)
            if is_color(im):
                continue
            fs = frame_feats(im, [as_poly(o["points"]) for o in objs])
            for j, (o, f) in enumerate(zip(objs, fs)):
                if f is None:
                    continue
                f.update(key=k, idx=j, v4_label=o["label"], v4_reason=o.get("reason"))
                rows.append(f)
    pickle.dump(rows, open(ART / f"mono_feats_{which}.pkl", "wb"))
    print(which, len(rows))


if __name__ == "__main__":
    main(sys.argv[1])
