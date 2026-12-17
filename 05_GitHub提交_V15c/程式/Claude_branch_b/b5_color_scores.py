"""Branch B v5 step 1: unsupervised per-module hot-cell scoring on the 200 Ironbow (COLOR) test IR frames.

For every module polygon of the V4 submission on a COLOR IR frame:
  - invert the Ironbow palette to a monotonic heat map (0..255)
  - residual = heat - local median background (cell-scale)
  - score = robust z of the peak residual blob inside the eroded module mask
Writes artifacts_b/color_scores.pkl
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TEST_DIR = ROOT / "資料" / "test" / "9_30_test_set"
V4 = ROOT / "產出" / "gemini" / "summit_v4_logo_e88_c48_w68_20261125_095331_v4.json"
ART = ROOT / "程式" / "branch_b" / "artifacts_b"
ART.mkdir(parents=True, exist_ok=True)


def is_color_frame(im):
    fg = im.max(2) > 30
    if int(fg.sum()) < 100:
        return False
    d = im.max(2).astype(np.int16) - im.min(2).astype(np.int16)
    return float(np.quantile(d[fg], 0.90)) > 25.0


def fit_palette(color_images):
    px = np.concatenate([im[im.max(2) > 12][::5] for im in color_images]).astype(np.float32)
    lum = px @ np.array([0.114, 0.587, 0.299], np.float32)
    bins = np.linspace(float(lum.min()), float(lum.max()), 129)
    curve = [np.median(px[(lum >= a) & (lum < b)], 0) for a, b in zip(bins[:-1], bins[1:]) if ((lum >= a) & (lum < b)).sum() >= 20]
    arr = np.array([[0, 0, 0]] + curve + [[255, 255, 255]], np.float32)
    lab = cv2.cvtColor(np.clip(arr, 0, 255).astype(np.uint8)[None], cv2.COLOR_BGR2LAB)[0].astype(np.float32)
    s = np.concatenate([[0.0], np.cumsum(np.maximum(np.linalg.norm(np.diff(lab, axis=0), axis=1), 1e-3))])
    s /= s[-1]
    ds = np.linspace(0, 1, 256)
    return np.stack([np.interp(ds, s, arr[:, c]) for c in range(3)], 1).astype(np.float32)


def build_cube(pal):
    g = np.arange(32, dtype=np.float32) * 8 + 4
    B, G, R = np.meshgrid(g, g, g, indexing="ij")
    cols = np.stack([B, G, R], -1).reshape(-1, 3)
    idx = np.empty(len(cols), np.uint8)
    for s in range(0, len(cols), 4096):
        idx[s:s + 4096] = ((cols[s:s + 4096, None] - pal[None]) ** 2).sum(-1).argmin(1)
    return idx.reshape(32, 32, 32)


def invert(im, cube):
    q = (im >> 3).astype(np.int32)
    return cube[q[..., 0], q[..., 1], q[..., 2]].astype(np.float32)


def module_score(heat, poly):
    h, w = heat.shape
    x0, y0 = np.floor(poly.min(0)).astype(int)
    x1, y1 = np.ceil(poly.max(0)).astype(int)
    pad = 6
    x0, y0, x1, y1 = max(x0 - pad, 0), max(y0 - pad, 0), min(x1 + pad, w), min(y1 + pad, h)
    crop = heat[y0:y1, x0:x1]
    m = np.zeros(crop.shape, np.uint8)
    cv2.fillPoly(m, [np.round(poly - [x0, y0]).astype(np.int32)], 1)
    side = min(poly.max(0) - poly.min(0))
    er = max(1, int(round(side * 0.06)))
    mi = cv2.erode(m, np.ones((2 * er + 1, 2 * er + 1), np.uint8)).astype(bool)
    if mi.sum() < 30:
        return None
    k = int(max(5, round(side * 0.35))) | 1
    fill = crop.copy()
    fill[~m.astype(bool)] = np.median(crop[m.astype(bool)])
    bg = cv2.medianBlur(np.clip(fill, 0, 255).astype(np.uint8), min(k, 31)).astype(np.float32)
    res = (crop - bg)
    r = res[mi]
    med = np.median(r)
    mad = np.median(np.abs(r - med)) * 1.4826 + 1.0
    sm = cv2.GaussianBlur(res, (3, 3), 0)
    sm_in = np.where(mi, sm, -1e9)
    pk = float(sm_in.max())
    yy, xx = np.unravel_index(np.argmax(sm_in), sm_in.shape)
    # blob size above half peak
    blob = (sm_in > max(pk * 0.5, 3)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(blob)
    area = int(st[lab[yy, xx], cv2.CC_STAT_AREA]) if n > 1 and lab[yy, xx] > 0 else 0
    # local contrast: smoothed heat peak vs annulus (r 5..10) median, interior-only peak search
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 3)
    hs = cv2.GaussianBlur(crop, (3, 3), 0)
    inner = dist >= 3
    yy_g, xx_g = np.mgrid[0:crop.shape[0], 0:crop.shape[1]]
    best_c, best_xy = -1e9, (0, 0)
    cand = np.where(inner, sm, -1e9)
    for _ in range(3):  # top-3 local residual peaks
        py_, px_ = np.unravel_index(np.argmax(cand), cand.shape)
        if cand[py_, px_] < -1e8:
            break
        rr = (yy_g - py_) ** 2 + (xx_g - px_) ** 2
        ann = (rr >= 25) & (rr <= 100) & m.astype(bool)
        if ann.sum() >= 10:
            c = float(hs[py_, px_] - np.median(crop[ann]))
            if c > best_c:
                best_c, best_xy = c, (px_, py_)
        cand[rr <= 49] = -1e9
    return dict(peak=pk, z=(pk - med) / mad, mad=mad, area=area, area_frac=area / mi.sum(),
                contrast=best_c, cx=best_xy[0] + x0, cy=best_xy[1] + y0, edge_peak=bool(dist[yy, xx] < 3),
                level=float(np.median(crop[mi])), peak_abs=float(crop[yy, xx]), px=xx + x0, py=yy + y0)


def main():
    sub = json.load(open(V4, encoding="utf-8"))
    keys = [k for k in sub if k.startswith("test/IR/")]
    ims = {k: cv2.imdecode(np.fromfile(str(TEST_DIR / k), np.uint8), 1) for k in keys}
    color = [k for k in keys if is_color_frame(ims[k])]
    print("color frames", len(color))
    cube = build_cube(fit_palette([ims[k] for k in color]))
    rows = []
    for k in color:
        heat = invert(ims[k], cube)
        for j, o in enumerate(sub[k]):
            poly = np.array(o["points"], np.float32)
            if len(poly) == 2:
                (a, b), (c, d) = poly
                poly = np.array([[a, b], [c, b], [c, d], [a, d]], np.float32)
            s = module_score(heat, poly)
            if s is None:
                continue
            s.update(key=k, idx=j, v4_label=o["label"], area_poly=float(cv2.contourArea(poly)))
            rows.append(s)
    pickle.dump(dict(rows=rows, color=color, cube=cube), open(ART / "color_scores.pkl", "wb"))
    z = np.array([r["contrast"] for r in rows])
    v4 = np.array([r["v4_label"] == "hotspot" for r in rows])
    print("modules", len(rows), "v4 hotspots", v4.sum())
    for t in [6, 8, 10, 12, 15, 20, 25, 30, 40]:
        print(f"z>{t}: {int((z > t).sum())}  (v4 hs covered {int((z[v4] > t).sum())})")


if __name__ == "__main__":
    main()
