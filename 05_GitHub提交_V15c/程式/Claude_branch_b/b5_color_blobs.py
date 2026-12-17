"""Branch B v5 step 1b: frame-level hot-dot detection on COLOR IR frames (multi-scale Hessian blob detector).

heat = Ironbow-inverted heat map; thin dark inter-module gaps removed by a 5x5 grey closing.
Blob response = scale-normalised  -lambda_max(Hessian) * sigma^2  (both curvatures negative -> compact
bright dot; lines/stripes have lambda_max ~ 0 and are suppressed).  Each local maximum is assigned to the
ONE module polygon it lies deepest inside, so a hot dot cannot flag two neighbouring modules.
Also stores annulus contrast (peak - median of ring r=5..10 within same module).
Output: artifacts_b/color_blobs.pkl (best dot per module).
"""
import json
import pickle

import cv2
import numpy as np

import b5_color_scores as cs

ART = cs.ART
SIGMAS = (1.5, 2.5, 3.5)


def hessian_blob(img):
    best = np.zeros_like(img)
    for s in SIGMAS:
        g = cv2.GaussianBlur(img, (0, 0), s)
        dxx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3)
        dyy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3)
        dxy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3)
        tr = dxx + dyy
        disc = np.sqrt(np.maximum((dxx - dyy) ** 2 + 4 * dxy ** 2, 0))
        lmax = 0.5 * (tr + disc)  # larger eigenvalue
        r = np.maximum(-lmax, 0) * s * s
        best = np.maximum(best, r)
    return best


def module_maps(sub_k, h, w):
    lab = np.full((h, w), -1, np.int32)
    dbest = np.zeros((h, w), np.float32)
    for j, o in enumerate(sub_k):
        p = np.array(o["points"], np.float32)
        if len(p) == 2:
            (a, b), (c, e) = p
            p = np.array([[a, b], [c, b], [c, e], [a, e]], np.float32)
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1)
        dt = cv2.distanceTransform(m, cv2.DIST_L2, 3)
        upd = dt > dbest
        lab[upd] = j
        dbest[upd] = dt[upd]
    return lab, dbest


def frame_dots(im, heat, lab, dbest):
    fg = im.max(2) > 15
    hf = heat.copy()
    hf[~fg] = np.median(heat[fg])
    hc = cv2.morphologyEx(hf, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    resp = hessian_blob(hc)
    resp[~fg] = 0
    nms = (resp == cv2.dilate(resp, np.ones((7, 7), np.uint8))) & (resp > 2.0)
    ys, xs = np.where(nms)
    h, w = heat.shape
    yy, xx = np.mgrid[-10:11, -10:11]
    ring = ((yy ** 2 + xx ** 2) >= 25) & ((yy ** 2 + xx ** 2) <= 100)
    out = {}
    for y, x in zip(ys, xs):
        j = lab[y, x]
        if j < 0 or dbest[y, x] < 2.0:
            continue
        y0, y1, x0, x1 = max(y - 10, 0), min(y + 11, h), max(x - 10, 0), min(x + 11, w)
        rg = ring[(y0 - y + 10):(y1 - y + 10), (x0 - x + 10):(x1 - x + 10)] & (lab[y0:y1, x0:x1] == j)
        if rg.sum() < 8:
            continue
        con = float(hc[y, x] - np.median(hc[y0:y1, x0:x1][rg]))
        r = float(resp[y, x])
        if r > out.get(j, {}).get("resp", -1):
            out[j] = dict(resp=r, contrast=con, cx=int(x), cy=int(y), dedge=float(dbest[y, x]))
    return out


def main():
    sub = json.load(open(cs.V4, encoding="utf-8"))
    d = pickle.load(open(ART / "color_scores.pkl", "rb"))
    cube = d["cube"]
    rows = []
    for k in d["color"]:
        im = cv2.imdecode(np.fromfile(str(cs.TEST_DIR / k), np.uint8), 1)
        heat = cs.invert(im, cube)
        lab, dbest = module_maps(sub[k], *heat.shape)
        for j, v in frame_dots(im, heat, lab, dbest).items():
            v.update(key=k, idx=j, v4_label=sub[k][j]["label"])
            rows.append(v)
    pickle.dump(rows, open(ART / "color_blobs.pkl", "wb"))
    s = np.array([r["resp"] for r in rows])
    v4 = np.array([r["v4_label"] == "hotspot" for r in rows])
    print("modules with dots", len(rows), "v4 hs among them", v4.sum())
    for t in [3, 4, 5, 6, 8, 10, 12, 15, 20]:
        print(t, int((s > t).sum()), int((s[v4] > t).sum()))


if __name__ == "__main__":
    main()
