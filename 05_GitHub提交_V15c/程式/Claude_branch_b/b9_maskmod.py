"""Module polygons straight from the 'outside-annotation-is-black' mask.

1. fg = max channel > THR
2. seeds = connected components of fg eroded by E (breaks thin gaps / bridges)
3. labels grown back inside fg (geodesic dilation) -> one region per module
4. regions much larger than the typical module are split with b7_split.grid_split
5. polygon = min-area rectangle if region fills it well, else simplified contour; grown by OFF px
"""
import cv2
import numpy as np

from b7_split import grid_split

THR = 18


def regions(img, erode=1, min_area=12):
    g = img.max(2) if img.ndim == 3 else img
    fg = (g > THR).astype(np.uint8)
    fe = cv2.erode(fg, np.ones((2 * erode + 1, 2 * erode + 1), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(fe, connectivity=4)
    lab = lab.astype(np.int32)
    k = np.ones((3, 3), np.uint8)
    for _ in range(erode + 2):
        grown = cv2.dilate(lab.astype(np.float32), k).astype(np.int32)
        fill = (lab == 0) & (fg > 0) & (grown > 0)
        lab[fill] = grown[fill]
    out = []
    for i in range(1, n):
        m = (lab == i).astype(np.uint8)
        a = int(m.sum())
        if a >= min_area:
            out.append(m)
    return out, g


def region_poly(m, off):
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)
    rect = cv2.minAreaRect(c)
    (cx, cy), (w, h), ang = rect
    if m.sum() >= 0.88 * (w + 1) * (h + 1):
        box = cv2.boxPoints(((cx, cy), (w + 1 + 2 * off, h + 1 + 2 * off), ang))
        return box
    q = cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2).astype(np.float32)
    if len(q) < 3:
        return cv2.boxPoints(rect)
    if len(q) > 90:
        q = cv2.approxPolyDP(c, 2.0, True).reshape(-1, 2).astype(np.float32)
    # grow outward from centroid by ~0.5px + off
    ctr = q.mean(0)
    d = q - ctr
    nrm = np.linalg.norm(d, axis=1, keepdims=True) + 1e-6
    return q + d / nrm * (0.5 + off)


def module_polys(img, off=0.0, erode=1, split_ratio=1.7):
    regs, g = regions(img, erode)
    if not regs:
        return []
    areas = np.array([r.sum() for r in regs], float)
    ref = float(np.percentile(areas, 75))
    polys = []
    h, w = g.shape
    for m, a in zip(regs, areas):
        if a > split_ratio * ref and len(regs) >= 3:
            ys, xs = np.where(m)
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            c = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
            x0, y0 = xs.min(), ys.min()
            crop = g[y0:ys.max() + 1, x0:xs.max() + 1]
            mm = m[y0:ys.max() + 1, x0:xs.max() + 1]
            hull = cv2.convexHull(c).reshape(-1, 2)
            pieces = grid_split(crop, mm, hull, ref, x0, y0, w, h)
            if pieces:
                polys.extend(np.array(p, np.float32) for p in pieces)
                continue
        polys.append(region_poly(m, off))
    out = []
    for p in polys:
        p = np.array(p, np.float32)
        p[:, 0] = np.clip(p[:, 0], 0, w)
        p[:, 1] = np.clip(p[:, 1], 0, h)
        if cv2.contourArea(p) > 1:
            out.append(p.tolist())
    return out
