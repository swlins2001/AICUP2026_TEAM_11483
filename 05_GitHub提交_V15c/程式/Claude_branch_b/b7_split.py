"""Branch B v6: split merged multi-module polygons.

Dataset fact: everything outside annotated module boxes is painted black, so neighbouring modules are
separated by thin black gaps.  A predicted polygon that merged several modules therefore contains black
gap lines.  Split = connected components of non-black pixels inside the polygon (after a small erosion
to cut 1-px bridges); each large component becomes its own 4-point polygon (min-area rectangle of the
component, grown back by the erosion).

split_polygon(img, pts, ref_area) -> list of point lists, or None when no confident split.
"""
from __future__ import annotations

import cv2
import numpy as np

BLACK = 18


def as_poly(pts):
    p = np.array(pts, np.float32)
    if len(p) == 2:
        (a, b), (c, d) = p
        p = np.array([[a, b], [c, b], [c, d], [a, d]], np.float32)
    return p


def split_polygon(img, pts, ref_area, min_frac=0.3):
    p = as_poly(pts)
    h, w = img.shape[:2]
    x0, y0 = np.maximum(np.floor(p.min(0)).astype(int) - 2, 0)
    x1, y1 = np.minimum(np.ceil(p.max(0)).astype(int) + 3, [w, h])
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    crop = img[y0:y1, x0:x1]
    gray = crop.max(2) if crop.ndim == 3 else crop
    m = np.zeros(gray.shape, np.uint8)
    cv2.fillPoly(m, [np.round(p - [x0, y0]).astype(np.int32)], 1)
    inside = gray[m > 0]
    if inside.size < 10:
        return None
    best = None
    med = float(np.median(inside))
    for thr in (BLACK, max(BLACK, 0.55 * med)):
        fg = ((gray > thr) & (m > 0)).astype(np.uint8)
        for er in (1, 2):
            fe = cv2.erode(fg, np.ones((2 * er + 1, 2 * er + 1), np.uint8))
            n, lab, st, _ = cv2.connectedComponentsWithStats(fe, connectivity=4)
            comps = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= min_frac * ref_area]
            if len(comps) >= 2:
                best = (er, lab, comps)
                break
        if best is not None:
            break
    if best is None:
        return grid_split(gray, m, p, ref_area, x0, y0, w, h)
    er, lab, comps = best
    out = []
    covered = 0
    for i in comps:
        cm = (lab == i).astype(np.uint8)
        cm = cv2.dilate(cm, np.ones((2 * er + 1, 2 * er + 1), np.uint8)) & m
        covered += int(cm.sum())
        cnts, _ = cv2.findContours(cm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=cv2.contourArea)
        rect = cv2.minAreaRect(c)
        # use rectangle only if it fits the component well, else a simplified contour
        box = cv2.boxPoints(rect)
        if cv2.contourArea(c) >= 0.85 * rect[1][0] * rect[1][1]:
            q = box
        else:
            q = cv2.approxPolyDP(c, 1.5, True).reshape(-1, 2).astype(np.float32)
            if len(q) < 3:
                q = box
        q = q + [x0, y0]
        q[:, 0] = np.clip(q[:, 0], 0, w)
        q[:, 1] = np.clip(q[:, 1], 0, h)
        out.append(q)
    if covered < 0.6 * m.sum():
        return None
    return [q.tolist() for q in out]


def grid_split(gray, m, p, ref_area, x0, y0, w, h):
    """Fallback: cut the polygon's min-area rectangle into n=round(area/ref) strips along its long axis,
    each cut snapped to the darkest line within +-20% of a strip width of the nominal position."""
    area = float(cv2.contourArea(p))
    n = int(round(area / max(ref_area, 1.0)))
    if n < 2 or n > 6:
        return None
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(p.astype(np.float32))
    box = cv2.boxPoints(((cx, cy), (rw, rh), ang)).astype(np.float32)  # 4 corners in order
    # long axis between box[0]->box[1] or box[1]->box[2]
    e1, e2 = box[1] - box[0], box[2] - box[1]
    if np.linalg.norm(e1) >= np.linalg.norm(e2):
        a0, along, across = box[0], e1, box[3] - box[0]
    else:
        a0, along, across = box[1], e2, box[0] - box[1]
    L = int(max(np.linalg.norm(along), 2))
    Wd = int(max(np.linalg.norm(across), 2))
    # sample intensity profile along the long axis (mean across width, inside mask only)
    ts = np.linspace(0, 1, L)
    ss = np.linspace(0.15, 0.85, max(Wd // 2, 3))
    pts = a0[None, None] + ts[:, None, None] * along[None, None] + ss[None, :, None] * across[None, None]
    xs = np.clip(np.round(pts[..., 0] - x0).astype(int), 0, gray.shape[1] - 1)
    ys = np.clip(np.round(pts[..., 1] - y0).astype(int), 0, gray.shape[0] - 1)
    prof = gray[ys, xs].astype(np.float32).mean(1)
    prof = cv2.GaussianBlur(prof.reshape(-1, 1), (1, 3), 0).ravel()
    cuts = [0.0]
    for i in range(1, n):
        nom = i * L / n
        lo, hi = int(max(nom - 0.2 * L / n, 1)), int(min(nom + 0.2 * L / n, L - 2))
        j = lo + int(np.argmin(prof[lo:hi + 1])) if hi > lo else int(nom)
        cuts.append(j / (L - 1))
    cuts.append(1.0)
    out = []
    for t0, t1 in zip(cuts[:-1], cuts[1:]):
        q = np.array([a0 + t0 * along, a0 + t1 * along, a0 + t1 * along + across, a0 + t0 * along + across], np.float32)
        q[:, 0] = np.clip(q[:, 0], 0, w)
        q[:, 1] = np.clip(q[:, 1], 0, h)
        out.append(q.tolist())
    return out
