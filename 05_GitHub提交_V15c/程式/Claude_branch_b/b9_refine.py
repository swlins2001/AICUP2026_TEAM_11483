"""Refine predicted module polygons with the black-background mask.
refine(img, polys, grow=3, off=0.0) -> new polys (same order/length; a polygon is returned unchanged when its
refined region is degenerate).
  - rasterise polygons into a label map (smaller polygons drawn last so they win overlaps)
  - drop black (non-annotated) pixels
  - geodesically grow labels up to `grow` px into uncovered foreground
  - refit each region: min-area rectangle when the region fills it, else simplified contour
"""
import cv2
import numpy as np

THR = 18


def _as(p):
    p = np.array(p, np.float32)
    if len(p) == 2:
        (a, b), (c, d) = p
        p = np.array([[a, b], [c, b], [c, d], [a, d]], np.float32)
    return p


def _fit(m, off, fill_thr):
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 2:
        return None
    (cx, cy), (w, h), ang = cv2.minAreaRect(c)
    if m.sum() >= fill_thr * (w + 1) * (h + 1):
        return cv2.boxPoints(((cx, cy), (w + 1 + 2 * off, h + 1 + 2 * off), ang))
    q = cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2).astype(np.float32)
    if len(q) > 90:
        q = cv2.approxPolyDP(c, 2.5, True).reshape(-1, 2).astype(np.float32)
    if len(q) < 3:
        return None
    ctr = q.mean(0)
    d = q - ctr
    return q + d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-6) * (0.5 + off)


def refine(img, polys, grow=3, off=0.0, fill_thr=0.85, max_change=0.5):
    if not polys:
        return polys
    g = img.max(2) if img.ndim == 3 else img
    h, w = g.shape
    fg = g > THR
    P = [_as(p) for p in polys]
    areas = np.array([abs(cv2.contourArea(p)) for p in P])
    lab = np.zeros((h, w), np.int32)
    for i in np.argsort(-areas):
        cv2.fillPoly(lab, [np.round(P[i]).astype(np.int32)], int(i + 1))
    lab[~fg] = 0
    k = np.ones((3, 3), np.uint8)
    for _ in range(grow):
        grown = cv2.dilate(lab.astype(np.float32), k).astype(np.int32)
        fill = (lab == 0) & fg & (grown > 0)
        lab[fill] = grown[fill]
    out = []
    for i, p in enumerate(P):
        m = (lab == i + 1).astype(np.uint8)
        q = _fit(m, off, fill_thr) if m.sum() >= 4 else None
        if q is None:
            out.append(polys[i])
            continue
        a_new = abs(cv2.contourArea(q))
        if areas[i] > 0 and abs(a_new - areas[i]) / areas[i] > max_change:
            out.append(polys[i])  # too different: keep original (likely a merge / mask artefact)
            continue
        q[:, 0] = np.clip(q[:, 0], 0, w)
        q[:, 1] = np.clip(q[:, 1], 0, h)
        out.append(q.tolist())
    return out
