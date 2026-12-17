"""Refine coarse polygons against the native-resolution foreground rim."""
from __future__ import annotations

import cv2
import numpy as np


def refine(image, polygons, factor):
    if not factor or not polygons:
        return polygons
    fg = (image.max(2) > 8).astype(np.uint8)
    occupied = np.zeros(fg.shape, np.uint16)
    for p in polygons:
        cv2.fillPoly(occupied, [np.round(p).astype(np.int32)], 1)
    result = []
    for p in polygons:
        q = np.asarray(p, np.float32)
        original_area = cv2.contourArea(q)
        if original_area < 32:
            result.append(p)
            continue
        radius = int(np.clip(round(original_area**.5 * factor), 1, 12))
        x, y, w, h = cv2.boundingRect(q)
        x0, y0 = max(0, x-radius-1), max(0, y-radius-1)
        x1, y1 = min(fg.shape[1], x+w+radius+1), min(fg.shape[0], y+h+radius+1)
        offset = np.array([x0, y0], np.float32)
        seed = np.zeros((y1-y0, x1-x0), np.uint8)
        cv2.fillPoly(seed, [np.round(q-offset).astype(np.int32)], 1)
        rim = cv2.dilate(seed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1)))
        foreground = fg[y0:y1, x0:x1]
        occupied_other = occupied[y0:y1, x0:x1] & (1-seed)
        mask = foreground & rim & (1-occupied_other.astype(np.uint8))
        # Keep the connected foreground with the most support from the original polygon.
        _, labels = cv2.connectedComponents(mask, connectivity=8)
        counts = np.bincount(labels[seed.astype(bool)], minlength=int(labels.max())+1)
        counts[0] = 0
        k = counts.argmax()
        if counts[k] < .72 * seed.sum():
            result.append(p)
            continue
        contours, _ = cv2.findContours((labels == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = cv2.convexHull(max(contours, key=cv2.contourArea))
        area = cv2.contourArea(hull)
        if not .85 * original_area < area < 1.28 * original_area:
            result.append(p)
            continue
        poly = cv2.approxPolyDP(hull, max(.75, .004 * cv2.arcLength(hull, True)), True).reshape(-1, 2)
        if 3 <= len(poly) <= 100 and cv2.contourArea(poly) > 16:
            result.append((poly + offset).tolist())
        else:
            result.append(p)
    return result
