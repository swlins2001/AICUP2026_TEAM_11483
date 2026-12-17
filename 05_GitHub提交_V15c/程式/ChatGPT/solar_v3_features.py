"""Per-module contrast, spatial morphology and in-frame reference features."""
from __future__ import annotations

import cv2
import numpy as np

from solar_v2_data import polygon_quad


QUANTILES = [.05, .2, .5, .8, .9, .95, .98, .995]


def warp_modules(image, polygons):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    targets = np.array([[0, 0], [39, 0], [39, 63], [0, 63]], np.float32)
    crops, quads = [], []
    for points in polygons:
        quad = polygon_quad(points)
        transform = cv2.getPerspectiveTransform(quad, targets)
        patch = cv2.warpPerspective(gray, transform, (40, 64))
        crops.append(patch[4:-4, 3:-3])
        quads.append(quad)
    return np.asarray(crops, np.float32), np.asarray(quads, np.float32)


def quantiles(x):
    return np.quantile(x, QUANTILES, axis=(1, 2)).T.astype(np.float32)


def spatial_features(x, scale):
    """Contrast at hot cells, stripes and module scales, with spatial support."""
    b = np.stack([cv2.blur(m, (5, 7)) for m in x])
    broad = np.stack([cv2.blur(m, (11, 15)) for m in x])
    f = []
    for m in (x, b, broad):
        q = quantiles(m)
        f.extend([q / scale, (q[:, 3:] - q[:, 2:3]) / scale])
    f.extend([np.stack([(b > t * scale[:, :, None]).mean((1, 2))
                        for t in (.4, 1., 2., 4.)], axis=1)])
    row, col = broad.mean(2), broad.mean(1)
    for profile in (row, col):
        f.append(np.stack([profile.max(1), profile.min(1), profile.std(1)], 1) / scale)
    idx = broad.reshape(len(x), -1).argmax(1)
    row, col = np.unravel_index(idx, broad.shape[1:])
    f.append(np.stack([np.minimum(row, broad.shape[1]-1-row) / broad.shape[1],
                       np.minimum(col, broad.shape[2]-1-col) / broad.shape[2]], 1))
    return np.concatenate(f, 1)


def describe(image, polygons, mod):
    if not len(polygons):
        return np.empty((0, 0), np.float32)
    x, quads = warp_modules(image, polygons)
    n = len(x)
    q = quantiles(x)
    centers = quads.mean(1)
    area = np.array([cv2.contourArea(p) for p in quads], dtype=np.float32)
    d = np.linalg.norm(centers[:, None] - centers[None, :], axis=2)
    d *= 1 + np.abs(np.log(np.maximum(area[:, None], 1) / np.maximum(area[None, :], 1)))
    np.fill_diagonal(d, np.inf)
    nearest = np.argsort(d, axis=1)[:, :min(7, n-1)]
    if nearest.shape[1]:
        local_median = np.median(q[nearest], axis=1)
        local_scale = np.median(q[nearest, 3] - q[nearest, 1], axis=1)
        local_reference = np.median(x[nearest], axis=1)
        common_texture = np.median((x-q[:, 2, None, None])[nearest], axis=1)
    else:
        local_median = q.copy()
        local_scale = q[:, 3] - q[:, 1]
        local_reference = np.broadcast_to(q[:, 2, None, None], x.shape)
        common_texture = np.zeros_like(x)
    scale = np.maximum(local_scale, 3)[:, None]
    frame_median = np.median(q, axis=0, keepdims=True)
    shifted = x-q[:, 2, None, None]
    high = x - np.stack([cv2.GaussianBlur(m, (0, 0), 4) for m in x])
    f = [q / 255, (q-local_median) / scale, (q-frame_median) / scale,
         (q[:, 3:]-q[:, 2:3]) / scale, scale / 255,
         spatial_features(x-local_reference, scale),
         spatial_features(shifted-common_texture, scale),
         spatial_features(high, scale)]
    # Scale-free peaks preserve small hot cells lost to frame-level clipping.
    cell = np.stack([cv2.resize(m, (6, 10), interpolation=cv2.INTER_AREA) for m in x])
    cell = np.sort(cell.reshape(n, -1), axis=1)
    f.append((cell[:, [-1, -2, -3, -5, -9, -17]]-q[:, 2:3]) / scale)
    f.append((cell[:, [-1, -2, -3, -5, -9, -17]]-local_median[:, 2:3]) / scale)
    f.append(np.stack([np.log1p(area), (x < 8).mean((1, 2)), (x > 249).mean((1, 2))], 1))
    if mod == 'EO':
        dx = np.stack([cv2.Sobel(m, cv2.CV_32F, 1, 0, ksize=3) for m in x])
        dy = np.stack([cv2.Sobel(m, cv2.CV_32F, 0, 1, ksize=3) for m in x])
        for t in (np.minimum(np.abs(dx), np.abs(dy)), np.abs(high), -high):
            f.append(spatial_features(t, scale))
        # Chromatic deviations help distinguish glass damage from dark grid lines.
        rgb = cv2.resize(image, (image.shape[1]//2, image.shape[0]//2), interpolation=cv2.INTER_AREA)
        targets = np.array([[0, 0], [19, 0], [19, 31], [0, 31]], np.float32)
        color = np.stack([cv2.warpPerspective(rgb, cv2.getPerspectiveTransform(p/2, targets), (20, 32))[2:-2, 2:-2]
                          for p in quads]).astype(np.float32)
        for delta in (color[..., 2]-color[..., 0], color[..., 1]-color[..., 0]):
            cq = quantiles(delta)
            f.extend([cq / 255, (cq-np.median(cq, axis=0)) / scale])
    return np.asarray(np.concatenate(f, axis=1), np.float32)
