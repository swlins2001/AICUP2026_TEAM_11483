"""Step 2: Fast Hybrid + Cross-Modal Scale-Guarded Module Localization."""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from shapely.geometry import Polygon

import gemini_common as gc

CHATGPT_DIR = gc.ROOT_DIR / "程式" / "ChatGPT"
if str(CHATGPT_DIR) not in sys.path:
    sys.path.insert(0, str(CHATGPT_DIR))

import solar_v2 as v2
import solar_v2_seg as v2s
import solar_v3_geometry as v3g

V2_ART = CHATGPT_DIR / "artifacts_v2.0.0"
FH, FW = v2s.FH, v2s.FW


@torch.inference_mode()
def compute_test_seg_probabilities(test_frames: list[dict[str, Any]]) -> np.ndarray:
    """Compute 3-fold ensemble ModuleNet probability maps for all test images (~15s on GPU)."""
    cache_path = gc.ART_DIR / "test_seg_probability_v1.npy"
    if cache_path.exists():
        arr = np.load(cache_path, mmap_mode="r")
        if len(arr) == len(test_frames):
            gc.log(f"Reusing cached test_seg_probability_v1.npy: {arr.shape}")
            return arr

    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = [v2s.load_segmenter(V2_ART / "models" / f"seg_fold{f}.pt", device) for f in range(3)]
    out = np.empty((len(test_frames), FH, FW), dtype=np.uint8)

    batch_imgs = []
    batch_idxs = []

    def flush():
        if not batch_imgs:
            return
        x = torch.from_numpy(np.stack(batch_imgs)).to(device)
        x_flip = torch.flip(x, dims=[-1])
        ps = []
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            for m in models:
                p0 = m(x).float().sigmoid()
                p1 = torch.flip(m(x_flip).float().sigmoid(), dims=[-1])
                ps.append(0.5 * (p0 + p1))
        prob = torch.stack(ps).mean(0)[:, 0].cpu().numpy()
        out[batch_idxs] = np.round(np.clip(prob, 0.0, 1.0) * 255.0).astype(np.uint8)
        batch_imgs.clear()
        batch_idxs.clear()

    for idx_i, m in enumerate(test_frames):
        im = gc.read_im(m["image"])
        padded, _, _ = v2s.resize_frame(im, m["mod"])
        rgb = padded[:, :, ::-1].astype(np.float32) / 127.5 - 1.0
        flag = np.full((FH, FW, 1), float(m["mod"] == "IR"), dtype=np.float32)
        inp = np.concatenate([rgb, flag], axis=2).transpose(2, 0, 1).copy()
        batch_imgs.append(inp)
        batch_idxs.append(idx_i)
        if len(batch_imgs) >= 16:
            flush()
        if (idx_i + 1) % 350 == 0:
            gc.log(f"Test seg inference {idx_i + 1}/{len(test_frames)}")
    flush()

    tmp = cache_path.with_suffix(".tmp.npy")
    np.save(tmp, out)
    os.replace(tmp, cache_path)
    for mdl in models:
        del mdl
    torch.cuda.empty_cache()
    gc.log(f"Saved test_seg_probability_v1.npy: {out.shape}")
    return out


def _estimate_ref_area(areas: list[float]) -> float:
    if not areas:
        return 0.0
    arr = np.sort(np.asarray(areas, dtype=np.float64))
    if len(arr) <= 3:
        return float(np.median(arr))
    q50 = float(np.median(arr))
    sub = arr[(arr >= 0.35 * q50) & (arr <= 1.55 * q50)]
    return float(np.median(sub)) if len(sub) else q50


def _find_axis_cuts(
    wp: np.ndarray,
    wg: np.ndarray,
    length: int,
    axis: int,
    n_parts: int,
) -> tuple[list[int], list[float]]:
    if n_parts <= 1:
        return [0, length], []
    prof_p = wp.mean(axis=1 - axis)
    prof_g = wg.mean(axis=1 - axis)
    p_inv = 1.0 - prof_p
    g_med = max(float(np.median(prof_g)), 10.0)
    g_trough = np.clip((g_med - prof_g) / (0.35 * g_med), 0.0, 1.0)
    seam_score = 0.75 * p_inv + 0.25 * g_trough

    cuts = [0]
    cut_strengths = []
    for j in range(1, n_parts):
        nom = int(round(j * length / float(n_parts)))
        win = max(2, int(round(0.18 * length / float(n_parts))))
        lo, hi = max(2, nom - win), min(length - 2, nom + win + 1)
        if hi <= lo:
            cuts.append(nom)
            cut_strengths.append(0.0)
        else:
            idx = lo + int(np.argmax(seam_score[lo:hi]))
            cuts.append(idx)
            cut_strengths.append(float(p_inv[idx]))
    cuts.append(length)
    return cuts, cut_strengths


def _split_rect_mask(
    region_u8: np.ndarray,
    prob_f: np.ndarray,
    gray_f: np.ndarray,
    k: int,
    ref_area: float,
    require_valley: bool = True,
) -> list[np.ndarray]:
    """Split a merged rectangular k-module mask along 1D or 2D oriented valleys."""
    pts = np.column_stack(np.where(region_u8 > 0))[:, ::-1].astype(np.float32)
    if len(pts) < 12 or k < 2:
        return [region_u8]
    rect = cv2.minAreaRect(pts)
    box_pts = cv2.boxPoints(rect).astype(np.float32)
    e01 = float(np.linalg.norm(box_pts[1] - box_pts[0]))
    e12 = float(np.linalg.norm(box_pts[2] - box_pts[1]))
    if min(e01, e12) < 6.0:
        return [region_u8]

    bw, bh = max(6, int(round(e12))), max(6, int(round(e01)))
    dst = np.array([[0, bh - 1], [0, 0], [bw - 1, 0], [bw - 1, bh - 1]], np.float32)
    M = cv2.getPerspectiveTransform(box_pts, dst)
    Minv = cv2.getPerspectiveTransform(dst, box_pts)

    wm = cv2.warpPerspective(region_u8, M, (bw, bh), flags=cv2.INTER_NEAREST)
    wp = cv2.warpPerspective(prob_f, M, (bw, bh), flags=cv2.INTER_LINEAR)
    wg = cv2.warpPerspective(gray_f, M, (bw, bh), flags=cv2.INTER_LINEAR)

    reg_area = float(region_u8.sum())
    tol = 0 if k <= 3 else max(1, int(round(0.25 * k)))
    best_grid = None
    best_score = 1e9
    for r in range(1, 7):
        for c in range(1, 7):
            n_cells = r * c
            if n_cells < 2 or n_cells > 12:
                continue
            if abs(n_cells - k) > tol:
                continue
            sub_h = bh / float(r)
            sub_w = bw / float(c)
            if min(sub_h, sub_w) < 4.5:
                continue
            asp = max(sub_h, sub_w) / max(min(sub_h, sub_w), 1.0)
            if not (1.10 <= asp <= 2.50):
                continue
            sub_area = reg_area / float(n_cells)
            area_pen = 0.60 * abs(math.log(max(sub_area, 1.0) / max(ref_area, 1.0))) if ref_area > 0 else 0.0
            score = abs(asp - 1.63) + area_pen
            if score < best_score:
                best_score = score
                best_grid = (r, c)
    if best_grid is None:
        return [region_u8]

    n_rows, n_cols = best_grid
    row_cuts, r_str = _find_axis_cuts(wp, wg, bh, 0, n_rows)
    col_cuts, c_str = _find_axis_cuts(wp, wg, bw, 1, n_cols)
    all_str = r_str + c_str

    if require_valley and all_str and float(np.mean(all_str)) < 0.08:
        n_target = n_rows * n_cols
        if reg_area < (n_target - 0.15) * ref_area:
            return [region_u8]

    out = []
    for y0, y1 in zip(row_cuts[:-1], row_cuts[1:]):
        if y1 - y0 < 3:
            continue
        for x0, x1 in zip(col_cuts[:-1], col_cuts[1:]):
            if x1 - x0 < 3:
                continue
            sub = np.zeros_like(wm)
            sub[y0:y1, x0:x1] = wm[y0:y1, x0:x1]
            back = cv2.warpPerspective(sub, Minv, (region_u8.shape[1], region_u8.shape[0]), flags=cv2.INTER_NEAREST)
            back = ((back > 0) & (region_u8 > 0)).astype(np.uint8)
            if int(back.sum()) >= 12:
                out.append(back)
    return out if len(out) >= 2 else [region_u8]


def _poly_from_mask(
    mask_u8: np.ndarray,
    scale: float,
    w0: int,
    h0: int,
    ox: float = 0.0,
    oy: float = 0.0,
) -> list[list[float]] | None:
    cs, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    ca = float(cv2.contourArea(c))
    if ca < 12.0:
        return None
    hull = cv2.convexHull(c)
    sol = ca / max(float(cv2.contourArea(hull)), 1.0)
    use_c = hull if sol >= 0.87 else c
    pts = cv2.approxPolyDP(use_c, max(0.60, 0.003 * cv2.arcLength(use_c, True)), True).reshape(-1, 2)
    if len(pts) < 3:
        return None
    p_orig = (pts.astype(np.float64) + np.array([[ox, oy]], np.float64)) / scale
    p_orig[:, 0] = np.clip(p_orig[:, 0], 0.0, float(w0 - 1))
    p_orig[:, 1] = np.clip(p_orig[:, 1], 0.0, float(h0 - 1))
    poly = gc.as_polygon(p_orig)
    if poly.is_empty or poly.geom_type != "Polygon" or poly.area < 16.0:
        return None
    return np.round(p_orig, 3).tolist()


def _split_oversized_and_recover(
    im: np.ndarray,
    mod: str,
    prob_map: np.ndarray,
    init_polys: list[list[list[float]]],
    do_split: bool = True,
    do_recover: bool = True,
) -> list[list[list[float]]]:
    """Sub-split merged 2x/3x/2D polygons and recover completely unpredicted non-black fg blobs."""
    if not init_polys:
        return init_polys

    h0, w0 = im.shape[:2]
    padded, scale, _ = v2s.resize_frame(im, mod)
    gray_f = cv2.cvtColor(padded, cv2.COLOR_BGR2GRAY).astype(np.float32)
    prob_f = prob_map.astype(np.float32) / (255.0 if np.issubdtype(prob_map.dtype, np.integer) else 1.0)
    fg_pad = (padded.max(2) > 7).astype(np.uint8)

    # Convert init_polys to resized coords
    areas_orig = [gc.as_polygon(p).area for p in init_polys]
    ref_area_orig = _estimate_ref_area(areas_orig)
    if ref_area_orig < 30.0:
        return init_polys
    ref_area_pad = ref_area_orig * (scale * scale)

    out_polys: list[list[list[float]]] = []
    min_piece_pad = max(12.0, 0.35 * ref_area_pad)

    # Step 1: Sub-split clearly oversized blobs (e.g. 2x1, 3x1, or 2x2 touching modules)
    for p, area_orig in zip(init_polys, areas_orig):
        if not do_split or len(init_polys) < 10 or area_orig < 1.72 * ref_area_orig:
            out_polys.append(p)
            continue

        pts_pad = np.round(np.asarray(p, np.float32) * scale).astype(np.int32)
        x, y, bw, bh = cv2.boundingRect(pts_pad)
        rx0, ry0 = max(0, x - 2), max(0, y - 2)
        rx1, ry1 = min(FW, x + bw + 2), min(FH, y + bh + 2)
        if rx1 - rx0 < 6 or ry1 - ry0 < 6:
            out_polys.append(p)
            continue

        loc_mask = np.zeros((ry1 - ry0, rx1 - rx0), np.uint8)
        cv2.fillPoly(loc_mask, [pts_pad - np.array([rx0, ry0], np.int32)], 1)
        loc_mask &= fg_pad[ry0:ry1, rx0:rx1]
        loc_prob = prob_f[ry0:ry1, rx0:rx1]
        loc_gray = gray_f[ry0:ry1, rx0:rx1]

        split_done = False
        # First try higher prob thresholds inside the polygon
        for thr_hi in (0.68, 0.78, 0.85):
            seeds = ((loc_prob >= thr_hi) & (loc_mask > 0)).astype(np.uint8)
            n_s, lbl_s, st_s, _ = cv2.connectedComponentsWithStats(seeds, connectivity=8)
            good = [j for j in range(1, n_s) if st_s[j, cv2.CC_STAT_AREA] >= max(6, int(0.18 * ref_area_pad))]
            if 2 <= len(good) <= 6:
                markers = np.zeros(loc_mask.shape, np.int32)
                markers[loc_mask == 0] = 1
                for k_id, g_id in enumerate(good, start=2):
                    markers[lbl_s == g_id] = k_id
                elev = cv2.cvtColor(np.round((1.0 - loc_prob) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
                ws = cv2.watershed(elev, markers)
                pieces = []
                valid_ok = True
                for k_id in range(2, len(good) + 2):
                    pm = ((ws == k_id) & (loc_mask > 0)).astype(np.uint8)
                    if pm.sum() < min_piece_pad:
                        valid_ok = False
                        break
                    pp = _poly_from_mask(pm, scale, w0, h0, float(rx0), float(ry0))
                    if pp is None:
                        valid_ok = False
                        break
                    pieces.append(pp)
                if valid_ok and len(pieces) >= 2:
                    out_polys.extend(pieces)
                    split_done = True
                    break

        if not split_done and area_orig >= 1.82 * ref_area_orig:
            k_est = max(2, min(12, int(round(area_orig / ref_area_orig))))
            sub_masks = _split_rect_mask(loc_mask, loc_prob, loc_gray, k_est, ref_area_pad, require_valley=True)
            if len(sub_masks) >= 2:
                pieces = []
                for sm in sub_masks:
                    pp = _poly_from_mask(sm, scale, w0, h0, float(rx0), float(ry0))
                    if pp is not None:
                        pieces.append(pp)
                if len(pieces) >= 2:
                    out_polys.extend(pieces)
                    split_done = True

        if not split_done:
            out_polys.append(p)

    # Step 2: Recover completely uncovered foreground components (zero thin-rim FP guard!)
    if do_recover and len(out_polys) >= 4:
        occ = np.zeros((FH, FW), np.uint8)
        for p in out_polys:
            cv2.fillPoly(occ, [np.round(np.asarray(p, np.float32) * scale).astype(np.int32)], 1)
        uncov = cv2.erode((fg_pad & (1 - occ)).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1)
        n_u, lbl_u, st_u, _ = cv2.connectedComponentsWithStats(uncov, connectivity=8)
        est_short = math.sqrt(max(ref_area_pad / 1.63, 16.0))
        for j in range(1, n_u):
            ua = float(st_u[j, cv2.CC_STAT_AREA])
            if ua < 0.45 * ref_area_pad:
                continue
            x, y, bw, bh = st_u[j, cv2.CC_STAT_LEFT], st_u[j, cv2.CC_STAT_TOP], st_u[j, cv2.CC_STAT_WIDTH], st_u[j, cv2.CC_STAT_HEIGHT]
            cmask = (lbl_u[y:y + bh, x:x + bw] == j).astype(np.uint8)
            cs, _ = cv2.findContours(cmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cs:
                continue
            rect = cv2.minAreaRect(max(cs, key=cv2.contourArea))
            short_side = min(rect[1])
            if short_side < 0.45 * est_short:
                # Reject thin rim crescent around an existing polygon
                continue
            k_est = max(1, min(12, int(round(ua / ref_area_pad))))
            sub_masks = _split_rect_mask(cmask, prob_f[y:y + bh, x:x + bw], gray_f[y:y + bh, x:x + bw], k_est, ref_area_pad, require_valley=False) if k_est >= 2 else [cmask]
            for sm in sub_masks:
                pp = _poly_from_mask(sm, scale, w0, h0, float(x), float(y))
                if pp is not None:
                    out_polys.append(pp)

    out_polys.sort(key=lambda p: (min(pt[1] for pt in p), min(pt[0] for pt in p)))
    return out_polys[:500]


def localize_pair(
    im_eo: np.ndarray,
    im_ir: np.ndarray,
    prob_eo: np.ndarray,
    prob_ir: np.ndarray,
) -> tuple[list[list[list[float]]], list[list[list[float]]], bool]:
    """Process IR first, then EO using IR panel count as close-up anti-shatter guard."""
    # 1. IR Localization
    ir_raw = v2.geometries(im_ir, "IR", prob_ir, {"method": "hybrid", "threshold": 0.55})
    ir_split = _split_oversized_and_recover(im_ir, "IR", prob_ir, ir_raw, do_split=True, do_recover=True)
    ir_polys = v3g.refine(im_ir, ir_split, 0.035)

    # 2. EO Close-Up Guard + Localization
    eo_std = v2.geometries(im_eo, "EO", prob_eo, {"method": "hybrid", "threshold": 0.55})
    fg_eo = cv2.erode((im_eo.max(2) > 6).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1)
    n_fg, lbl_fg, st_fg, _ = cv2.connectedComponentsWithStats(fg_eo, connectivity=8)
    fg_areas = [float(st_fg[j, cv2.CC_STAT_AREA]) for j in range(1, n_fg) if st_fg[j, cv2.CC_STAT_AREA] >= 12000]

    raw_singles = []
    for j in range(1, n_fg):
        a = float(st_fg[j, cv2.CC_STAT_AREA])
        if a < 12000:
            continue
        x, y, bw, bh = st_fg[j, cv2.CC_STAT_LEFT], st_fg[j, cv2.CC_STAT_TOP], st_fg[j, cv2.CC_STAT_WIDTH], st_fg[j, cv2.CC_STAT_HEIGHT]
        cm = (lbl_fg[y:y + bh, x:x + bw] == j).astype(np.uint8)
        cs, _ = cv2.findContours(cm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            continue
        rect = cv2.minAreaRect(max(cs, key=cv2.contourArea))
        if min(rect[1]) > 20 and 1.25 <= max(rect[1]) / min(rect[1]) <= 2.05:
            raw_singles.append(a)

    eo_areas = [gc.as_polygon(p).area for p in eo_std]
    base_s = float(np.percentile(raw_singles, 25)) if raw_singles else 0.0
    n_ref = max(len(ir_polys), len(fg_areas))
    is_shattered_closeup = (
        1 <= len(ir_polys) <= 18
        and len(fg_areas) >= 3
        and float(np.median(fg_areas)) >= 35000.0
        and (
            len(eo_std) > (1.35 if len(ir_polys) <= 13 else 1.50) * n_ref
            or (
                len(eo_std) < len(ir_polys)
                and bool(eo_areas)
                and base_s >= 55000.0
                and max(eo_areas) >= 1.80 * base_s
            )
        )
    )

    if is_shattered_closeup:
        # Reconstruct cleanly from native eroded foreground CCs + 1D/2D valley split for touching blocks
        if raw_singles:
            single_areas = [a for a in raw_singles if a <= 1.75 * base_s]
            ref_a = float(np.median(single_areas)) if single_areas else base_s
        else:
            ref_a = _estimate_ref_area(fg_areas)

        # Resize prob_eo to full res for accurate valley splitting of touching G01 blocks
        padded, scale, (sh, sw) = v2s.resize_frame(im_eo, "EO")
        prob_up = cv2.resize(prob_eo.astype(np.float32)[:sh, :sw] / 255.0, (im_eo.shape[1], im_eo.shape[0]), interpolation=cv2.INTER_LINEAR)
        gray_eo = cv2.cvtColor(im_eo, cv2.COLOR_BGR2GRAY).astype(np.float32)

        eo_polys = []
        for j in range(1, n_fg):
            a = float(st_fg[j, cv2.CC_STAT_AREA])
            if a < 8000:
                continue
            x, y, bw, bh = st_fg[j, cv2.CC_STAT_LEFT], st_fg[j, cv2.CC_STAT_TOP], st_fg[j, cv2.CC_STAT_WIDTH], st_fg[j, cv2.CC_STAT_HEIGHT]
            cm = (lbl_fg[y:y + bh, x:x + bw] == j).astype(np.uint8)
            k = max(1, min(12, int(round(a / max(ref_a, 1.0)))))
            sub_masks = _split_rect_mask(cm, prob_up[y:y + bh, x:x + bw], gray_eo[y:y + bh, x:x + bw], k, ref_a, require_valley=False) if (k >= 2 and a >= 1.55 * ref_a) else [cm]
            for sm in sub_masks:
                pp = _poly_from_mask(sm, 1.0, im_eo.shape[1], im_eo.shape[0], float(x), float(y))
                if pp is not None:
                    eo_polys.append(pp)
        eo_polys = v3g.refine(im_eo, eo_polys, 0.02)
    else:
        if len(ir_polys) > 13:
            eo_split = _split_oversized_and_recover(
                im_eo, "EO", prob_eo, eo_std, do_split=True, do_recover=(len(ir_polys) > 18)
            )
            eo_polys = v3g.refine(im_eo, eo_split, 0.035)
        else:
            eo_polys = v3g.refine(im_eo, eo_std, 0.035)

    eo_polys.sort(key=lambda p: (min(pt[1] for pt in p), min(pt[0] for pt in p)))
    ir_polys.sort(key=lambda p: (min(pt[1] for pt in p), min(pt[0] for pt in p)))
    return eo_polys, ir_polys, is_shattered_closeup


def run_localization_pipeline(refresh: bool = False, workers: int = 4) -> dict[str, Any]:
    oof_cache = gc.ART_DIR / "oof_polygons_v1.pkl"
    test_cache = gc.ART_DIR / "test_polygons_v1.pkl"
    report_path = gc.ART_DIR / "geometry_report_v1.json"

    if oof_cache.exists() and test_cache.exists() and not refresh:
        gc.log("Reusing cached oof_polygons_v1.pkl & test_polygons_v1.pkl")
        return {
            "oof_path": str(oof_cache),
            "test_path": str(test_cache),
            "report": json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {},
        }

    ds = gc.load_dataset_index()
    oof_maps = np.load(V2_ART / "oof_seg_probability.npy", mmap_mode="r")

    # Group train frames by pair stem (frame)
    train_pairs: dict[str, dict[str, tuple[int, dict[str, Any]]]] = collections.defaultdict(dict)
    for idx_i, m in enumerate(ds["train_frames"]):
        train_pairs[m["frame"]][m["mod"]] = (idx_i, m)

    def process_train_pair(stem: str):
        i_eo, m_eo = train_pairs[stem]["EO"]
        i_ir, m_ir = train_pairs[stem]["IR"]
        im_eo = gc.read_im(m_eo["image"])
        im_ir = gc.read_im(m_ir["image"])
        p_eo, p_ir, shat = localize_pair(im_eo, im_ir, oof_maps[i_eo], oof_maps[i_ir])
        st_eo = gc.tiou_stats(
            [{"label": "solar_panel", "points": s["points"]} for s in m_eo["evaluation_gt"]],
            [{"label": "solar_panel", "points": p} for p in p_eo],
        )
        st_ir = gc.tiou_stats(
            [{"label": "solar_panel", "points": s["points"]} for s in m_ir["evaluation_gt"]],
            [{"label": "solar_panel", "points": p} for p in p_ir],
        )
        return m_eo, m_ir, p_eo, p_ir, st_eo, st_ir, shat

    stems = sorted(train_pairs.keys())
    oof_polys: dict[str, list[list[list[float]]]] = {}
    stats_mod = {"EO": [], "IR": []}
    stats_grp = {"EO": collections.defaultdict(list), "IR": collections.defaultdict(list)}
    shat_groups = collections.Counter()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for k, res in enumerate(pool.map(process_train_pair, stems), 1):
            m_eo, m_ir, p_eo, p_ir, st_eo, st_ir, shat = res
            oof_polys[m_eo["key"]] = p_eo
            oof_polys[m_ir["key"]] = p_ir
            stats_mod["EO"].append(st_eo)
            stats_mod["IR"].append(st_ir)
            stats_grp["EO"][m_eo["split_group"]].append(st_eo)
            stats_grp["IR"][m_ir["split_group"]].append(st_ir)
            if shat:
                shat_groups[m_eo["split_group"]] += 1
            if k % 250 == 0 or k == len(stems):
                gc.log(f"OOF Pair Localization {k}/{len(stems)}")

    report = {
        "anti_shatter_triggered": dict(shat_groups),
        "EO": {
            "overall": gc.aggregate(stats_mod["EO"])["solar_panel"],
            "groups": {g: gc.aggregate(lst)["solar_panel"] for g, lst in sorted(stats_grp["EO"].items())},
        },
        "IR": {
            "overall": gc.aggregate(stats_mod["IR"])["solar_panel"],
            "groups": {g: gc.aggregate(lst)["solar_panel"] for g, lst in sorted(stats_grp["IR"].items())},
        },
    }
    gc.log(f"OOF Localization EO Overall: {report['EO']['overall']}")
    gc.log(f"OOF Localization IR Overall: {report['IR']['overall']}")
    gc.log(f"Anti-shatter triggered per group: {report['anti_shatter_triggered']}")
    gc.save_json(report_path, report)

    with oof_cache.with_suffix(".tmp").open("wb") as f:
        pickle.dump(oof_polys, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(oof_cache.with_suffix(".tmp"), oof_cache)

    # Test Inference
    test_maps = compute_test_seg_probabilities(ds["test_frames"])
    test_pairs: dict[str, dict[str, tuple[int, dict[str, Any]]]] = collections.defaultdict(dict)
    for idx_i, m in enumerate(ds["test_frames"]):
        test_pairs[m["frame"]][m["mod"]] = (idx_i, m)

    def process_test_pair(stem: str):
        i_eo, m_eo = test_pairs[stem]["EO"]
        i_ir, m_ir = test_pairs[stem]["IR"]
        im_eo = gc.read_im(m_eo["image"])
        im_ir = gc.read_im(m_ir["image"])
        p_eo, p_ir, shat = localize_pair(im_eo, im_ir, test_maps[i_eo], test_maps[i_ir])
        return m_eo["key"], p_eo, m_ir["key"], p_ir, shat

    test_stems = sorted(test_pairs.keys())
    test_polys: dict[str, list[list[list[float]]]] = {}
    test_shat = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for k, (k_eo, p_eo, k_ir, p_ir, shat) in enumerate(pool.map(process_test_pair, test_stems), 1):
            test_polys[k_eo] = p_eo
            test_polys[k_ir] = p_ir
            test_shat += int(shat)
            if k % 250 == 0 or k == len(test_stems):
                gc.log(f"Test Pair Localization {k}/{len(test_stems)}")

    gc.log(f"Test anti-shatter triggered on {test_shat}/{len(test_stems)} EO frames")
    with test_cache.with_suffix(".tmp").open("wb") as f:
        pickle.dump(test_polys, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(test_cache.with_suffix(".tmp"), test_cache)
    return {"oof_path": str(oof_cache), "test_path": str(test_cache), "report": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run_localization_pipeline(refresh=args.refresh, workers=args.workers)
