"""V4 Step 1: Palette-Unified 3-Channel Thermal Context Tensors, Domain-Invariant Features & Unwrapped DefectNet."""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

CODE_DIR = Path(__file__).resolve().parents[1]
CHATGPT_DIR = CODE_DIR.parent / "ChatGPT"
for _p in (str(CODE_DIR), str(CHATGPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gemini_common as gc
import solar_v2_net as v2n

ART4 = CODE_DIR / "artifacts_v4"
ART4.mkdir(parents=True, exist_ok=True)
V2_MODELS_DIR = CHATGPT_DIR / "artifacts_v2.0.0" / "models"

H4, W4 = 128, 80
Q_LO, Q_HI = -3.0, 12.0  # quantization range for [Ch0, Ch1, Ch2]

_IM_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IM_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Precomputed normalized grid for trimmed 2D linear plane fitting: [1, x, y]
_GX, _GY = np.meshgrid(np.linspace(-1.0, 1.0, W4, dtype=np.float32), np.linspace(-1.0, 1.0, H4, dtype=np.float32))
_PLANE_DESIGN = np.stack([np.ones_like(_GX), _GX, _GY], axis=-1).reshape(-1, 3)

# Interior mask (excluding outer 12% border) and edge mask
_IY0, _IY1 = int(0.12 * H4), int(0.88 * H4)
_IX0, _IX1 = int(0.12 * W4), int(0.88 * W4)
_INT_MASK = np.zeros((H4, W4), dtype=bool)
_INT_MASK[_IY0:_IY1, _IX0:_IX1] = True
_EDGE_MASK = ~_INT_MASK

FEAT_NAMES_V4 = [
    # r_s (Ch2 knn_detrend_res) peak & tail (7)
    "r_p99", "r_p995", "r_max", "r_top5", "r_f25", "r_f35", "r_f50",
    # d_s (Ch0 self_detrend) peak & tail (7)
    "d_p99", "d_p995", "d_max", "d_top5", "d_f25", "d_f35", "d_f50",
    # Interior vs edge & junction-box geometry (6)
    "r_int_p995", "r_int_max", "r_edge_max", "int_to_edge_ratio",
    "peak_dist_edge", "peak_dist_jbox",
    # Connected components on r_s > 3.2 (7) and d_s > 3.2 (4)
    "r_cc_area", "r_cc_h", "r_cc_w", "r_cc_aspect", "r_cc_fill", "r_cc_peak", "r_n_cc",
    "d_cc_area", "d_cc_fill", "d_cc_peak", "d_n_cc",
    # Spatial structure & Ch1 (knn_raw_diff) & spread (10)
    "col_max_r", "col_p90_r", "row_max_r", "cell_max_r", "cell_max_d",
    "ch1_med", "ch1_p90", "ch1_p99", "iqr_det_ratio", "rel_std_r",
    # Paired EO sun-glare features (4)
    "eo_frame_sat_frac", "eo_frame_max_sat_cc_frac", "eo_partner_sat_frac", "eo_partner_p99",
]


def is_color_frame(im: np.ndarray) -> bool:
    fg = im.max(2) > 30
    if int(fg.sum()) < 100:
        return False
    d = im.max(2).astype(np.int16) - im.min(2).astype(np.int16)
    return float(np.quantile(d[fg], 0.90)) > 25.0


def fit_palette(color_images: list[np.ndarray]) -> np.ndarray:
    """Fit a 256-entry BGR palette curve cold->hot, pinning [0,0,0] at 0 and [255,255,255] at 255."""
    px_list = []
    for im in color_images:
        m = im.max(2) > 12
        if np.any(m):
            px_list.append(im[m][::5])
    px = np.concatenate(px_list, axis=0).astype(np.float32)
    lum = px @ np.array([0.114, 0.587, 0.299], dtype=np.float32)
    bins = np.linspace(float(lum.min()), float(lum.max()), 129)
    curve = []
    for a, b in zip(bins[:-1], bins[1:]):
        sel = (lum >= a) & (lum < b)
        if int(sel.sum()) >= 20:
            curve.append(np.median(px[sel], axis=0))
    curve_arr = np.array([[0.0, 0.0, 0.0]] + curve + [[255.0, 255.0, 255.0]], dtype=np.float32)
    # Enforce monotonic luminance and deduplicate identical stops before LAB arc-length parameterization
    lab = cv2.cvtColor(np.clip(curve_arr, 0, 255).astype(np.uint8)[None], cv2.COLOR_BGR2LAB)[0].astype(np.float32)
    seg = np.linalg.norm(np.diff(lab, axis=0), axis=1)
    seg = np.maximum(seg, 1e-3)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    s /= s[-1]
    dense_s = np.linspace(0.0, 1.0, 256)
    pal = np.stack([np.interp(dense_s, s, curve_arr[:, c]) for c in range(3)], axis=1)
    pal[0] = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    pal[255] = np.array([255.0, 255.0, 255.0], dtype=np.float32)
    return pal.astype(np.float32)


def build_palette_cube(pal: np.ndarray) -> np.ndarray:
    g = np.arange(32, dtype=np.float32) * 8.0 + 4.0
    B, G, R = np.meshgrid(g, g, g, indexing="ij")
    cols = np.stack([B, G, R], axis=-1).reshape(-1, 3)
    idx = np.empty(len(cols), dtype=np.uint8)
    for s in range(0, len(cols), 4096):
        d = ((cols[s : s + 4096, None, :] - pal[None]) ** 2).sum(-1)
        idx[s : s + 4096] = d.argmin(1)
    cube = idx.reshape(32, 32, 32)
    cube[0, 0, 0] = 0
    cube[31, 31, 31] = 255
    return cube


def invert_palette(im: np.ndarray, cube: np.ndarray) -> np.ndarray:
    q = (im >> 3).astype(np.int32)
    return cube[q[..., 0], q[..., 1], q[..., 2]].astype(np.float32)


def _fit_trimmed_plane(raw_crop: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Fit a 2D linear plane a*x + b*y + c on [q15, q85] valid pixels so hotspots don't bias it."""
    v = raw_crop[valid_mask]
    if v.size < 32:
        return np.full((H4, W4), float(np.median(raw_crop)), dtype=np.float32)
    q15, q85 = np.quantile(v, [0.15, 0.85])
    trim = valid_mask & (raw_crop >= q15) & (raw_crop <= q85)
    if int(trim.sum()) < 24:
        trim = valid_mask
    flat_m = trim.ravel()
    A = _PLANE_DESIGN[flat_m]
    b = raw_crop.ravel()[flat_m]
    # Small ridge for numerical safety
    ATA = A.T @ A + np.diag([1e-3, 1e-2, 1e-2]).astype(np.float32)
    ATb = A.T @ b
    coef = np.linalg.solve(ATA, ATb)
    plane = (_PLANE_DESIGN @ coef).reshape(H4, W4)
    return plane.astype(np.float32)


def _cc_stats(bin_mask: np.ndarray, val_map: np.ndarray) -> tuple[float, float, float, float, float, float, float]:
    ncc, lab, stats, _ = cv2.connectedComponentsWithStats(bin_mask.astype(np.uint8), connectivity=8)
    if ncc <= 1:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    j = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = float(stats[j, cv2.CC_STAT_AREA]) / float(H4 * W4)
    ch_ = float(stats[j, cv2.CC_STAT_HEIGHT]) / float(H4)
    cw_ = float(stats[j, cv2.CC_STAT_WIDTH]) / float(W4)
    aspect = max(ch_, cw_) / max(min(ch_, cw_), 1e-3)
    fill = float(stats[j, cv2.CC_STAT_AREA]) / float(max(stats[j, cv2.CC_STAT_HEIGHT] * stats[j, cv2.CC_STAT_WIDTH], 1))
    peak = float(val_map[lab == j].max())
    return area, ch_, cw_, aspect, fill, peak, float(ncc - 1)


def _eo_glare_stats_for_frame(
    eo_im: np.ndarray | None,
    eo_polys: list[list[list[float]]],
    lk: dict[str, Any] | None,
    n_ir: int,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Compute EO frame-level sun glare and per-IR-polygon aligned EO saturation features."""
    p_sat = np.zeros(n_ir, dtype=np.float32)
    p_p99 = np.zeros(n_ir, dtype=np.float32)
    if eo_im is None or n_ir == 0:
        return 0.0, 0.0, p_sat, p_p99

    eo_gray = cv2.cvtColor(eo_im, cv2.COLOR_BGR2GRAY)
    fg = eo_im.max(2) > 6
    fg_area = max(float(fg.sum()), 1.0)
    frame_sat = float(((eo_gray > 248) & fg).sum()) / fg_area

    ncc, _, stats, _ = cv2.connectedComponentsWithStats(((eo_gray > 245) & fg).astype(np.uint8), connectivity=8)
    max_cc_frac = float(stats[1:, cv2.CC_STAT_AREA].max()) / fg_area if ncc > 1 else 0.0

    if lk is not None and len(eo_polys) > 0:
        idx1 = np.clip(lk["partner_idx1"], 0, len(eo_polys) - 1)
        d1 = lk["partner_d1"]
        # Cache warped EO gray per used partner idx
        cache: dict[int, tuple[float, float]] = {}
        dst = np.array([[0, 0], [47, 0], [47, 71], [0, 71]], dtype=np.float32)
        for i in range(n_ir):
            if float(d1[i]) > 0.35:
                continue
            pi = int(idx1[i])
            if pi not in cache:
                q = gc.polygon_quad(eo_polys[pi]).astype(np.float32)
                M = cv2.getPerspectiveTransform(q, dst)
                cr = cv2.warpPerspective(eo_gray, M, (48, 72), flags=cv2.INTER_LINEAR)
                cache[pi] = (float((cr > 245).mean()), float(np.quantile(cr, 0.99)) / 255.0)
            p_sat[i], p_p99[i] = cache[pi]

    return frame_sat, max_cc_frac, p_sat, p_p99


def process_ir_frame(
    ir_im: np.ndarray,
    polys: list[list[list[float]]],
    cube: np.ndarray | None,
    eo_im: np.ndarray | None,
    eo_polys: list[list[list[float]]],
    lk: dict[str, Any] | None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Produce (N, H4, W4, 3) uint8 tensors, (N, 45) float32 features, and is_color flag."""
    col = is_color_frame(ir_im)
    fg = ir_im.max(2) > 6
    if col and cube is not None:
        t = invert_palette(ir_im, cube)
    else:
        t = cv2.cvtColor(ir_im, cv2.COLOR_BGR2GRAY).astype(np.float32)

    n = len(polys)
    if n == 0:
        return (
            np.empty((0, H4, W4, 3), dtype=np.uint8),
            np.empty((0, len(FEAT_NAMES_V4)), dtype=np.float32),
            col,
        )

    dst = np.array([[0, 0], [W4 - 1, 0], [W4 - 1, H4 - 1], [0, H4 - 1]], dtype=np.float32)
    fg_f = fg.astype(np.float32)

    raw = np.empty((n, H4, W4), dtype=np.float32)
    valid = np.empty((n, H4, W4), dtype=bool)
    detrend = np.empty((n, H4, W4), dtype=np.float32)
    centers = np.empty((n, 2), dtype=np.float32)
    areas = np.empty(n, dtype=np.float32)
    meds = np.empty(n, dtype=np.float32)
    iqr_det = np.empty(n, dtype=np.float32)

    for i, pts in enumerate(polys):
        q = gc.polygon_quad(pts)
        c = q.mean(0)
        qs = (c + (q - c) * 0.95).astype(np.float32)
        centers[i] = c
        areas[i] = max(float(cv2.contourArea(qs)), 1.0)
        M = cv2.getPerspectiveTransform(qs, dst)
        flag = cv2.INTER_AREA if areas[i] > H4 * W4 else cv2.INTER_LINEAR
        cr = cv2.warpPerspective(t, M, (W4, H4), flags=flag)
        vm = cv2.warpPerspective(fg_f, M, (W4, H4), flags=cv2.INTER_LINEAR) > 0.60
        if int(vm.sum()) < int(0.30 * vm.size):
            vm[:] = True
        raw[i] = cr
        valid[i] = vm
        meds[i] = float(np.median(cr[vm]))
        plane = _fit_trimmed_plane(cr, vm)
        dt = cr - plane
        detrend[i] = dt
        dv = dt[vm]
        q1, q3 = np.quantile(dv, [0.25, 0.75])
        iqr_det[i] = float(q3 - q1)

    sig_det = max(float(np.median(iqr_det)) / 1.35, 1.2)

    if n >= 2:
        d = np.linalg.norm(centers[:, None] - centers[None, :], axis=2)
        d *= 1.0 + np.abs(np.log(np.maximum(areas[:, None], 1.0) / np.maximum(areas[None, :], 1.0)))
        np.fill_diagonal(d, np.inf)
        knn = np.argsort(d, axis=1)[:, : min(6, n - 1)]
        knn_med_diffs = np.array([abs(meds[i] - float(np.median(meds[knn[i]]))) for i in range(n)], dtype=np.float32)
        sig_raw = max(sig_det, 0.5 * float(np.median(knn_med_diffs)), 1.5)
    else:
        knn = None
        sig_raw = sig_det

    eo_sat, eo_max_cc, eo_p_sat, eo_p_p99 = _eo_glare_stats_for_frame(eo_im, eo_polys, lk, n)

    tensors = np.empty((n, H4, W4, 3), dtype=np.uint8)
    feats = np.zeros((n, len(FEAT_NAMES_V4)), dtype=np.float32)

    for i in range(n):
        vm = valid[i]
        ch0 = np.where(vm, detrend[i] / sig_det, 0.0).astype(np.float32)

        if knn is not None:
            nn = knn[i]
            tmpl_raw = np.median(raw[nn], axis=0)
            tmpl_raw_f = tmpl_raw[::-1, ::-1]
            if float(np.abs((raw[i] - tmpl_raw)[vm]).mean()) <= float(np.abs((raw[i] - tmpl_raw_f)[vm]).mean()):
                kr = tmpl_raw
            else:
                kr = tmpl_raw_f
            ch1 = np.where(vm, (raw[i] - kr) / sig_raw, 0.0).astype(np.float32)

            tmpl_dt = np.median(detrend[nn], axis=0)
            tmpl_dt_f = tmpl_dt[::-1, ::-1]
            if float(np.abs((detrend[i] - tmpl_dt)[vm]).mean()) <= float(np.abs((detrend[i] - tmpl_dt_f)[vm]).mean()):
                kd = tmpl_dt
            else:
                kd = tmpl_dt_f
            ch2 = np.where(vm, (detrend[i] - kd) / sig_det, 0.0).astype(np.float32)
        else:
            ch1 = np.where(vm, (raw[i] - meds[i]) / sig_raw, 0.0).astype(np.float32)
            ch2 = ch0.copy()

        stack = np.stack([ch0, ch1, ch2], axis=-1)
        tensors[i] = np.round(np.clip((stack - Q_LO) / (Q_HI - Q_LO) * 255.0, 0.0, 255.0)).astype(np.uint8)

        # Compute domain-invariant physical features from Gaussian-smoothed maps
        r_s = cv2.GaussianBlur(ch2, (3, 3), 0.8)
        d_s = cv2.GaussianBlur(ch0, (3, 3), 0.8)
        k_s = cv2.GaussianBlur(ch1, (3, 3), 0.8)

        rv = r_s[vm]
        dv = d_s[vm]
        kv = k_s[vm]

        r_p99, r_p995, r_mx = np.percentile(rv, [99.0, 99.5, 100.0])
        r_top5 = float(np.mean(np.sort(rv)[-max(3, len(rv) // 20) :]))
        d_p99, d_p995, d_mx = np.percentile(dv, [99.0, 99.5, 100.0])
        d_top5 = float(np.mean(np.sort(dv)[-max(3, len(dv) // 20) :]))

        m_int = vm & _INT_MASK
        if int(m_int.sum()) < 16:
            m_int = _INT_MASK
        m_edge = vm & _EDGE_MASK
        if int(m_edge.sum()) < 16:
            m_edge = _EDGE_MASK
        r_int_v = r_s[m_int]
        r_int_p995 = float(np.percentile(r_int_v, 99.5))
        r_int_max = float(r_int_v.max())
        r_edge_max = float(r_s[m_edge].max())
        int_to_edge = r_int_max / max(r_edge_max, 0.5)

        r_masked = np.where(vm, r_s, -1e9)
        py, px = np.unravel_index(int(np.argmax(r_masked)), (H4, W4))
        yn, xn = (py + 0.5) / float(H4), (px + 0.5) / float(W4)
        peak_dist_edge = float(min(xn, 1.0 - xn, yn, 1.0 - yn))
        peak_dist_jbox = float(min(np.hypot(xn - 0.5, yn - 0.0), np.hypot(xn - 0.5, yn - 1.0)))

        r_cc = _cc_stats((r_s > 3.2) & vm, r_s)
        d_cc_a, _, _, _, d_cc_fill, d_cc_pk, d_ncc = _cc_stats((d_s > 3.2) & vm, d_s)

        r_pos_map = np.where(vm, r_s, 0.0)
        col_means = np.mean(r_pos_map, axis=0)
        row_means = np.mean(r_pos_map, axis=1)
        col_max_r = float(col_means.max())
        col_p90_r = float(np.percentile(col_means, 90.0))
        row_max_r = float(row_means.max())
        cell_max_r = float(cv2.resize(r_s, (6, 10), interpolation=cv2.INTER_AREA).max())
        cell_max_d = float(cv2.resize(d_s, (6, 10), interpolation=cv2.INTER_AREA).max())

        ch1_med = float(np.median(kv))
        ch1_p90, ch1_p99 = np.percentile(kv, [90.0, 99.0])
        iqr_ratio = float(iqr_det[i]) / max(float(np.median(iqr_det)), 1e-3)
        rel_std_r = float(np.std(rv))

        feats[i] = [
            float(r_p99), float(r_p995), float(r_mx), r_top5, float((rv > 2.5).mean()), float((rv > 3.5).mean()), float((rv > 5.0).mean()),
            float(d_p99), float(d_p995), float(d_mx), d_top5, float((dv > 2.5).mean()), float((dv > 3.5).mean()), float((dv > 5.0).mean()),
            r_int_p995, r_int_max, r_edge_max, int_to_edge, peak_dist_edge, peak_dist_jbox,
            *r_cc,
            d_cc_a, d_cc_fill, d_cc_pk, d_ncc,
            col_max_r, col_p90_r, row_max_r, cell_max_r, cell_max_d,
            ch1_med, float(ch1_p90), float(ch1_p99), iqr_ratio, rel_std_r,
            eo_sat, eo_max_cc, float(eo_p_sat[i]), float(eo_p_p99[i]),
        ]

    return tensors, np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32), col


def compute_unwrapped_dnet_te(
    pack_ir: dict[str, Any],
    by_key: dict[str, dict[str, Any]],
    te_polys: dict[str, list[list[list[float]]]],
    col_te: np.ndarray,
    cube: np.ndarray,
) -> np.ndarray:
    """Run 3-fold DefectNet (clf_IR_fold{0,1,2}.pt) on palette-inverted grayscale COLOR frames."""
    dnet_unw = pack_ir["dnet_te"].copy()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    clfs = [v2n.load_classifier(V2_MODELS_DIR / f"clf_IR_fold{f}.pt", dev) for f in range(3)]
    mean_t = torch.tensor(_IM_MEAN, device=dev).view(1, 3, 1, 1)
    std_t = torch.tensor(_IM_STD, device=dev).view(1, 3, 1, 1)

    color_keys = [k for k in pack_ir["te_keys"] if pack_ir["te_slices"][k][1] > pack_ir["te_slices"][k][0] and col_te[pack_ir["te_slices"][k][0]]]
    gc.log(f"Running 3-fold DefectNet on {len(color_keys)} palette-unwrapped COLOR test frames...")

    for k in color_keys:
        s, e = pack_ir["te_slices"][k]
        im = gc.read_im(by_key[k]["image"])
        fg = im.max(2) > 6
        t = invert_palette(im, cube)
        fg_v = t[fg]
        if len(fg_v) >= 64:
            lo, hi = np.quantile(fg_v, [0.01, 0.995])
            span = max(float(hi - lo), 18.0)
            t_u8 = np.clip((t - lo) * 230.0 / span + 12.0, 0.0, 255.0).astype(np.uint8)
            t_u8[~fg] = 0
        else:
            t_u8 = np.clip(t, 0, 255).astype(np.uint8)
        im_unw = cv2.cvtColor(t_u8, cv2.COLOR_GRAY2BGR)

        crops = [gc.crop_module_rectified(im_unw, pts, out_w=144, out_h=224, pad=1.02)[:, :, ::-1].copy() for pts in te_polys[k]]
        x = (torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).float().to(dev) / 255.0 - mean_t) / std_t
        zs_all, cs_all = [], []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=(dev == "cuda")):
            for bs in range(0, len(x), 64):
                xb = x[bs : bs + 64]
                xb_f = torch.flip(xb, dims=[-1])
                zs, cs = [], []
                for m in clfs:
                    z0, c0 = m(xb)
                    z1, c1 = m(xb_f)
                    zs.append(0.5 * (z0.float() + z1.float()))
                    cs.append(0.5 * (c0.float() + c1.float()))
                zs_all.append(torch.stack(zs).mean(0).cpu().numpy())
                cs_all.append(torch.stack(cs).mean(0).cpu().numpy())
        z_arr = np.concatenate(zs_all, axis=0)
        c_arr = np.concatenate(cs_all, axis=0)
        dnet_unw[s:e, 0] = z_arr
        dnet_unw[s:e, 1] = 1.0 / (1.0 + np.exp(-np.clip(z_arr, -20.0, 20.0)))
        dnet_unw[s:e, 2:8] = c_arr
    return dnet_unw


def build_all(refresh: bool = False, workers: int = 8) -> dict[str, Any]:
    data_path = ART4 / "v4_ir_data.pkl"
    tr_ten_path = ART4 / "v4_tensors_tr.npy"
    te_ten_path = ART4 / "v4_tensors_te.npy"
    if not refresh and data_path.exists() and tr_ten_path.exists() and te_ten_path.exists():
        gc.log("Reusing cached v4_ir_data.pkl & v4 tensors")
        with data_path.open("rb") as f:
            return pickle.load(f)

    t0 = time.time()
    ds = gc.load_dataset_index()
    with (gc.ART_DIR / "oof_polygons_v1.pkl").open("rb") as f:
        oof_polys = pickle.load(f)
    with (gc.ART_DIR / "test_polygons_v1.pkl").open("rb") as f:
        te_polys = pickle.load(f)
    with (gc.ART_DIR / "features_IR_v1.pkl").open("rb") as f:
        pack_ir = pickle.load(f)
    with (gc.ART_DIR / "cross_modal_links_v1.pkl").open("rb") as f:
        links = pickle.load(f)

    by_key = {m["key"]: m for m in ds["train_frames"] + ds["test_frames"]}

    # 1. Fit unsupervised Ironbow palette on test false-color IR images
    col_ims = []
    n_te_color = 0
    for k in pack_ir["te_keys"]:
        im = gc.read_im(by_key[k]["image"])
        if is_color_frame(im):
            n_te_color += 1
            if n_te_color % 2 == 1:
                col_ims.append(im)
    pal = fit_palette(col_ims)
    cube = build_palette_cube(pal)
    gc.log(f"Palette fitted on {len(col_ims)}/{n_te_color} color test IR frames (of {len(pack_ir['te_keys'])})")

    # Palette monotonicity sanity check
    for label, bgr in [
        ("black(0,0,0)", (0, 0, 0)),
        ("purple(100,20,60)", (100, 20, 60)),
        ("orange(20,130,240)", (20, 130, 240)),
        ("yellow(20,240,255)", (20, 240, 255)),
        ("white(255,255,255)", (255, 255, 255)),
    ]:
        q = (np.array(bgr, dtype=np.int32) >> 3)
        gc.log(f"  Palette check {label:20s} -> idx {int(cube[q[0], q[1], q[2]])}")

    out: dict[str, Any] = {
        "pal": pal,
        "feat_names": FEAT_NAMES_V4,
        "H4": H4,
        "W4": W4,
        "Q_LO": Q_LO,
        "Q_HI": Q_HI,
    }

    for split, keys, slices, polys_d, eo_polys_d, links_split, nrows, ten_path in (
        ("tr", pack_ir["tr_keys"], pack_ir["tr_slices"], oof_polys, oof_polys, links["train"], len(pack_ir["X_tr"]), tr_ten_path),
        ("te", pack_ir["te_keys"], pack_ir["te_slices"], te_polys, te_polys, links["test"], len(pack_ir["X_te"]), te_ten_path),
    ):
        T_arr = np.empty((nrows, H4, W4, 3), dtype=np.uint8)
        F_arr = np.zeros((nrows, len(FEAT_NAMES_V4)), dtype=np.float32)
        col_flag = np.zeros(nrows, dtype=bool)
        col_frames = 0

        def _worker(k: str):
            im = gc.read_im(by_key[k]["image"])
            lk = links_split.get(k)
            eo_k = lk["partner_key"] if lk is not None else k.replace("/IR/", "/EO/")
            eo_im = gc.read_im(by_key[eo_k]["image"]) if eo_k in by_key else None
            eo_pl = eo_polys_d.get(eo_k, [])
            return process_ir_frame(im, polys_d[k], cube, eo_im, eo_pl, lk)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for k, (Ti, Fi, is_c) in zip(keys, pool.map(_worker, keys)):
                s, e = slices[k]
                assert len(Ti) == (e - s), f"Mismatch {k}: {len(Ti)} vs {e-s}"
                if is_c:
                    col_frames += 1
                if e > s:
                    T_arr[s:e] = Ti
                    F_arr[s:e] = Fi
                    col_flag[s:e] = is_c

        np.save(ten_path, T_arr)
        out[f"F_{split}"] = F_arr
        out[f"col_{split}"] = col_flag
        gc.log(f"{split}: {nrows} panels, color_frames={col_frames}/{len(keys)}, color_panels={int(col_flag.sum())}, saved {ten_path.name}")

    out["dnet_te_unw"] = compute_unwrapped_dnet_te(pack_ir, by_key, te_polys, out["col_te"], cube)

    with data_path.with_suffix(".tmp").open("wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(data_path.with_suffix(".tmp"), data_path)

    # Verification printouts across Train Positives, Train Negatives, and Test Regimes
    y = pack_ir["y_anom"].astype(int)
    grp = pack_ir["row_groups"]
    F_tr, F_te = out["F_tr"], out["F_te"]
    col_te = out["col_te"]
    n_p_te = np.expm1(np.maximum(pack_ir["X_te"][:, 478], 0.0))

    gc.log("\n--- Feature Alignment Sanity Check ---")
    for col_name in ("r_p995", "r_int_p995", "d_p995", "cell_max_r"):
        ci = FEAT_NAMES_V4.index(col_name)
        g_pos = {g: round(float(np.median(F_tr[(grp == g) & (y == 1), ci])), 2) for g in ("G01", "G02", "G03", "G04")}
        tr_neg_99 = round(float(np.percentile(F_tr[y == 0, ci], 99)), 2)
        c_99 = round(float(np.percentile(F_te[col_te, ci], 99)), 2)
        cl_99 = round(float(np.percentile(F_te[(~col_te) & (n_p_te < 12), ci], 99)), 2)
        md_99 = round(float(np.percentile(F_te[(~col_te) & (n_p_te >= 12) & (n_p_te < 28), ci], 99)), 2)
        wd_99 = round(float(np.percentile(F_te[(~col_te) & (n_p_te >= 50), ci], 99)), 2)
        gc.log(f"  {col_name:12s}: pos_med={g_pos} | tr_neg_p99={tr_neg_99:5.2f} | test_p99: COLOR={c_99:5.2f} CLOSE={cl_99:5.2f} MED={md_99:5.2f} WIDE={wd_99:5.2f}")

    gc.log(f"Done Step 1 in {time.time() - t0:.1f}s")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    build_all(refresh=args.refresh, workers=args.workers)
