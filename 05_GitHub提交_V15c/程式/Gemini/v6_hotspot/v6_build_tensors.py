"""V6 Step 1: Domain-Invariant 4-Channel Tensors (with R_pure & 1.8x Context), 64-Dim Border-Bleed-Aware Features & Synthetic Ironbow Holdout."""
from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCH_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache", "torch"))

import argparse
import collections
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

CODE_DIR = Path(__file__).resolve().parents[1]
V4_DIR = CODE_DIR / "v4_hotspot"
for _p in (str(CODE_DIR), str(V4_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gemini_common as gc
import gemini_models as gm
import v4_features as v4fe

ART4 = CODE_DIR / "artifacts_v4"
ART6 = CODE_DIR / "artifacts_v6"
ART6.mkdir(parents=True, exist_ok=True)

CH_H, CH_W = 96, 60
OUT_SZ = 112
_EL11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
_K3 = np.ones((3, 3), np.uint8)
_K5 = np.ones((5, 5), np.uint8)

_FEAT_BASE_NAMES = [
    # 1..15: R_pure_T (temperature domain)
    "rt_max", "rt_top4", "rt_top16", "rt_top32", "rt_p99", "rt_p995",
    "rt_area40", "rt_area70", "rt_area100",
    "rt_er4_max", "rt_er4_top16", "rt_er6_max", "rt_er6_top16", "rt_er4_er2_ratio",
    "rt_hv_min",
    # 16..30: R_pure_wh (Ironbow whiteness / upper-tail domain)
    "rw_max", "rw_top4", "rw_top16", "rw_top32", "rw_p99", "rw_p995",
    "rw_area40", "rw_area70", "rw_area100",
    "rw_er4_max", "rw_er4_top16", "rw_er6_max", "rw_er6_top16", "rw_er4_er2_ratio",
    "rw_hv_min",
    # 31..40: Peak position & 1.8x Context Seam-Crossing Check
    "pk_xr", "pk_yr", "dist_edge", "is_border_sliver",
    "seam_drop_3px", "seam_drop_6px", "seam_drop_min", "seam_T_pk",
    "out_to_in_ratio", "jbox_dist",
    # 41..47: 2D Blob morphology & Isotherm Ring
    "cc_area", "cc_w", "cc_h", "cc_aspect", "cc_fill", "ring_area", "is_color_f",
    # 48..57: Frame/Panel context + EO glare + V4 carryover stats
    "log_n_panels", "panel_T_med_rel", "panel_T_iqr", "frame_T_iqr",
    "eo_frame_sat_frac", "eo_frame_max_sat_cc_frac", "eo_partner_sat_frac", "eo_partner_p99",
    "v4_r_p995", "v4_ch1_med",
]
# + 7 Multi-View Track LOO features -> 64 total!
FEAT_NAMES_V6 = _FEAT_BASE_NAMES + [
    "trk_s_rt_er4", "trk_w_rt_er4", "trk_s_rw_er4", "trk_w_rw_er4",
    "trk_s_seam", "trk_w_seam", "trk_len_w",
]


def poly_to_quad_aligned(pts: list[list[float]]) -> np.ndarray:
    """Return consistent image-aligned [TL, TR, BR, BL] corners so frame templates align."""
    arr = np.asarray(pts, dtype=np.float32)
    box = cv2.boxPoints(cv2.minAreaRect(arr))
    ys = np.argsort(box[:, 1])
    top = box[ys[:2]]
    bot = box[ys[2:]]
    tl, tr = top[np.argsort(top[:, 0])]
    bl, br = bot[np.argsort(bot[:, 0])]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def unwrap_ironbow_v6(
    im_bgr: np.ndarray,
    cube: np.ndarray | None,
    is_color: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Return (T_repaired [float32], wh [float32], ring_mask [uint8], T_raw_bgr_desat_dbg)."""
    fg = im_bgr.max(2) > 6
    if not is_color or cube is None:
        T = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        fg_v = T[fg]
        if fg_v.size >= 32:
            q70, q995 = np.percentile(fg_v, [70.0, 99.5])
            span = max(float(q995 - q70), 25.0)
            wh = np.clip((T - q70) / span * 255.0, 0.0, 255.0).astype(np.float32)
        else:
            wh = T.copy()
        wh[~fg] = 0.0
        ring_mask = np.zeros(T.shape, dtype=np.uint8)
        return T, wh, ring_mask, None

    T = v4fe.invert_palette(im_bgr, cube)
    B = im_bgr[:, :, 0].astype(np.float32)
    G = im_bgr[:, :, 1].astype(np.float32)
    R = im_bgr[:, :, 2].astype(np.float32)
    wh_raw = np.where((R > 175.0) & (G > 135.0), np.minimum(np.minimum(R, G), B), 0.0).astype(np.float32)

    # Isotherm-overflow core repair: desaturated core surrounded by bright white ring (wh >= 210)
    mx = np.maximum(np.maximum(R, G), B)
    mn = np.minimum(np.minimum(R, G), B)
    w210 = (wh_raw >= 210.0).astype(np.uint8)
    closed = cv2.morphologyEx(w210, cv2.MORPH_CLOSE, _EL11)
    # Also check dilated white neighbor density (at least 6 white pixels in 9x9 around core)
    nbr_w = cv2.boxFilter(w210.astype(np.float32), -1, (9, 9), normalize=False)
    desat_core = (closed > 0) & (w210 == 0) & ((mx - mn) < 65.0) & (mx > 95.0) & (nbr_w >= 6.0)
    ring_mask = desat_core.astype(np.uint8)

    T_rep = np.where(desat_core, 265.0, T).astype(np.float32)
    wh_rep = np.where(desat_core, 255.0, wh_raw).astype(np.float32)
    return T_rep, wh_rep, ring_mask, None


def _hv_min_2d(m: np.ndarray) -> np.ndarray:
    gv = cv2.GaussianBlur(m, (1, 15), 0.0, sigmaY=4.5)
    gh = cv2.GaussianBlur(m, (15, 1), 4.5, sigmaY=0.0)
    return np.minimum(m - gv, m - gh)


def _extract_frame_v6(
    im_bgr: np.ndarray,
    polys: list[list[list[float]]],
    cube: np.ndarray | None,
    is_color: bool,
    f4_slice: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (n, 112, 112, 4) uint8 tensors & (n, 57) base float32 features for one frame."""
    n = len(polys)
    if n == 0:
        return (
            np.empty((0, OUT_SZ, OUT_SZ, 4), dtype=np.uint8),
            np.empty((0, len(_FEAT_BASE_NAMES)), dtype=np.float32),
        )

    T_rep, wh_rep, ring_mask, _ = unwrap_ironbow_v6(im_bgr, cube, is_color)
    fg = im_bgr.max(2) > 6
    fg_v = T_rep[fg]
    if fg_v.size >= 32:
        q25, q50, q75 = np.percentile(fg_v, [25.0, 50.0, 75.0])
        frame_T_med = float(q50)
        frame_T_iqr = max(float(q75 - q25), 15.0)
    else:
        frame_T_med = 128.0
        frame_T_iqr = 25.0

    dst_p = np.array([[0, 0], [CH_W - 1, 0], [CH_W - 1, CH_H - 1], [0, CH_H - 1]], dtype=np.float32)
    dst_ctx = np.array([[0, 0], [OUT_SZ - 1, 0], [OUT_SZ - 1, OUT_SZ - 1], [0, OUT_SZ - 1]], dtype=np.float32)

    T_w = np.empty((n, CH_H, CH_W), dtype=np.float32)
    wh_w = np.empty((n, CH_H, CH_W), dtype=np.float32)
    rg_w = np.empty((n, CH_H, CH_W), dtype=np.float32)
    ctx_T_all = np.empty((n, OUT_SZ, OUT_SZ), dtype=np.float32)
    L_T = np.empty((n, CH_H, CH_W), dtype=np.float32)
    L_wh = np.empty((n, CH_H, CH_W), dtype=np.float32)
    p_meds = np.empty(n, dtype=np.float32)
    p_iqrs = np.empty(n, dtype=np.float32)

    for j, pts in enumerate(polys):
        q = poly_to_quad_aligned(pts)
        area = max(float(cv2.contourArea(q)), 1.0)
        flag = cv2.INTER_AREA if area > CH_H * CH_W else cv2.INTER_LINEAR
        M = cv2.getPerspectiveTransform(q, dst_p)
        tw = cv2.warpPerspective(T_rep, M, (CH_W, CH_H), flags=flag, borderMode=cv2.BORDER_REPLICATE)
        ww = cv2.warpPerspective(wh_rep, M, (CH_W, CH_H), flags=flag, borderMode=cv2.BORDER_REPLICATE)
        rw = cv2.warpPerspective(ring_mask.astype(np.float32), M, (CH_W, CH_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        T_w[j] = tw
        wh_w[j] = ww
        rg_w[j] = rw

        q25p, q50p, q75p = np.percentile(tw, [25.0, 50.0, 75.0])
        p_meds[j] = float(q50p)
        p_iqrs[j] = float(q75p - q25p)

        # In-panel smooth local background subtraction -> kills panel-to-panel vignetting
        bg_t = cv2.GaussianBlur(tw, (0, 0), 11.0)
        bg_w = cv2.GaussianBlur(ww, (0, 0), 11.0)
        L_T[j] = cv2.GaussianBlur(np.maximum(0.0, tw - bg_t), (3, 3), 0.7)
        L_wh[j] = cv2.GaussianBlur(np.maximum(0.0, ww - bg_w), (3, 3), 0.7)

        # 1.8x expanded context quad
        c = q.mean(axis=0, keepdims=True)
        q_ctx = (c + (q - c) * 1.8).astype(np.float32)
        Mc = cv2.getPerspectiveTransform(q_ctx, dst_ctx)
        ctx_T_all[j] = cv2.warpPerspective(T_rep, Mc, (OUT_SZ, OUT_SZ), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

    if n >= 8:
        tmpl_T = cv2.dilate(np.percentile(L_T, 75.0, axis=0).astype(np.float32), _K5)
        tmpl_wh = cv2.dilate(np.percentile(L_wh, 75.0, axis=0).astype(np.float32), _K5)
    else:
        tmpl_T = np.zeros((CH_H, CH_W), dtype=np.float32)
        tmpl_wh = np.zeros((CH_H, CH_W), dtype=np.float32)

    R_pure_T = np.maximum(0.0, L_T - tmpl_T[None, :, :])
    R_pure_wh = np.maximum(0.0, L_wh - tmpl_wh[None, :, :])

    tensors = np.empty((n, OUT_SZ, OUT_SZ, 4), dtype=np.uint8)
    feats = np.zeros((n, len(_FEAT_BASE_NAMES)), dtype=np.float32)
    log_n = float(np.log1p(n))

    # Mapping from (CH_H, CH_W) panel coords to 1.8x (OUT_SZ, OUT_SZ) context coords:
    # Panel center maps to OUT_SZ/2, panel spans [0.4/1.8 .. 1.4/1.8] of OUT_SZ!
    c_off = OUT_SZ * (0.4 / 1.8)
    c_span = OUT_SZ / 1.8

    for j in range(n):
        rt = R_pure_T[j]
        rw = R_pure_wh[j]
        tw = T_w[j]

        # Build 4-ch (112, 112, 4) uint8 tensor
        ch0_f = (tw - p_meds[j]) / frame_T_iqr
        ch0_u = np.clip((ch0_f + 2.0) / 8.0 * 255.0, 0.0, 255.0)
        ch1_u = np.clip(rt / 140.0 * 255.0, 0.0, 255.0)
        ch2_u = np.clip(rw / 180.0 * 255.0, 0.0, 255.0)
        ch3_f = (ctx_T_all[j] - p_meds[j]) / frame_T_iqr
        ch3_u = np.clip((ch3_f + 2.5) / 9.0 * 255.0, 0.0, 255.0)

        # Resize panel channels (96x60 -> 112x112)
        c0 = cv2.resize(ch0_u.astype(np.float32), (OUT_SZ, OUT_SZ), interpolation=cv2.INTER_LINEAR)
        c1 = cv2.resize(ch1_u.astype(np.float32), (OUT_SZ, OUT_SZ), interpolation=cv2.INTER_LINEAR)
        c2 = cv2.resize(ch2_u.astype(np.float32), (OUT_SZ, OUT_SZ), interpolation=cv2.INTER_LINEAR)
        tensors[j, :, :, 0] = np.round(np.clip(c0, 0, 255)).astype(np.uint8)
        tensors[j, :, :, 1] = np.round(np.clip(c1, 0, 255)).astype(np.uint8)
        tensors[j, :, :, 2] = np.round(np.clip(c2, 0, 255)).astype(np.uint8)
        tensors[j, :, :, 3] = np.round(np.clip(ch3_u, 0, 255)).astype(np.uint8)

        # Features from rt and rw
        hv_t = _hv_min_2d(rt)
        hv_w = _hv_min_2d(rw)

        def _dom_stats(m: np.ndarray, hv_m: np.ndarray):
            er2 = m[2:-2, 2:-2]
            er4 = m[4:-4, 4:-4]
            er6 = m[6:-6, 6:-6]
            f2 = np.sort(er2.ravel())
            f4 = np.sort(er4.ravel())
            f6 = np.sort(er6.ravel())
            m_max = float(f2[-1])
            m_top4 = float(np.mean(f2[-4:]))
            m_top16 = float(np.mean(f2[-16:]))
            m_top32 = float(np.mean(f2[-32:]))
            m_p99 = float(np.percentile(f2, 99.0))
            m_p995 = float(np.percentile(f2, 99.5))
            a40 = float((er2 >= 40.0).sum()) / float(er2.size)
            a70 = float((er2 >= 70.0).sum()) / float(er2.size)
            a100 = float((er2 >= 100.0).sum()) / float(er2.size)
            e4_max = float(f4[-1])
            e4_top16 = float(np.mean(f4[-16:]))
            e6_max = float(f6[-1])
            e6_top16 = float(np.mean(f6[-16:]))
            ratio = e4_top16 / max(m_top16, 1.0)
            hv_pk = float(hv_m[2:-2, 2:-2].max())
            return [
                m_max, m_top4, m_top16, m_top32, m_p99, m_p995,
                a40, a70, a100, e4_max, e4_top16, e6_max, e6_top16, ratio, hv_pk,
            ]

        st_t = _dom_stats(rt, hv_t)
        st_w = _dom_stats(rw, hv_w)

        # Peak coords in inner (2px eroded) rt
        inner_rt = rt[2:-2, 2:-2]
        iy_i, ix_i = np.unravel_index(int(np.argmax(inner_rt)), inner_rt.shape)
        iy = iy_i + 2
        ix = ix_i + 2
        xr = ix / float(CH_W - 1)
        yr = iy / float(CH_H - 1)
        dist_edge = float(min(xr, 1.0 - xr, yr, 1.0 - yr))
        is_sliver = 1.0 if (xr > 0.915 or xr < 0.085) else 0.0

        # 1.8x Context Seam-Crossing Check
        cx_p = int(round(c_off + xr * c_span))
        cy_p = int(round(c_off + yr * c_span))
        # Clamp inside 1.8x map
        cx_p = max(0, min(OUT_SZ - 1, cx_p))
        cy_p = max(0, min(OUT_SZ - 1, cy_p))
        ctx_m = ctx_T_all[j]
        t_pk = float(tw[iy, ix])
        # Determine direction to nearest edge in context coords
        d_left, d_right = xr, 1.0 - xr
        d_top, d_bot = yr, 1.0 - yr
        dmin = min(d_left, d_right, d_top, d_bot)
        # Edge point in context coords + outward normal
        if dmin == d_left:
            ex, ey, nx_, ny_ = c_off, cy_p, -1.0, 0.0
        elif dmin == d_right:
            ex, ey, nx_, ny_ = c_off + c_span, cy_p, 1.0, 0.0
        elif dmin == d_top:
            ex, ey, nx_, ny_ = cx_p, c_off, 0.0, -1.0
        else:
            ex, ey, nx_, ny_ = cx_p, c_off + c_span, 0.0, 1.0

        def _sample_ctx(px_f: float, py_f: float) -> float:
            sx = max(1, min(OUT_SZ - 2, int(round(px_f))))
            sy = max(1, min(OUT_SZ - 2, int(round(py_f))))
            return float(np.max(ctx_m[sy - 1 : sy + 2, sx - 1 : sx + 2]))

        t_out3 = _sample_ctx(ex + nx_ * 3.0, ey + ny_ * 3.0)
        t_out6 = _sample_ctx(ex + nx_ * 6.0, ey + ny_ * 6.0)
        seam_3 = (t_pk - t_out3) / frame_T_iqr
        seam_6 = (t_pk - t_out6) / frame_T_iqr
        seam_min = min(seam_3, seam_6)
        out_in_ratio = max(t_out3, t_out6) / max(t_pk, 1.0)
        jbox_dist = float(min(np.hypot(xr - 0.5, yr - 0.08), np.hypot(xr - 0.5, yr - 0.92)))

        # 2D blob morphology at 45% peak on er2 rt
        pk_val = float(inner_rt[iy_i, ix_i])
        if pk_val > 12.0:
            bm = (inner_rt >= 0.45 * pk_val).astype(np.uint8)
            ncc, lbl, stats, _ = cv2.connectedComponentsWithStats(bm, connectivity=8)
            cid = int(lbl[iy_i, ix_i])
            if cid > 0:
                area_c = int(stats[cid, cv2.CC_STAT_AREA])
                cw_c = int(stats[cid, cv2.CC_STAT_WIDTH])
                ch_c = int(stats[cid, cv2.CC_STAT_HEIGHT])
                cc_area = float(area_c) / float(inner_rt.size)
                cc_w = float(cw_c) / float(inner_rt.shape[1])
                cc_h = float(ch_c) / float(inner_rt.shape[0])
                cc_asp = max(cw_c, ch_c) / max(min(cw_c, ch_c), 1.0)
                cc_fill = float(area_c) / float(max(cw_c * ch_c, 1))
            else:
                cc_area = cc_w = cc_h = cc_asp = cc_fill = 0.0
        else:
            cc_area = cc_w = cc_h = cc_asp = cc_fill = 0.0

        ring_area = float((rg_w[j, 2:-2, 2:-2] > 0.3).mean())
        p_med_rel = (p_meds[j] - frame_T_med) / frame_T_iqr
        # f4_slice cols: 1=r_p995, 36=ch1_med, 41=eo_frame_sat_frac, 42=eo_frame_max_sat_cc_frac, 43=eo_partner_sat_frac, 44=eo_partner_p99
        eo_fs = float(f4_slice[j, 41])
        eo_fcc = float(f4_slice[j, 42])
        eo_ps = float(f4_slice[j, 43])
        eo_p99 = float(f4_slice[j, 44])
        v4_r9 = float(f4_slice[j, 1])
        v4_c1 = float(f4_slice[j, 36])

        feats[j] = (
            st_t
            + st_w
            + [
                xr, yr, dist_edge, is_sliver,
                seam_3, seam_6, seam_min, t_pk / 255.0, out_in_ratio, jbox_dist,
                cc_area, cc_w, cc_h, cc_asp, cc_fill, ring_area, 1.0 if is_color else 0.0,
                log_n, p_med_rel, p_iqrs[j] / 255.0, frame_T_iqr / 255.0,
                eo_fs, eo_fcc, eo_ps, eo_p99, v4_r9, v4_c1,
            ]
        )

    return tensors, np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def add_track_features_v6(
    F_base: np.ndarray,
    tracks_strict: list[list[int]],
    tracks_wide: list[list[int]],
) -> np.ndarray:
    """Append 7 leak-free LOO track consensus features matching _FEAT_BASE_NAMES -> FEAT_NAMES_V6."""
    n = len(F_base)
    idx_rt4 = _FEAT_BASE_NAMES.index("rt_er4_top16")
    idx_rw4 = _FEAT_BASE_NAMES.index("rw_er4_top16")
    idx_sm = _FEAT_BASE_NAMES.index("seam_drop_min")

    rt4 = F_base[:, idx_rt4]
    rw4 = F_base[:, idx_rw4]
    sm = F_base[:, idx_sm]

    s_rt4, w_rt4 = gm._compute_loo_track_means(rt4, tracks_strict, tracks_wide)
    s_rw4, w_rw4 = gm._compute_loo_track_means(rw4, tracks_strict, tracks_wide)
    s_sm, w_sm = gm._compute_loo_track_means(sm, tracks_strict, tracks_wide)

    trk_len = np.ones(n, dtype=np.float32)
    for grp in tracks_wide:
        if len(grp) > 1:
            L = float(len(grp))
            for i in grp:
                trk_len[i] = max(trk_len[i], L)

    extra = np.stack([s_rt4, w_rt4, s_rw4, w_rw4, s_sm, w_sm, np.log1p(trk_len)], axis=1).astype(np.float32)
    return np.concatenate([F_base, extra], axis=1).astype(np.float32)


def _degrade_wide_frame_to_ironbow_v6(
    im_gray_bgr: np.ndarray,
    polys: list[list[list[float]]],
    pos_local_set: set[int],
    pal_u8: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, int]:
    """Apply realistic COLOR artifacts (4-col vignetting, left-edge strip, jbox, 5% border bleed, 30% isotherm ring) -> LUT -> JPEG q=85."""
    rng = np.random.default_rng(seed)
    h, w = im_gray_bgr.shape[:2]
    fg = im_gray_bgr.max(2) > 12
    t = cv2.cvtColor(im_gray_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if int(fg.sum()) < 20 or len(polys) == 0:
        return im_gray_bgr.copy(), 0

    # 1. Strong 4-column periodic horizontal vignetting ramp + subtle radial shading
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = xx / float(max(w - 1, 1))
    # Left column cooler (~105), right columns yellow (~175-215)
    col_ramp = 90.0 * (xn ** 0.75) - 35.0
    # Plus random smooth gradient shift so hotspot lands in dark or bright cols naturally
    shift = float(rng.uniform(45.0, 85.0)) - float(np.median(t[fg])) + 125.0
    # Boost positives slightly before clipping so white-dot contrast stays faithful on bright yellow!
    t_mod = t + col_ramp + shift

    # Draw panel-canonical artifacts in canonical 96x60 and warp back into frame!
    artifact_delta = np.zeros((h, w), dtype=np.float32)
    src_p = np.array([[0, 0], [CH_W - 1, 0], [CH_W - 1, CH_H - 1], [0, CH_H - 1]], dtype=np.float32)
    # Canonical left-edge reflection strip + bottom-center jbox
    strip = np.zeros((CH_H, CH_W), dtype=np.float32)
    strip_w = int(rng.integers(4, 8))
    strip[2:-2, :strip_w] = float(rng.uniform(25.0, 50.0))
    # Junction box dot at (0.50, 0.93)
    cy_j, cx_j = int(0.92 * CH_H), int(0.50 * CH_W)
    cv2.circle(strip, (cx_j, cy_j), 3, float(rng.uniform(22.0, 42.0)), -1)

    bleed_cnt = 0
    for j, pts in enumerate(polys):
        q = poly_to_quad_aligned(pts)
        Minv = cv2.getPerspectiveTransform(src_p, q)
        p_art = strip.copy()
        # 5% random hard-negative right-border bleed (1-2px spill at x in [0.94, 1.00])
        if j not in pos_local_set and rng.random() < 0.05:
            bleed_cnt += 1
            bw = int(rng.integers(2, 5))
            by = int(rng.integers(8, CH_H - 12))
            bh = int(rng.integers(10, 22))
            p_art[max(0, by - bh // 2) : min(CH_H, by + bh // 2), CH_W - bw :] += float(rng.uniform(75.0, 125.0))
        back = cv2.warpPerspective(p_art, Minv, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        artifact_delta = np.maximum(artifact_delta, back)

    t_syn = t_mod + artifact_delta
    # Ensure genuine positive hotspot peaks stay bright white (>= 245) even in darker Column 1!
    for j in pos_local_set:
        pts = np.round(np.asarray(polys[j], dtype=np.float32)).astype(np.int32)
        pm = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(pm, [pts], 1)
        ys, xs = np.where(pm > 0)
        if len(ys) > 5:
            loc = t[ys, xs] - float(np.median(t[ys, xs]))
            # Amplify genuine thermal anomaly delta to Ironbow peak
            boost = np.maximum(0.0, loc - 18.0) * 1.45
            t_syn[ys, xs] = np.maximum(t_syn[ys, xs], t_mod[ys, xs] + boost)

    t_u8 = np.clip(t_syn, 0.0, 255.0).astype(np.uint8)
    t_u8[~fg] = 0
    bgr_syn = pal_u8[t_u8]

    # On ~30% of positive hotspots, inject realistic desaturated gray center inside white ring!
    for j in pos_local_set:
        if rng.random() >= 0.32:
            continue
        pts = np.round(np.asarray(polys[j], dtype=np.float32)).astype(np.int32)
        pm = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(pm, [pts], 1)
        hot = (pm > 0) & (t_u8 >= 232)
        if int(hot.sum()) >= 6:
            # Find highest peak inside panel and dip a small 1-2px radius desaturated gray core
            ys, xs = np.where(pm > 0)
            pk = int(np.argmax(t_syn[ys, xs]))
            py, px = int(ys[pk]), int(xs[pk])
            # Ring around (px, py) gets bright white; center gets desaturated gray
            cv2.circle(bgr_syn, (px, py), 4, (248, 250, 255), -1)
            cv2.circle(bgr_syn, (px, py), 2, (165, 168, 172), -1)

    bgr_syn[~fg] = 0
    ok, enc = cv2.imencode(".jpg", bgr_syn, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return cv2.imdecode(enc, cv2.IMREAD_COLOR), bleed_cnt


def build_all(refresh: bool = False, workers: int = 8) -> dict[str, Any]:
    feat_path = ART6 / "v6_features.pkl"
    tr_ten_path = ART6 / "v6_tensors_tr.npy"
    te_ten_path = ART6 / "v6_tensors_te.npy"
    val_path = ART6 / "v6_ironbow_val.pkl"
    val_ten_path = ART6 / "v6_ironbow_val_tensors.npy"

    if (
        not refresh
        and feat_path.exists()
        and tr_ten_path.exists()
        and te_ten_path.exists()
        and val_path.exists()
        and val_ten_path.exists()
    ):
        gc.log("Reusing cached V6 tensors, features & Ironbow val benchmark")
        with feat_path.open("rb") as f:
            return pickle.load(f)

    t0 = time.time()
    ds = gc.load_dataset_index()
    with (gc.ART_DIR / "oof_polygons_v1.pkl").open("rb") as f:
        oof_polys = pickle.load(f)
    with (gc.ART_DIR / "test_polygons_v1.pkl").open("rb") as f:
        te_polys = pickle.load(f)
    with (gc.ART_DIR / "features_IR_v1.pkl").open("rb") as f:
        pack_ir = pickle.load(f)
    with (gc.ART_DIR / "flight_graphs_v1.pkl").open("rb") as f:
        graphs = pickle.load(f)
    with (ART4 / "v4_ir_data.pkl").open("rb") as f:
        v4d = pickle.load(f)

    pal = v4d["pal"]
    pal_u8 = np.clip(np.round(pal), 0, 255).astype(np.uint8)
    cube = v4fe.build_palette_cube(pal)
    by_key = {m["key"]: m for m in ds["train_frames"] + ds["test_frames"]}
    g_ir = graphs["IR"]

    F_v4_tr, F_v4_te = v4d["F_tr"], v4d["F_te"]
    col_tr = np.zeros(len(F_v4_tr), dtype=bool)
    col_te = v4d["col_te"].astype(bool)

    for split, keys, slices, polys_d, f4_mat, col_arr, nrows, ten_path in (
        ("tr", pack_ir["tr_keys"], pack_ir["tr_slices"], oof_polys, F_v4_tr, col_tr, len(F_v4_tr), tr_ten_path),
        ("te", pack_ir["te_keys"], pack_ir["te_slices"], te_polys, F_v4_te, col_te, len(F_v4_te), te_ten_path),
    ):
        T_arr = np.empty((nrows, OUT_SZ, OUT_SZ, 4), dtype=np.uint8)
        F_base = np.zeros((nrows, len(_FEAT_BASE_NAMES)), dtype=np.float32)

        def _worker(k: str):
            s, e = slices[k]
            if e == s:
                return np.empty((0, OUT_SZ, OUT_SZ, 4), dtype=np.uint8), np.empty((0, len(_FEAT_BASE_NAMES)), dtype=np.float32)
            im = gc.read_im(by_key[k]["image"])
            is_c = bool(col_arr[s]) if split == "te" else v4fe.is_color_frame(im)
            if split == "tr":
                col_arr[s:e] = is_c
            return _extract_frame_v6(im, polys_d[k], cube, is_c, f4_mat[s:e])

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for k, (Ti, Fi) in zip(keys, pool.map(_worker, keys)):
                s, e = slices[k]
                assert len(Ti) == (e - s), f"Mismatch {k}: {len(Ti)} vs {e-s}"
                if e > s:
                    T_arr[s:e] = Ti
                    F_base[s:e] = Fi

        np.save(ten_path, T_arr)
        if split == "tr":
            F6_tr_base = F_base
        else:
            F6_te_base = F_base
        gc.log(f"[{split}] extracted {nrows} panels, saved {ten_path.name} ({ten_path.stat().st_size / 1e9:.2f} GB)")

    F6_tr = add_track_features_v6(F6_tr_base, g_ir["tr_tracks_strict"], g_ir["tr_tracks_wide"])
    F6_te = add_track_features_v6(F6_te_base, g_ir["te_tracks_strict"], g_ir["te_tracks_wide"])

    # Build Realistic Synthetic Ironbow Wide-Field Benchmark on G02 + G06 + G09 + G12
    # Store original row indices so strict LOGO folds (Fold 2 for G02/G12, Fold 0 for G06/G09) have zero leakage!
    wide_val_groups = {"G02", "G06", "G09", "G12"}
    val_keys = [k for k in pack_ir["tr_keys"] if by_key[k]["group"] in wide_val_groups and pack_ir["tr_slices"][k][1] > pack_ir["tr_slices"][k][0]]
    y_anom = pack_ir["y_anom"].astype(np.int32)
    val_nrows = sum(pack_ir["tr_slices"][k][1] - pack_ir["tr_slices"][k][0] for k in val_keys)
    val_T = np.empty((val_nrows, OUT_SZ, OUT_SZ, 4), dtype=np.uint8)
    val_F_base = np.zeros((val_nrows, len(_FEAT_BASE_NAMES)), dtype=np.float32)
    val_tr_indices = np.zeros(val_nrows, dtype=np.int64)
    val_bleed_flag = np.zeros(val_nrows, dtype=bool)

    val_slices: dict[str, tuple[int, int]] = {}
    cur = 0
    tr_row_to_val: dict[int, int] = {}
    for k in val_keys:
        s, e = pack_ir["tr_slices"][k]
        cnt = e - s
        val_slices[k] = (cur, cur + cnt)
        for j in range(cnt):
            val_tr_indices[cur + j] = s + j
            tr_row_to_val[s + j] = cur + j
        cur += cnt

    # Remap tracks_strict / tracks_wide to val local indices
    def _remap_tracks(trks: list[list[int]]) -> list[list[int]]:
        out_t = []
        for g in trks:
            sub = [tr_row_to_val[i] for i in g if i in tr_row_to_val]
            if len(sub) > 1:
                out_t.append(sub)
        return out_t

    val_trks_s = _remap_tracks(g_ir["tr_tracks_strict"])
    val_trks_w = _remap_tracks(g_ir["tr_tracks_wide"])

    def _val_worker(args_tup):
        fi_v, k = args_tup
        s, e = pack_ir["tr_slices"][k]
        im = gc.read_im(by_key[k]["image"])
        pos_local = {j for j in range(e - s) if y_anom[s + j] == 1}
        im_deg, bcnt = _degrade_wide_frame_to_ironbow_v6(im, oof_polys[k], pos_local, pal_u8, seed=2026 + fi_v)
        Ti, Fi = _extract_frame_v6(im_deg, oof_polys[k], cube, True, F_v4_tr[s:e])
        return Ti, Fi, bcnt

    tot_bleeds = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for k, (Ti, Fi, bcnt) in zip(val_keys, pool.map(_val_worker, enumerate(val_keys))):
            vs, ve = val_slices[k]
            val_T[vs:ve] = Ti
            val_F_base[vs:ve] = Fi
            tot_bleeds += bcnt

    val_F = add_track_features_v6(val_F_base, val_trks_s, val_trks_w)
    np.save(val_ten_path, val_T)
    val_pack = {
        "val_keys": val_keys,
        "val_slices": val_slices,
        "val_tr_indices": val_tr_indices,
        "y_val": y_anom[val_tr_indices],
        "groups_val": pack_ir["row_groups"][val_tr_indices],
        "F6_val": val_F,
        "val_trks_strict": val_trks_s,
        "val_trks_wide": val_trks_w,
        "tot_bleeds": tot_bleeds,
    }
    with val_path.with_suffix(".tmp").open("wb") as f:
        pickle.dump(val_pack, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(val_path.with_suffix(".tmp"), val_path)
    gc.log(f"[ironbow_val] {len(val_keys)} wide frames, {val_nrows} panels ({int(val_pack['y_val'].sum())} pos, {tot_bleeds} injected bleeds), saved {val_ten_path.name}")

    out = {
        "F6_tr": F6_tr,
        "F6_te": F6_te,
        "feat_names": FEAT_NAMES_V6,
        "col_tr": col_tr,
        "col_te": col_te,
    }
    with feat_path.with_suffix(".tmp").open("wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(feat_path.with_suffix(".tmp"), feat_path)

    # Sanity stats
    grp = pack_ir["row_groups"]
    j_rt4 = FEAT_NAMES_V6.index("rt_er4_top16")
    j_rw4 = FEAT_NAMES_V6.index("rw_er4_top16")
    j_sm = FEAT_NAMES_V6.index("seam_drop_min")
    gc.log("\n=== V6 Sanity Stats ===")
    for cname, ci in [("rt_er4_top16", j_rt4), ("rw_er4_top16", j_rw4), ("seam_drop_min", j_sm)]:
        pos_g = {g: round(float(np.median(F6_tr[(grp == g) & (y_anom == 1), ci])), 2) for g in ("G01", "G02", "G03", "G04")}
        neg_99 = round(float(np.percentile(F6_tr[y_anom == 0, ci], 99)), 2)
        val_p50 = round(float(np.median(val_F[val_pack["y_val"] == 1, ci])), 2)
        val_n99 = round(float(np.percentile(val_F[val_pack["y_val"] == 0, ci], 99)), 2)
        te_col95 = round(float(np.percentile(F6_te[col_te, ci], 95)), 2)
        gc.log(f"  {cname:14s}: tr_pos_med={pos_g} tr_neg_p99={neg_99:6.2f} | syn_val_pos={val_p50:6.2f} syn_val_neg99={val_n99:6.2f} | test_COL_p95={te_col95:6.2f}")

    gc.log(f"Step 1 finished cleanly in {time.time() - t0:.1f}s")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    build_all(refresh=args.refresh, workers=args.workers)
