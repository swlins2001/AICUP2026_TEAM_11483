"""V12 Step 2: Build 6-Channel COLOR-Domain Dual-Physics Crops (160x112x6 uint8) + Realistic SynVal-ColorGrad."""
from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pickle
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

CODE_DIR = Path(__file__).resolve().parents[1]
V4_DIR = CODE_DIR / "v4_hotspot"
V7_DIR = CODE_DIR / "v7_hotspot"
V8_DIR = CODE_DIR / "v8_hotspot"
V11_DIR = CODE_DIR / "v11_hotspot"
for _p in (str(CODE_DIR), str(V4_DIR), str(V7_DIR), str(V8_DIR), str(V11_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

import gemini_common as gc
import v7_build_tarc as v7bt
import v8_build_ctx135 as v8b

ART4 = CODE_DIR / "artifacts_v4"
ART8 = CODE_DIR / "artifacts_v8"
ART11 = CODE_DIR / "artifacts_v11"
ART12 = CODE_DIR / "artifacts_v12"
ART12.mkdir(parents=True, exist_ok=True)
SCRATCH_DIR = (Path(__file__).resolve().parents[3] / "產出" / "gemini" / "audit_scratch")

H8, W8 = 160, 112
EXPAND_FACTOR = 1.35
DST_V8 = np.array([[0, 0], [W8 - 1, 0], [W8 - 1, H8 - 1], [0, H8 - 1]], dtype=np.float32)
K5 = np.ones((5, 5), dtype=np.uint8)
K9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

_GX, _GY = np.meshgrid(np.linspace(-1.0, 1.0, W8, dtype=np.float32), np.linspace(-1.0, 1.0, H8, dtype=np.float32))
_PLANE_DESIGN = np.stack([np.ones_like(_GX), _GX, _GY], axis=-1).reshape(-1, 3)
_PLANE_RIDGE = np.diag([1e-3, 1e-2, 1e-2]).astype(np.float32)


def _fit_trimmed_plane(w: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    v = w[valid_mask]
    if v.size < 24:
        return np.full((H8, W8), float(np.median(w)), dtype=np.float32)
    q15, q85 = np.quantile(v, [0.15, 0.85])
    trim = valid_mask & (w >= q15) & (w <= q85)
    if int(trim.sum()) < 16:
        trim = valid_mask
    fm = trim.ravel()
    A = _PLANE_DESIGN[fm]
    coef = np.linalg.solve(A.T @ A + _PLANE_RIDGE, A.T @ w.ravel()[fm])
    return (_PLANE_DESIGN @ coef).reshape(H8, W8).astype(np.float32)


def _compute_frame_aux_maps(
    im_bgr: np.ndarray,
    T_raw: np.ndarray,
    fg: np.ndarray,
    is_color: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute pre-saturation High-Pass Dot Map [0..255] & R8 Overexposure Dip Map [0..255]."""
    fg_f = fg.astype(np.float32)
    if is_color:
        B = im_bgr[:, :, 0].astype(np.float32)
        G = im_bgr[:, :, 1].astype(np.float32)
        b_hp = B - cv2.GaussianBlur(B, (15, 15), 4.0)
        g_hp = G - cv2.GaussianBlur(G, (15, 15), 4.0)
        hp = np.maximum(b_hp, g_hp) * fg_f
        dil9 = cv2.dilate(T_raw, K9)
        dip = np.where((dil9 >= 210.0) & (fg > 0), np.clip(dil9 - T_raw, 0.0, 120.0), 0.0)
    else:
        gray = (0.299 * im_bgr[:, :, 2] + 0.587 * im_bgr[:, :, 1] + 0.114 * im_bgr[:, :, 0]).astype(np.float32)
        hp = (gray - cv2.GaussianBlur(gray, (15, 15), 4.0)) * fg_f
        dip = np.zeros_like(T_raw, dtype=np.float32)

    hp_u8 = np.clip(np.round(hp / 160.0 * 255.0), 0.0, 255.0).astype(np.float32)
    dip_u8 = np.clip(np.round(dip / 120.0 * 255.0), 0.0, 255.0).astype(np.float32)
    return hp_u8, dip_u8


def extract_c6_split(
    keys: list[str],
    slices: dict[str, tuple[int, int]],
    polys_dict: dict[str, list[list[list[float]]]],
    by_key: dict[str, dict[str, Any]],
    t_rep_arr: np.ndarray,
    precomp_list: list[dict[str, Any]],
    v8_arr: np.ndarray,
    is_color_flags: np.ndarray,
    t_tbl: np.ndarray,
    out_npy_path: Path,
    tag: str,
) -> dict[str, np.ndarray]:
    N = len(v8_arr)
    c6 = np.lib.format.open_memmap(str(out_npy_path), mode="w+", dtype=np.uint8, shape=(N, H8, W8, 6))

    bg_hp_max = np.zeros(N, dtype=np.float32)
    b_excess = np.zeros(N, dtype=np.float32)
    r8_dip_max = np.zeros(N, dtype=np.float32)
    pl_out_diff = np.zeros(N, dtype=np.float32)
    mono_med_diff = np.zeros(N, dtype=np.float32)

    t0 = time.time()
    for fi, k in enumerate(keys):
        s, e = slices[k]
        if e <= s:
            continue
        is_c = bool(is_color_flags[fi])
        im = gc.read_im(by_key[k]["image"])
        T_rep = t_rep_arr[fi].astype(np.float32)
        if is_c:
            T_raw = v7bt.to_tarc_map(im, t_tbl)
            B_f = im[:, :, 0].astype(np.float32)
        else:
            T_raw = T_rep
            B_f = T_rep

        pc = precomp_list[fi]
        fg = pc["fg"]
        fg_f = fg.astype(np.float32)
        hp_map, dip_map = _compute_frame_aux_maps(im, T_raw, fg, is_color=is_c)

        # Panel raw median for Comp07 whole-panel excess diagnostic
        frame_meds = np.zeros(e - s, dtype=np.float32)
        polys = polys_dict[k]
        for pe in pc["polys"]:
            j = pe["idx"]
            y0, y1, x0, x1 = pe["bbox"]
            vals = T_raw[y0:y1, x0:x1][pe["m"]]
            frame_meds[j] = float(np.median(vals)) if vals.size else 0.0
        fmed = float(np.median(frame_meds)) if len(frame_meds) else 0.0
        mono_med_diff[s:e] = frame_meds - fmed

        for j, pts in enumerate(polys):
            gi = s + j
            arr_pts = np.asarray(pts, dtype=np.float32)
            box = v8b._oriented_box(arr_pts)
            c = box.mean(axis=0)
            box_exp = (c + EXPAND_FACTOR * (box - c)).astype(np.float32)
            M = cv2.getPerspectiveTransform(box_exp, DST_V8)
            area = max(float(cv2.contourArea(arr_pts)), 1.0)
            flag = cv2.INTER_AREA if area > 118 * 82 else cv2.INTER_LINEAR

            w_tr = cv2.warpPerspective(T_rep, M, (W8, H8), flags=flag, borderMode=cv2.BORDER_REPLICATE)
            w_fg = cv2.warpPerspective(fg_f, M, (W8, H8), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0) > 0.60
            w_hp = cv2.warpPerspective(hp_map, M, (W8, H8), flags=flag, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            w_dp = cv2.warpPerspective(dip_map, M, (W8, H8), flags=flag, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

            v8_frame = v8_arr[gi]
            ch2 = v8_frame[:, :, 1]
            ch5 = v8_frame[:, :, 2]

            msk_in = (ch5 > 127)
            if int(msk_in.sum()) < 24:
                msk_in = np.ones((H8, W8), dtype=bool)
            msk_er = (cv2.erode(msk_in.astype(np.uint8), K5, iterations=1) > 0)
            if int(msk_er.sum()) < 16:
                msk_er = msk_in

            vm = msk_in & w_fg
            if int(vm.sum()) < 16:
                vm = msk_in
            pl = _fit_trimmed_plane(w_tr, vm)
            res = (w_tr - pl) * w_fg.astype(np.float32)

            ch0_u8 = np.clip(np.round(w_tr * w_fg.astype(np.float32)), 0.0, 255.0).astype(np.uint8)
            ch1_u8 = np.clip(np.round((res + 40.0) / 140.0 * 255.0), 0.0, 255.0).astype(np.uint8)
            ch3_u8 = np.clip(np.round(w_hp), 0.0, 255.0).astype(np.uint8)
            ch4_u8 = np.clip(np.round(w_dp), 0.0, 255.0).astype(np.uint8)

            c6[gi, :, :, 0] = ch0_u8
            c6[gi, :, :, 1] = ch1_u8
            c6[gi, :, :, 2] = ch2
            c6[gi, :, :, 3] = ch3_u8
            c6[gi, :, :, 4] = ch4_u8
            c6[gi, :, :, 5] = ch5

            # Diagnostics
            bg_hp_max[gi] = float(w_hp[msk_er].max()) / 255.0 * 160.0
            r8_dip_max[gi] = float(w_dp[msk_in].max()) / 255.0 * 120.0
            out_m = (~msk_in) & w_fg
            if int(out_m.sum()) > 10:
                pl_out_diff[gi] = float(w_tr[msk_er].max()) - float(w_tr[out_m].max())
            w_bf = cv2.warpPerspective(B_f, M, (W8, H8), flags=flag, borderMode=cv2.BORDER_REPLICATE)
            b_excess[gi] = float(w_bf[msk_er].max() - np.median(w_bf[msk_er]))

        if (fi + 1) % 250 == 0 or (fi + 1) == len(keys):
            gc.log(f"  [{tag}] {fi+1}/{len(keys)} frames ({time.time()-t0:.1f}s)")

    c6.flush()
    del c6
    return {
        "bg_hp_max": bg_hp_max,
        "b_excess": b_excess,
        "r8_dip_max": r8_dip_max,
        "pl_out_diff": pl_out_diff,
        "mono_med_diff": mono_med_diff,
    }


def _recompute_ch1_and_fit(ch0: np.ndarray, ch5: np.ndarray) -> np.ndarray:
    msk = ch5 > 127
    if int(msk.sum()) < 24:
        msk = ch0 > 5
    pl = _fit_trimmed_plane(ch0, msk)
    res = np.where(ch0 > 3.0, ch0 - pl, 0.0)
    return np.clip(np.round((res + 40.0) / 140.0 * 255.0), 0.0, 255.0).astype(np.uint8)


def paste_synth_anomaly(
    c6_sample: np.ndarray,
    kind: str,
    rng: np.random.Generator,
    gt_bank: list[dict[str, Any]],
    inside: bool = True,
) -> np.ndarray:
    """Synthesize COLOR-domain anomalies (real_gt, white_dot, r8_ring, hot_cell) consistently across Ch0..Ch4."""
    out = c6_sample.copy()
    ch0 = out[:, :, 0].astype(np.float32)
    ch2 = out[:, :, 2].astype(np.float32)
    ch3 = out[:, :, 3].astype(np.float32)
    ch4 = out[:, :, 4].astype(np.float32)
    ch5 = out[:, :, 5]
    fg = ch0 > 5.0
    in_m = (ch5 > 127) & fg
    out_m = (ch5 < 128) & fg

    # Target mask eroded 2px when inside, or strictly outside 2-10px band when bleed negative
    if inside:
        cand_m = (cv2.erode(in_m.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0)
        if int(cand_m.sum()) < 20:
            cand_m = in_m
    else:
        dil = cv2.dilate((ch5 > 127).astype(np.uint8), np.ones((15, 15), np.uint8), iterations=1) > 0
        near_in = cv2.dilate((ch5 > 127).astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
        cand_m = dil & (~near_in) & fg
        if int(cand_m.sum()) < 10:
            cand_m = out_m
    ys, xs = np.where(cand_m)
    if len(ys) == 0:
        return out

    # Base COLOR-like background shift (dark purple T=70 to bright yellow T=230)
    if kind in ("synth_dot", "synth_r8", "synth_cell") and inside:
        tgt_bg = float(rng.uniform(70.0, 228.0))
        cur_med = float(np.median(ch0[in_m])) if int(in_m.sum()) > 10 else 150.0
        # Add realistic smooth 2D gradient so background isn't artificially flat!
        sl_x = float(rng.uniform(-35.0, 35.0))
        sl_y = float(rng.uniform(-45.0, 45.0))
        ramp = sl_x * _GX + sl_y * _GY
        shift = (tgt_bg - cur_med) + ramp
        ch0 = np.where(fg, np.clip(ch0 + shift, 20.0, 245.0), 0.0)
        ch2 = np.where(fg, np.clip(ch2 + 0.5 * ramp, 0.0, 250.0), 0.0)

    yy, xx = np.mgrid[0:H8, 0:W8].astype(np.float32)

    if kind == "real_gt":
        entry = gt_bank[int(rng.integers(0, len(gt_bank)))]
        dT = cv2.resize(entry["delta_T"].astype(np.float32), (W8, H8), interpolation=cv2.INTER_LINEAR)
        if rng.random() < 0.5:
            dT = dT[:, ::-1]
        if rng.random() < 0.5:
            dT = dT[::-1, :]
        gain = float(rng.uniform(0.70, 1.35))
        d_use = dT * gain * (in_m.astype(np.float32) if inside else out_m.astype(np.float32))
        ch0 = np.clip(ch0 + d_use, 0.0, 255.0)
        ch2 = np.clip(ch2 + d_use * 2.1, 0.0, 255.0)
        hp_d = np.maximum(d_use - cv2.GaussianBlur(d_use, (15, 15), 4.0), 0.0)
        ch3 = np.clip(np.maximum(ch3, hp_d / 160.0 * 255.0 * 1.4), 0.0, 255.0)

    elif kind == "synth_dot":
        n_dots = int(rng.choice([1, 1, 1, 2, 3]))
        for _ in range(n_dots):
            pi = int(rng.integers(0, len(ys)))
            cy, cx = float(ys[pi]), float(xs[pi])
            sig_r = float(rng.uniform(2.2, 5.2))
            amp_T = float(rng.uniform(55.0, 135.0))
            blob = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * sig_r * sig_r))
            blob *= (fg.astype(np.float32))
            ch0 = np.clip(ch0 + amp_T * blob, 0.0, 255.0)
            ch2 = np.clip(ch2 + amp_T * 2.0 * blob, 0.0, 255.0)
            # Pre-saturation high-pass white dot! Always pops brightly in Ch3 even if Ch0 hits 255!
            amp_hp = float(rng.uniform(65.0, 155.0))
            ch3 = np.clip(np.maximum(ch3, (amp_hp / 160.0 * 255.0) * blob), 0.0, 255.0)

    elif kind == "synth_r8":
        pi = int(rng.integers(0, len(ys)))
        cy, cx = float(ys[pi]), float(xs[pi])
        rad = float(rng.uniform(4.5, 9.5))
        dist = np.hypot(yy - cy, xx - cx)
        halo = np.exp(-((dist / (rad * 1.25)) ** 2))
        dip = np.exp(-((dist / (rad * 0.55)) ** 2)) * float(rng.uniform(45.0, 115.0))
        ch0 = np.clip(ch0 + 140.0 * halo * fg.astype(np.float32), 0.0, 255.0)
        ch2 = np.clip(ch2 + 180.0 * halo * fg.astype(np.float32), 0.0, 255.0)
        # Sharp halo in Ch3 & clear dark core dip in Ch4!
        ch3 = np.clip(np.maximum(ch3, 190.0 * halo * fg.astype(np.float32)), 0.0, 255.0)
        ch4 = np.clip(np.maximum(ch4, (dip / 120.0 * 255.0) * fg.astype(np.float32)), 0.0, 255.0)

    elif kind == "synth_cell":
        pi = int(rng.integers(0, len(ys)))
        cy, cx = float(ys[pi]), float(xs[pi])
        hh = float(rng.uniform(9.0, 24.0))
        ww = float(rng.uniform(8.0, 20.0))
        cell = np.exp(-(((yy - cy) / hh) ** 4 + ((xx - cx) / ww) ** 4))
        amp_T = float(rng.uniform(45.0, 110.0))
        cell_m = cell * (in_m.astype(np.float32) if inside else out_m.astype(np.float32))
        ch0 = np.clip(ch0 + amp_T * cell_m, 0.0, 255.0)
        ch2 = np.clip(ch2 + amp_T * 1.9 * cell_m, 0.0, 255.0)
        hp_c = np.maximum(amp_T * cell_m - cv2.GaussianBlur(amp_T * cell_m, (15, 15), 4.0), 0.0)
        ch3 = np.clip(np.maximum(ch3, hp_c / 160.0 * 255.0 * 1.3), 0.0, 255.0)

    out[:, :, 0] = np.clip(np.round(ch0), 0, 255).astype(np.uint8)
    out[:, :, 1] = _recompute_ch1_and_fit(ch0, ch5)
    out[:, :, 2] = np.clip(np.round(ch2), 0, 255).astype(np.uint8)
    out[:, :, 3] = np.clip(np.round(ch3), 0, 255).astype(np.uint8)
    out[:, :, 4] = np.clip(np.round(ch4), 0, 255).astype(np.uint8)
    return out


def make_smooth_grad_yellow_neg(c6_sample: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Push normal panel up to saturated smooth yellow/orange/gradient with ZERO localized hotspot spikes."""
    out = c6_sample.copy()
    ch0 = out[:, :, 0].astype(np.float32)
    ch2 = out[:, :, 2].astype(np.float32)
    fg = ch0 > 5.0
    tgt = float(rng.uniform(175.0, 246.0))
    cur = float(np.median(ch0[fg])) if int(fg.sum()) > 10 else 150.0
    rx = float(rng.uniform(-55.0, 55.0))
    ry = float(rng.uniform(-65.0, 65.0))
    # Smooth radial glow
    cx, cy = float(rng.uniform(-0.8, 0.8)), float(rng.uniform(-0.8, 0.8))
    rad = float(rng.uniform(20.0, 55.0)) * np.exp(-((_GX - cx) ** 2 + (_GY - cy) ** 2) / float(rng.uniform(0.6, 1.5)))
    ramp = rx * _GX + ry * _GY + rad
    ch0_n = np.where(fg, np.clip(ch0 + (tgt - cur) + ramp, 25.0, 252.0), 0.0)
    out[:, :, 0] = np.clip(np.round(ch0_n), 0, 255).astype(np.uint8)
    out[:, :, 1] = _recompute_ch1_and_fit(ch0_n, out[:, :, 5])
    out[:, :, 2] = np.clip(np.round(np.where(fg, ch2 + 0.65 * ramp + float(rng.uniform(-10.0, 35.0)), 0.0)), 0, 255).astype(np.uint8)
    out[:, :, 3] = np.clip(out[:, :, 3].astype(np.float32) * float(rng.uniform(0.3, 0.9)), 0, 45).astype(np.uint8)
    out[:, :, 4] = 0
    return out


def build_synval_colorgrad(
    c6_tr_path: Path,
    val_tr_indices: np.ndarray,
    y_val: np.ndarray,
    groups_val: np.ndarray,
    gt_bank: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build 4,500 deterministic realistic COLOR-domain validation crops from G02/G06/G09/G12."""
    c6_tr = np.load(str(c6_tr_path), mmap_mode="r")
    rng = np.random.default_rng(202612)

    pos_pool = np.where(y_val == 1)[0]
    neg_pool = np.where(y_val == 0)[0]
    n_tot = 4500
    sv_arr = np.lib.format.open_memmap(str(ART12 / "v12_c6_synval.npy"), mode="w+", dtype=np.uint8, shape=(n_tot, H8, W8, 6))
    sv_y = np.zeros(n_tot, dtype=np.int32)
    sv_sub = np.empty(n_tot, dtype=object)
    sv_grp = np.empty(n_tot, dtype=object)

    ptr = 0
    # 1. All 190 real G02 positives
    for vi in pos_pool:
        gi = int(val_tr_indices[vi])
        sv_arr[ptr] = c6_tr[gi]
        sv_y[ptr] = 1
        sv_sub[ptr] = "real_gt"
        sv_grp[ptr] = str(groups_val[vi])
        ptr += 1

    # 2. 550 synth_dot positives (on dark purple to bright yellow)
    picks = rng.choice(neg_pool, 550, replace=False)
    for vi in picks:
        gi = int(val_tr_indices[vi])
        sv_arr[ptr] = paste_synth_anomaly(c6_tr[gi], "synth_dot", rng, gt_bank, inside=True)
        sv_y[ptr] = 1; sv_sub[ptr] = "synth_dot"; sv_grp[ptr] = str(groups_val[vi]); ptr += 1

    # 3. 550 synth_r8 rings
    picks = rng.choice(neg_pool, 550, replace=False)
    for vi in picks:
        gi = int(val_tr_indices[vi])
        sv_arr[ptr] = paste_synth_anomaly(c6_tr[gi], "synth_r8", rng, gt_bank, inside=True)
        sv_y[ptr] = 1; sv_sub[ptr] = "synth_r8"; sv_grp[ptr] = str(groups_val[vi]); ptr += 1

    # 4. 360 synth_cell
    picks = rng.choice(neg_pool, 360, replace=False)
    for vi in picks:
        gi = int(val_tr_indices[vi])
        sv_arr[ptr] = paste_synth_anomaly(c6_tr[gi], "synth_cell", rng, gt_bank, inside=True)
        sv_y[ptr] = 1; sv_sub[ptr] = "synth_cell"; sv_grp[ptr] = str(groups_val[vi]); ptr += 1

    # 5. 1,850 smooth gradient + saturated yellow negatives
    picks = rng.choice(neg_pool, 1850, replace=False)
    for vi in picks:
        gi = int(val_tr_indices[vi])
        sv_arr[ptr] = make_smooth_grad_yellow_neg(c6_tr[gi], rng)
        sv_y[ptr] = 0; sv_sub[ptr] = "neg_grad_yellow"; sv_grp[ptr] = str(groups_val[vi]); ptr += 1

    # 6. 700 hard adjacent bleed negatives (dot or R8 outside Ch5!)
    picks = rng.choice(neg_pool, 700, replace=False)
    for k_i, vi in enumerate(picks):
        gi = int(val_tr_indices[vi])
        kd = "synth_r8" if (k_i % 2 == 0) else "synth_dot"
        sv_arr[ptr] = paste_synth_anomaly(c6_tr[gi], kd, rng, gt_bank, inside=False)
        sv_y[ptr] = 0; sv_sub[ptr] = "neg_bleed"; sv_grp[ptr] = str(groups_val[vi]); ptr += 1

    # 7. Remaining 300 clean wide negatives
    rem = n_tot - ptr
    picks = rng.choice(neg_pool, rem, replace=False)
    for vi in picks:
        gi = int(val_tr_indices[vi])
        sv_arr[ptr] = c6_tr[gi]
        sv_y[ptr] = 0; sv_sub[ptr] = "neg_clean"; sv_grp[ptr] = str(groups_val[vi]); ptr += 1

    assert ptr == n_tot
    sv_arr.flush()
    del sv_arr
    return {"synval_y": sv_y, "synval_sub": sv_sub, "synval_grp": sv_grp}


def render_sanity_image(meta: dict[str, Any]) -> Path:
    c6_te = np.load(str(ART12 / "v12_c6_te.npy"), mmap_mode="r")
    c6_sv = np.load(str(ART12 / "v12_c6_synval.npy"), mmap_mode="r")
    with (ART11 / "v11_frame_index.pkl").open("rb") as f:
        idx = pickle.load(f)
    te_slices = idx["te_slices"]

    def _gi(nm: str, j: int) -> int:
        return te_slices["test/IR/image/" + nm][0] + j

    picks = [
        ("REAL R8 160:49", c6_te[_gi("test_160.jpg", 49)]),
        ("REAL PURP 603:76", c6_te[_gi("test_603.jpg", 76)]),
        ("REAL DOT 044:59", c6_te[_gi("test_044.jpg", 59)]),
        ("REAL RING 096:1", c6_te[_gi("test_096.jpg", 1)]),
        ("FP SMTH 295:37", c6_te[_gi("test_295.jpg", 37)]),
        ("FP SMTH 501:44", c6_te[_gi("test_501.jpg", 44)]),
        ("SV R8 POS", c6_sv[int(np.where(meta["synval_sub"] == "synth_r8")[0][0])]),
        ("SV BLEED NEG", c6_sv[int(np.where(meta["synval_sub"] == "neg_bleed")[0][0])]),
    ]
    ch_names = ["Ch0_Trep", "Ch1_PlaneDet", "Ch2_LocRes", "Ch3_PreSatHP", "Ch4_R8Dip", "Ch5_Mask"]
    rows = []
    for title, arr in picks:
        cols = []
        for c in range(6):
            u8 = arr[:, :, c]
            vis = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO) if c < 5 else cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)
            vis = cv2.resize(vis, (130, 185), interpolation=cv2.INTER_NEAREST)
            lbl = title if c == 0 else ch_names[c]
            cv2.putText(vis, lbl, (3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1)
            cols.append(vis)
        rows.append(np.hstack(cols))
    out_p = SCRATCH_DIR / "v12_step2_6ch_sanity.jpg"
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".jpg", np.vstack(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 90])[1].tofile(str(out_p))
    return out_p


def main(refresh: bool = False) -> None:
    t0 = time.time()
    meta_p = ART12 / "v12_c6_meta.pkl"
    if not refresh and meta_p.exists() and (ART12 / "v12_c6_tr.npy").exists() and (ART12 / "v12_c6_te.npy").exists() and (ART12 / "v12_c6_synval.npy").exists():
        gc.log("[Step 2] Reusing existing artifacts_v12/v12_c6_*.npy")
        return

    ds = gc.load_dataset_index()
    with (ART11 / "v11_frame_index.pkl").open("rb") as f:
        idx = pickle.load(f)
    with (ART11 / "v11_real_gt_bank.pkl").open("rb") as f:
        gt_bank = pickle.load(f)
    with (gc.ART_DIR / "oof_polygons_v1.pkl").open("rb") as f:
        oof_polys = pickle.load(f)
    with (gc.ART_DIR / "test_polygons_v1.pkl").open("rb") as f:
        te_polys = pickle.load(f)

    tr_t_rep = np.load(ART11 / "tr_t_rep_512x640.npy", mmap_mode="r")
    te_t_rep = np.load(ART11 / "te_t_rep_512x640.npy", mmap_mode="r")
    v8_tr = np.load(ART8 / "v8_ctx135_tr.npy", mmap_mode="r")
    v8_te = np.load(ART8 / "v8_ctx135_te.npy", mmap_mode="r")

    by_key = {m["key"]: m for m in ds["train_frames"] + ds["test_frames"]}
    tr_keys, te_keys = idx["tr_keys"], idx["te_keys"]
    tr_slices, te_slices = idx["tr_slices"], idx["te_slices"]
    tr_is_color = np.zeros(len(tr_keys), dtype=bool)
    te_is_color = idx["te_is_color"].astype(bool)

    gc.log("[Step 2.1] Extracting 6-channel Train IR crops (26,617 x 160x112x6)...")
    tr_diag = extract_c6_split(
        tr_keys, tr_slices, oof_polys, by_key, tr_t_rep, idx["tr_precomp"],
        v8_tr, tr_is_color, idx["t_tbl"], ART12 / "v12_c6_tr.npy", "TRAIN",
    )
    gc.log("[Step 2.2] Extracting 6-channel Test IR crops (26,733 x 160x112x6)...")
    te_diag = extract_c6_split(
        te_keys, te_slices, te_polys, by_key, te_t_rep, idx["te_precomp"],
        v8_te, te_is_color, idx["t_tbl"], ART12 / "v12_c6_te.npy", "TEST",
    )
    gc.log("[Step 2.3] Building realistic SynVal-ColorGrad (4,500 x 160x112x6)...")
    sv_meta = build_synval_colorgrad(ART12 / "v12_c6_tr.npy", idx["val_tr_indices"], idx["y_val"], idx["groups_val"], gt_bank)

    meta = {
        "tr_diag": tr_diag,
        "te_diag": te_diag,
        "y_anom": idx["y_anom"],
        "row_groups": idx["row_groups"],
        "col_te": idx["col_te"],
        "tr_keys": tr_keys,
        "te_keys": te_keys,
        "tr_slices": tr_slices,
        "te_slices": te_slices,
        **sv_meta,
    }
    with meta_p.with_suffix(".tmp").open("wb") as f:
        pickle.dump(meta, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(meta_p.with_suffix(".tmp"), meta_p)

    sanity_p = render_sanity_image(meta)
    gc.log(f"[Step 2 DONE in {time.time()-t0:.1f}s] Saved v12_c6_{{tr,te,synval}}.npy | Sanity -> {sanity_p}")


if __name__ == "__main__":
    main()
