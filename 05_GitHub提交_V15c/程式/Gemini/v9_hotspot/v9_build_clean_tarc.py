"""V9 Step A1: Brightness-Aware Clean Rings + Brightness-Matched 128x80 & 160x112 1.35x Tensors."""
from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCH_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache", "torch"))

import argparse
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sklearn.metrics import average_precision_score

CODE_DIR = Path(__file__).resolve().parents[1]
V4_DIR = CODE_DIR / "v4_hotspot"
V6_DIR = CODE_DIR / "v6_hotspot"
V7_DIR = CODE_DIR / "v7_hotspot"
V8_DIR = CODE_DIR / "v8_hotspot"
for _p in (str(CODE_DIR), str(V4_DIR), str(V6_DIR), str(V7_DIR), str(V8_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

import gemini_common as gc
import v4_features as v4fe
import v6_build_rpure as v6rp
import v7_build_tarc as v7bt
import v8_build_ctx135 as v8b

ART4 = CODE_DIR / "artifacts_v4"
ART7 = CODE_DIR / "artifacts_v7"
ART8 = CODE_DIR / "artifacts_v8"
ART9 = CODE_DIR / "artifacts_v9"
ART9.mkdir(parents=True, exist_ok=True)
SCRATCH_DIR = (Path(__file__).resolve().parents[3] / "產出" / "gemini" / "audit_scratch")

H4, W4 = v4fe.H4, v4fe.W4  # 128, 80
Q_LO, Q_HI = v4fe.Q_LO, v4fe.Q_HI
H8, W8 = v8b.H8, v8b.W8      # 160, 112
C_LO, C_HI = v8b.C_LO, v8b.C_HI  # -3.0, 12.0
DST_V4 = v7bt.DST_V4
DST_V8 = v8b.DST_V8
ELLIPSE_17 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
K3 = np.ones((3, 3), dtype=np.uint8)
K5 = np.ones((5, 5), dtype=np.uint8)


def extract_clean_dual_frame(
    T_map: np.ndarray,
    gray_map: np.ndarray,
    fg_f: np.ndarray,
    polys: list[list[list[float]]],
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Extract BOTH clean 128x80 T_arc AND brightness-matched 160x112 1.35x tensors using brightness-aware rings."""
    n = len(polys)
    if n == 0:
        return (
            np.empty((0, H4, W4, 3), dtype=np.uint8),
            np.empty((0, H8, W8, 3), dtype=np.uint8),
            {
                "g_med": np.empty(0, np.float32),
                "dip_max": np.empty(0, np.float32),
                "dip_cnt": np.empty(0, np.int32),
                "ring_v7": np.empty(0, bool),
                "ring_v8": np.empty(0, bool),
                "ring_v9": np.empty(0, bool),
                "r_pk_top16": np.empty(0, np.float32),
            },
        )

    w4_raw = np.empty((n, H4, W4), dtype=np.float32)
    w4_rep = np.empty((n, H4, W4), dtype=np.float32)
    w8_raw = np.empty((n, H8, W8), dtype=np.float32)
    w8_rep = np.empty((n, H8, W8), dtype=np.float32)
    planes8 = np.empty((n, H8, W8), dtype=np.float32)
    masks8 = np.zeros((n, H8, W8), dtype=np.uint8)
    fg_w8 = np.zeros((n, H8, W8), dtype=bool)
    vms8 = np.zeros((n, H8, W8), dtype=bool)
    meds8 = np.zeros(n, dtype=np.float32)
    iqrs8 = np.zeros(n, dtype=np.float32)

    g_med = np.zeros(n, dtype=np.float32)
    dip_max = np.zeros(n, dtype=np.float32)
    dip_cnt = np.zeros(n, dtype=np.int32)
    ring_v7 = np.zeros(n, dtype=bool)
    ring_v8 = np.zeros(n, dtype=bool)
    ring_v9 = np.zeros(n, dtype=bool)

    cxs = np.zeros(n, dtype=np.float32)
    cys = np.zeros(n, dtype=np.float32)

    for j, pts in enumerate(polys):
        arr_pts = np.asarray(pts, dtype=np.float32)
        cxs[j] = float(arr_pts[:, 0].mean())
        cys[j] = float(arr_pts[:, 1].mean())
        box = v8b._oriented_box(arr_pts)
        c = box.mean(axis=0)
        area = max(float(cv2.contourArea(arr_pts)), 1.0)

        # --- 1) 128x80 warp (shrink=0.94, exact V7 geometry) ---
        box4 = (c + 0.94 * (box - c)).astype(np.float32)
        M4 = cv2.getPerspectiveTransform(box4, DST_V4)
        w4 = cv2.warpPerspective(T_map, M4, (W4, H4), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        gp4 = cv2.warpPerspective(gray_map, M4, (W4, H4), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        w4_raw[j] = w4

        w_cl4 = cv2.morphologyEx(w4, cv2.MORPH_CLOSE, ELLIPSE_17, borderType=cv2.BORDER_REPLICATE)
        dv_in4 = np.where(w_cl4 >= 232.0, w_cl4 - w4, 0.0)[6:-6, 6:-6]
        dm = float(dv_in4.max())
        dc = int((dv_in4 >= 18.0).sum())
        is_v7_ring = (dm >= 28.0) and (dc >= 35)
        ring_v7[j] = is_v7_ring

        # --- 2) 160x112 1.35x warp ---
        box_exp = (c + v8b.EXPAND_FACTOR * (box - c)).astype(np.float32)
        M8 = cv2.getPerspectiveTransform(box_exp, DST_V8)
        flag8 = cv2.INTER_AREA if area > 118 * 82 else cv2.INTER_LINEAR
        w8 = cv2.warpPerspective(T_map, M8, (W8, H8), flags=flag8, borderMode=cv2.BORDER_REPLICATE)
        fw8 = cv2.warpPerspective(fg_f, M8, (W8, H8), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0) > 0.60
        if int(fw8.sum()) < 48:
            fw8[:] = True
        w8_raw[j] = w8
        fg_w8[j] = fw8

        ap_s = (c + 0.94 * (arr_pts - c)).astype(np.float32)
        pts_sh = cv2.perspectiveTransform(ap_s.reshape(1, -1, 2), M8)[0]
        mj8 = np.zeros((H8, W8), dtype=np.uint8)
        cv2.fillPoly(mj8, [np.round(pts_sh).astype(np.int32)], 1)
        if int(mj8.sum()) < 24:
            cv2.fillPoly(mj8, [np.round(cv2.perspectiveTransform(box4.reshape(1, -1, 2), M8)[0]).astype(np.int32)], 1)
        masks8[j] = mj8

        vm8 = (mj8 > 0) & fw8
        if int(vm8.sum()) < 24:
            vm8 = mj8 > 0
        vms8[j] = vm8

        meds8[j] = float(np.median(w8[vm8]))
        g_m = float(np.median(gp4))
        g_med[j] = g_m

        pl8 = v8b._fit_trimmed_plane_135(w8, vm8)
        planes8[j] = pl8
        dt8 = w8 - pl8
        q1, q3 = np.quantile(dt8[vm8], [0.25, 0.75])
        iqrs8[j] = float(q3 - q1)

        # Edge-safe closing dip inside m_er2
        mj_full = np.zeros((H8, W8), dtype=np.uint8)
        cv2.fillPoly(mj_full, [np.round(cv2.perspectiveTransform(arr_pts.reshape(1, -1, 2), M8)[0]).astype(np.int32)], 1)
        m_er2 = (cv2.erode(mj_full, K5) > 0) & fw8
        if int(m_er2.sum()) < 16:
            m_er2 = vm8

        w_zero_out = np.where(m_er2, w8, 0.0).astype(np.float32)
        w_cl_in = cv2.morphologyEx(w_zero_out, cv2.MORPH_CLOSE, ELLIPSE_17, borderType=cv2.BORDER_CONSTANT)
        dv_edge = np.where(m_er2 & (w_cl_in >= 238.0), w_cl_in - w8, 0.0)
        dm_e = float(dv_edge.max())
        dc_e = int((dv_edge >= 22.0).sum())
        is_v8_edge = (dm_e >= 32.0) and (dc_e >= 30)
        ring_v8[j] = is_v7_ring or is_v8_edge

        # Brightness-Aware Strict Ring Detector (eliminates fake dm=29..33 smooth bright-yellow rings!)
        dm_thr = 42.0 if g_m >= 215.0 else (36.0 if g_m >= 195.0 else 30.0)
        is_r9 = ((dm >= dm_thr) and (dc >= 35)) or ((dm_e >= max(dm_thr, 42.0)) and (dc_e >= 30))
        ring_v9[j] = is_r9
        dip_max[j] = max(dm, dm_e)
        dip_cnt[j] = max(dc, dc_e)

        if is_r9:
            # Repair cleanly on 128x80
            mj4 = np.zeros((H4, W4), dtype=np.uint8)
            cv2.fillPoly(mj4, [np.round(cv2.perspectiveTransform(arr_pts.reshape(1, -1, 2), M4)[0]).astype(np.int32)], 1)
            m_er4 = cv2.erode(mj4, K3) > 0
            if int(m_er4.sum()) < 16:
                m_er4 = np.ones((H4, W4), dtype=bool)
            rm4 = np.zeros((H4, W4), dtype=bool)
            rm4[5:-5, 5:-5] = (w_cl4[5:-5, 5:-5] >= 232.0) & ((w_cl4[5:-5, 5:-5] - w4[5:-5, 5:-5]) >= 15.0)
            rm4 |= m_er4 & (w_cl4 >= 236.0) & ((w_cl4 - w4) >= 20.0)
            rm4_dil = (cv2.dilate(rm4.astype(np.uint8), K5) > 0) & m_er4
            w4_rep[j] = np.where(rm4_dil, np.maximum(w4, 275.0), w4)

            # Repair cleanly on 160x112 strictly inside m_er2
            rep8 = (dv_edge >= 18.0) | (m_er2 & (w_cl_in >= 232.0) & ((w_cl_in - w8) >= 15.0))
            if not np.any(rep8):
                rep8 = m_er2 & (w_cl_in >= 225.0) & ((w_cl_in - w8) >= 12.0)
            rep8_dil = (cv2.dilate(rep8.astype(np.uint8), K3) > 0) & m_er2
            w8_rep[j] = np.where(rep8_dil, np.maximum(w8, 275.0), w8)
        else:
            w4_rep[j] = w4
            w8_rep[j] = w8

    # --- Build 128x80 tensors (clean rings + mild headroom clip=0.78) ---
    meds4 = np.median(w4_raw[:, 12:-12, 8:-8].reshape(n, -1), axis=1)
    tens4 = np.empty((n, H4, W4, 3), dtype=np.uint8)
    for j in range(n):
        if n > 1:
            dt = np.abs(meds4 - meds4[j]); dt[j] = 1e9
            k_sim = np.argsort(dt)[: min(12, n - 1)]
            tmpl_sim = np.median(w4_raw[k_sim], axis=0)
            dc_d = np.sqrt(((cxs - cxs[j]) * 3.0) ** 2 + (cys - cys[j]) ** 2) + 2.0 * np.abs(meds4 - meds4[j])
            dc_d[j] = 1e9
            k_col = np.argsort(dc_d)[: min(8, n - 1)]
            tmpl_col = np.median(w4_raw[k_col], axis=0)
            ref_res = (w4_raw[k_sim] - tmpl_sim)[:, 10:-10, 8:-8]
            sc4 = max(float(np.percentile(ref_res, 75.0) - np.percentile(ref_res, 25.0)), 4.0)
        else:
            tmpl_sim = np.full((H4, W4), meds4[j], dtype=np.float32)
            tmpl_col = tmpl_sim
            sc4 = 6.0

        w = w4_rep[j]
        h_scale = float(np.clip((255.0 - meds4[j]) / 100.0, 0.78, 1.0))  # Milder cap: max 1.13x
        inv_sqrt_h = 1.0 / np.sqrt(h_scale)
        r_sim = np.where((w - tmpl_sim) > 0.0, (w - tmpl_sim) * inv_sqrt_h, w - tmpl_sim)
        r_col = np.where((w - tmpl_col) > 0.0, (w - tmpl_col) * inv_sqrt_h, w - tmpl_col)
        st4 = np.stack([(w - meds4[j]) / max(sc4 * 1.25, 5.0), r_sim / sc4, r_col / sc4], axis=-1)
        tens4[j] = np.clip(np.round((st4 - Q_LO) / (Q_HI - Q_LO) * 255.0), 0.0, 255.0).astype(np.uint8)

    # --- Build 160x112 1.35x tensors (brightness+column matched Ch1 + NO inv_sqrt_h inflation!) ---
    sig_det = max(float(np.median(iqrs8)) / 1.35, 1.2)
    tens8 = np.empty((n, H8, W8, 3), dtype=np.uint8)
    r_pk_top16 = np.zeros(n, dtype=np.float32)

    if n > 1:
        dx = cxs[:, None] - cxs[None, :]
        dy = cys[:, None] - cys[None, :]
        dm_ = np.abs(meds8[:, None] - meds8[None, :])
        dist_col = np.sqrt((dx * 3.0) ** 2 + dy ** 2) + 2.5 * dm_
        np.fill_diagonal(dist_col, 1e9)
        k_lim = min(8, n - 1)
        kcol_all = np.argpartition(dist_col, k_lim - 1, axis=1)[:, :k_lim]
        w_nan8 = np.where(fg_w8, w8_raw, np.nan)

    for j in range(n):
        if n > 1:
            kc = kcol_all[j]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                tmpl_raw = np.nanmedian(w_nan8[kc], axis=0).astype(np.float32)
            tmpl_raw = np.where(np.isnan(tmpl_raw), meds8[j], tmpl_raw)
            tmpl_raw_f = tmpl_raw[::-1, ::-1]
            vm = vms8[j]
            if float(np.abs((w8_raw[j] - tmpl_raw)[vm]).mean()) <= float(np.abs((w8_raw[j] - tmpl_raw_f)[vm]).mean()):
                kr = tmpl_raw
            else:
                kr = tmpl_raw_f
            sig_raw = max(sig_det, 0.5 * float(np.median(np.abs(meds8[kc] - meds8[j]))), 1.5)
        else:
            kr = np.full((H8, W8), meds8[j], dtype=np.float32)
            sig_raw = sig_det

        w_r = w8_rep[j]
        fw = fg_w8[j]
        ch0 = np.where(fw, (w_r - planes8[j]) / sig_det, 0.0).astype(np.float32)
        ch1 = np.where(fw, (w_r - kr) / sig_raw, 0.0).astype(np.float32)

        in_vals = ch0[vms8[j]]
        if len(in_vals) >= 16:
            r_pk_top16[j] = float(np.mean(np.sort(in_vals)[-16:]))
        elif len(in_vals) > 0:
            r_pk_top16[j] = float(np.mean(in_vals))

        tens8[j, :, :, 0] = np.clip(np.round((ch0 - C_LO) / (C_HI - C_LO) * 255.0), 0.0, 255.0).astype(np.uint8)
        tens8[j, :, :, 1] = np.clip(np.round((ch1 - C_LO) / (C_HI - C_LO) * 255.0), 0.0, 255.0).astype(np.uint8)
        tens8[j, :, :, 2] = (masks8[j] * 255).astype(np.uint8)

    return tens4, tens8, {
        "g_med": g_med,
        "dip_max": dip_max,
        "dip_cnt": dip_cnt,
        "ring_v7": ring_v7,
        "ring_v8": ring_v8,
        "ring_v9": ring_v9,
        "r_pk_top16": r_pk_top16,
    }


def render_clean_rings_audit(
    te_keys: list[str],
    te_slices: dict[str, tuple[int, int]],
    col_idx: np.ndarray,
    by_key: dict[str, dict[str, Any]],
    te_polys: dict[str, Any],
    ring_v8_col: np.ndarray,
    ring_v9_col: np.ndarray,
    dip_max_col: np.ndarray,
    g_med_col: np.ndarray,
) -> Path:
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    N_te = max(e for _, e in te_slices.values())
    p2k = [""] * N_te
    p2j = np.zeros(N_te, dtype=np.int32)
    for k in te_keys:
        a, b = te_slices[k]
        for j in range(b - a):
            p2k[a + j] = k
            p2j[a + j] = j

    rng = np.random.RandomState(2027)
    idx_kept = np.flatnonzero(ring_v9_col)
    idx_drop = np.flatnonzero(ring_v8_col & ~ring_v9_col)
    pick_kept = rng.choice(idx_kept, size=min(10, len(idx_kept)), replace=False) if len(idx_kept) > 0 else np.array([], np.int64)
    pick_drop = rng.choice(idx_drop, size=min(10, len(idx_drop)), replace=False) if len(idx_drop) > 0 else np.array([], np.int64)

    img_cache: dict[str, np.ndarray] = {}
    rows = []
    for tag, pick, bcol in [("KEPT_R9", pick_kept, (0, 255, 0)), ("DROP_FAKE", pick_drop, (0, 0, 255))]:
        for r in range(2):
            tiles = []
            for c in range(5):
                ii = r * 5 + c
                if ii < len(pick):
                    ci = int(pick[ii])
                    pf = int(col_idx[ci])
                    k = p2k[pf]
                    j = int(p2j[pf])
                    if k not in img_cache:
                        img_cache[k] = gc.read_im(by_key[k]["image"])
                    im = img_cache[k]
                    H, W = im.shape[:2]
                    pts = np.round(np.asarray(te_polys[k][j], dtype=np.float32)).astype(np.int32)
                    x0, y0 = max(0, int(pts[:, 0].min()) - 40), max(0, int(pts[:, 1].min()) - 40)
                    x1, y1 = min(W, int(pts[:, 0].max()) + 41), min(H, int(pts[:, 1].max()) + 41)
                    vis = im.copy()
                    cv2.polylines(vis, [pts], True, bcol, 1)
                    t = cv2.resize(vis[y0:y1, x0:x1], (136, 136), interpolation=cv2.INTER_LINEAR)
                    cv2.rectangle(t, (0, 0), (135, 135), bcol, 2)
                    cv2.putText(t, f"{Path(k).stem[5:]} dm={dip_max_col[ci]:.0f}", (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1)
                    cv2.putText(t, f"{tag} g={g_med_col[ci]:.0f}", (3, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.34, bcol, 1)
                else:
                    t = np.zeros((136, 136, 3), dtype=np.uint8)
                tiles.append(t)
            rows.append(np.hstack(tiles))

    out_p = SCRATCH_DIR / "v9_audit_clean_rings.jpg"
    cv2.imencode(".jpg", np.vstack(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(str(out_p))
    return out_p


def build_all(refresh: bool = False) -> dict[str, Any]:
    meta_path = ART9 / "v9_tarc_meta.pkl"
    c4_path = ART9 / "v9_col_tarc_128x80.npy"
    v4_path = ART9 / "v9_val_tarc_128x80.npy"
    c8_path = ART9 / "v9_col_ctx135.npy"
    v8_path = ART9 / "v9_val_ctx135.npy"
    if not refresh and all(p.exists() for p in (meta_path, c4_path, v4_path, c8_path, v8_path)):
        gc.log("Reusing cached V9 clean T_arc & brightness-matched 1.35x tensors")
        with meta_path.open("rb") as f:
            return pickle.load(f)

    t0 = time.time()
    ds = gc.load_dataset_index()
    with (gc.ART_DIR / "oof_polygons_v1.pkl").open("rb") as f:
        oof_polys = pickle.load(f)
    with (gc.ART_DIR / "test_polygons_v1.pkl").open("rb") as f:
        te_polys = pickle.load(f)
    with (gc.ART_DIR / "features_IR_v1.pkl").open("rb") as f:
        pack_ir = pickle.load(f)
    with (ART7 / "v7_tarc_meta.pkl").open("rb") as f:
        meta7 = pickle.load(f)

    t_tbl = meta7["t_tbl"]
    pal_bgr = meta7["pal_bgr"]
    col_frames = meta7["col_frames"]
    col_slices = meta7["col_slices"]
    col_idx = meta7["col_idx"]
    val_keys = meta7["val_keys"]
    val_slices = meta7["val_slices"]
    val_tr_indices = meta7["val_tr_indices"]
    y_val = meta7["y_val"].astype(np.int32)
    by_key = {m["key"]: m for m in ds["train_frames"] + ds["test_frames"]}
    y_anom = pack_ir["y_anom"].astype(np.int32)

    # 1. Process 200 Test COLOR frames (16,390 panels)
    N_col = len(col_idx)
    col_t4 = np.empty((N_col, H4, W4, 3), dtype=np.uint8)
    col_t8 = np.empty((N_col, H8, W8, 3), dtype=np.uint8)
    diag_keys = ("g_med", "dip_max", "dip_cnt", "ring_v7", "ring_v8", "ring_v9", "r_pk_top16")
    col_diag = {
        dk: np.zeros(N_col, dtype=np.float32 if dk in ("g_med", "dip_max", "r_pk_top16") else (np.int32 if dk == "dip_cnt" else bool))
        for dk in diag_keys
    }
    pos_cur = 0
    for k in col_frames:
        a, b = col_slices[k]
        cnt = b - a
        im = gc.read_im(by_key[k]["image"])
        fg_f = (im.max(2) > 6).astype(np.float32)
        gray = (0.299 * im[:, :, 2] + 0.587 * im[:, :, 1] + 0.114 * im[:, :, 0]).astype(np.float32)
        T_map = v7bt.to_tarc_map(im, t_tbl)
        u4, u8, dg = extract_clean_dual_frame(T_map, gray, fg_f, te_polys[k])
        assert len(u4) == cnt and a == pos_cur
        col_t4[a:b] = u4
        col_t8[a:b] = u8
        for dk in diag_keys:
            col_diag[dk][a:b] = dg[dk]
        pos_cur += cnt
    assert pos_cur == N_col
    np.save(c4_path, col_t4)
    np.save(c8_path, col_t8)

    # Log brightness neutrality on Ch1 of v9_col_ctx135
    ch1_med_bins = []
    gm_c = col_diag["g_med"]
    for lo, hi in [(0, 110), (110, 145), (145, 175), (175, 200), (200, 220), (220, 260)]:
        sel = np.flatnonzero((gm_c >= lo) & (gm_c < hi))[::5]
        vals = []
        for ci in sel:
            a = col_t8[ci]
            m = a[:, :, 2] > 128
            c1 = a[:, :, 1].astype(np.float32) / 255.0 * (C_HI - C_LO) + C_LO
            if np.any(m):
                vals.append(float(np.median(c1[m])))
        ch1_med_bins.append(round(float(np.median(vals)), 2) if vals else 0.0)

    ring_audit_p = render_clean_rings_audit(
        pack_ir["te_keys"], pack_ir["te_slices"], col_idx, by_key, te_polys,
        col_diag["ring_v8"], col_diag["ring_v9"], col_diag["dip_max"], col_diag["g_med"],
    )
    del col_t4, col_t8

    n_rv7 = int(col_diag["ring_v7"].sum())
    n_rv8 = int(col_diag["ring_v8"].sum())
    n_rv9 = int(col_diag["ring_v9"].sum())
    n_drop = int((col_diag["ring_v8"] & ~col_diag["ring_v9"]).sum())
    gc.log(
        f"[Test COLOR Clean] Saved 128x80 & 160x112 | rings: V7={n_rv7} V8={n_rv8} -> V9_KEPT={n_rv9} (DROPPED {n_drop} fake smooth-yellow rings) | "
        f"med(ch1_med) by 6 g_bins = {ch1_med_bins} | audit -> {ring_audit_p} ({time.time()-t0:.1f}s)"
    )

    # 2. Process Clean Synthetic T_arc Val (19,215 panels)
    N_val = len(val_tr_indices)
    val_t4 = np.empty((N_val, H4, W4, 3), dtype=np.uint8)
    val_t8 = np.empty((N_val, H8, W8, 3), dtype=np.uint8)
    val_diag = {
        dk: np.zeros(N_val, dtype=np.float32 if dk in ("g_med", "dip_max", "r_pk_top16") else (np.int32 if dk == "dip_cnt" else bool))
        for dk in diag_keys
    }
    cur = 0
    for fi_v, k in enumerate(val_keys):
        a, b = val_slices[k]
        s, e = pack_ir["tr_slices"][k]
        cnt = b - a
        assert e - s == cnt and a == cur
        im = gc.read_im(by_key[k]["image"])
        pos_local = {j for j in range(cnt) if y_anom[s + j] == 1}
        im_deg = v6rp.degrade_wide_frame_clean(im, oof_polys[k], pos_local, pal_bgr, seed=2026 + fi_v)
        fg_f = (im_deg.max(2) > 6).astype(np.float32)
        gray = (0.299 * im_deg[:, :, 2] + 0.587 * im_deg[:, :, 1] + 0.114 * im_deg[:, :, 0]).astype(np.float32)
        T_map = v7bt.to_tarc_map(im_deg, t_tbl)
        u4, u8, dg = extract_clean_dual_frame(T_map, gray, fg_f, oof_polys[k])
        val_t4[a:b] = u4
        val_t8[a:b] = u8
        for dk in diag_keys:
            val_diag[dk][a:b] = dg[dk]
        cur += cnt
    assert cur == N_val
    np.save(v4_path, val_t4)
    np.save(v8_path, val_t8)
    del val_t4, val_t8

    ap_val_1d = float(average_precision_score(y_val, val_diag["r_pk_top16"]))
    gc.log(
        f"[SynVal Clean] Saved 128x80 & 160x112 | pos={int(y_val.sum())}, ring_v9={int(val_diag['ring_v9'].sum())}, "
        f"1D r_pk AP={ap_val_1d:.4f} ({time.time()-t0:.1f}s)"
    )

    meta = {
        "col_frames": col_frames,
        "col_slices": col_slices,
        "col_idx": col_idx,
        "col_diag": col_diag,
        "ch1_med_bins": ch1_med_bins,
        "val_keys": val_keys,
        "val_slices": val_slices,
        "val_tr_indices": val_tr_indices,
        "y_val": y_val,
        "groups_val": meta7["groups_val"],
        "val_diag": val_diag,
        "val_trks_strict": meta7["val_trks_strict"],
        "val_trks_wide": meta7["val_trks_wide"],
        "ring_audit_path": str(ring_audit_p),
    }
    tmp = meta_path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(meta, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, meta_path)
    gc.log(f"V9 Step A1 finished cleanly in {time.time()-t0:.1f}s -> {meta_path}")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    build_all(refresh=args.refresh)
