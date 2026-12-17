"""V8 Step 1: Groove-Safe Over-Range Ring Repair + Clean fg-Masked 0.94-Shrunk 1.35x Context Tensors."""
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
from shapely.ops import unary_union
from sklearn.metrics import average_precision_score

CODE_DIR = Path(__file__).resolve().parents[1]
V4_DIR = CODE_DIR / "v4_hotspot"
V6_DIR = CODE_DIR / "v6_hotspot"
V7_DIR = CODE_DIR / "v7_hotspot"
for _p in (str(CODE_DIR), str(V4_DIR), str(V6_DIR), str(V7_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

import gemini_common as gc
import v6_build_rpure as v6rp
import v7_build_tarc as v7bt

ART4 = CODE_DIR / "artifacts_v4"
ART7 = CODE_DIR / "artifacts_v7"
ART8 = CODE_DIR / "artifacts_v8"
ART8.mkdir(parents=True, exist_ok=True)
SCRATCH_DIR = (Path(__file__).resolve().parents[3] / "產出" / "gemini" / "audit_scratch")

H8, W8 = 160, 112
EXPAND_FACTOR = 1.35
C_LO, C_HI = -3.0, 12.0
DST_V8 = np.array([[0, 0], [W8 - 1, 0], [W8 - 1, H8 - 1], [0, H8 - 1]], dtype=np.float32)

ELLIPSE_17 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
K3 = np.ones((3, 3), dtype=np.uint8)
K5 = np.ones((5, 5), dtype=np.uint8)

_GX, _GY = np.meshgrid(np.linspace(-1.0, 1.0, W8, dtype=np.float32), np.linspace(-1.0, 1.0, H8, dtype=np.float32))
_PLANE_DESIGN = np.stack([np.ones_like(_GX), _GX, _GY], axis=-1).reshape(-1, 3)
_PLANE_RIDGE = np.diag([1e-3, 1e-2, 1e-2]).astype(np.float32)


def _oriented_box(pts: np.ndarray) -> np.ndarray:
    box = cv2.boxPoints(cv2.minAreaRect(pts)).astype(np.float32)
    if np.linalg.norm(box[1] - box[0]) > np.linalg.norm(box[2] - box[1]):
        box = np.roll(box, -1, axis=0)
    if (box[0, 1] + box[1, 1]) > (box[2, 1] + box[3, 1]):
        box = np.roll(box, 2, axis=0)
    if box[0, 0] > box[1, 0]:
        box = box[[1, 0, 3, 2]]
    return box


def _fit_trimmed_plane_135(w: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Fit a 2D linear plane on [q15, q85] pixels inside the target panel mask, extrapolated to 1.35x grid."""
    v = w[valid_mask]
    if v.size < 32:
        return np.full((H8, W8), float(np.median(w)), dtype=np.float32)
    q15, q85 = np.quantile(v, [0.15, 0.85])
    trim = valid_mask & (w >= q15) & (w <= q85)
    if int(trim.sum()) < 24:
        trim = valid_mask
    fm = trim.ravel()
    A = _PLANE_DESIGN[fm]
    coef = np.linalg.solve(A.T @ A + _PLANE_RIDGE, A.T @ w.ravel()[fm])
    return (_PLANE_DESIGN @ coef).reshape(H8, W8).astype(np.float32)


def compute_poly_geom_frame(polys: list[list[list[float]]]) -> np.ndarray:
    """Compute [area, area_rel_frame_med, aspect_ratio, solidity, min_dim_px] per polygon."""
    n = len(polys)
    if n == 0:
        return np.empty((0, 5), dtype=np.float32)
    out = np.zeros((n, 5), dtype=np.float32)
    areas = np.zeros(n, dtype=np.float32)
    for j, pts in enumerate(polys):
        arr = np.asarray(pts, dtype=np.float32)
        if len(arr) < 3:
            areas[j] = 1.0
            out[j] = [1.0, 1.0, 1.0, 1.0, 1.0]
            continue
        area = max(float(cv2.contourArea(arr)), 1.0)
        areas[j] = area
        rect = cv2.minAreaRect(arr)
        rw, rh = float(rect[1][0]), float(rect[1][1])
        min_d = max(min(rw, rh), 1.0)
        max_d = max(rw, rh, min_d)
        aspect = max_d / min_d
        hull = cv2.convexHull(arr)
        hull_area = max(float(cv2.contourArea(hull)), 1.0)
        solidity = min(area / hull_area, 1.0)
        out[j] = [area, 1.0, aspect, solidity, min_d]
    med_a = max(float(np.median(areas)), 1.0)
    out[:, 1] = areas / med_a
    return out


def extract_ctx135_frame(
    T_map: np.ndarray,
    gray_map: np.ndarray,
    fg_f: np.ndarray,
    polys: list[list[list[float]]],
    is_color_frame: bool,
    enable_edge_ring: bool = True,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Extract (n, 160, 112, 3) uint8 [fg_SelfDetrend_1.35x, fg_RawSpCol180_1.35x, Shrunk0.94_TargetMask]."""
    n = len(polys)
    if n == 0:
        return np.empty((0, H8, W8, 3), dtype=np.uint8), {
            "g_med": np.empty(0, np.float32),
            "dip_max": np.empty(0, np.float32),
            "dip_cnt": np.empty(0, np.int32),
            "ring_v7": np.empty(0, bool),
            "ring_edge": np.empty(0, bool),
            "ring_any": np.empty(0, bool),
            "r_pk_top16": np.empty(0, np.float32),
        }

    w_raw = np.empty((n, H8, W8), dtype=np.float32)
    w_rep = np.empty((n, H8, W8), dtype=np.float32)
    planes = np.empty((n, H8, W8), dtype=np.float32)
    masks = np.zeros((n, H8, W8), dtype=np.uint8)
    fg_w = np.zeros((n, H8, W8), dtype=bool)
    vms = np.zeros((n, H8, W8), dtype=bool)
    meds = np.zeros(n, dtype=np.float32)
    iqrs = np.zeros(n, dtype=np.float32)
    g_med = np.zeros(n, dtype=np.float32)
    dip_max = np.zeros(n, dtype=np.float32)
    dip_cnt = np.zeros(n, dtype=np.int32)
    ring_v7 = np.zeros(n, dtype=bool)
    ring_edge = np.zeros(n, dtype=bool)
    ring_any = np.zeros(n, dtype=bool)

    cxs = np.zeros(n, dtype=np.float32)
    cys = np.zeros(n, dtype=np.float32)

    for j, pts in enumerate(polys):
        arr_pts = np.asarray(pts, dtype=np.float32)
        cxs[j] = float(arr_pts[:, 0].mean())
        cys[j] = float(arr_pts[:, 1].mean())
        box = _oriented_box(arr_pts)
        c = box.mean(axis=0)
        box_exp = (c + EXPAND_FACTOR * (box - c)).astype(np.float32)
        M = cv2.getPerspectiveTransform(box_exp, DST_V8)
        area = max(float(cv2.contourArea(arr_pts)), 1.0)
        flag = cv2.INTER_AREA if area > 118 * 82 else cv2.INTER_LINEAR

        w = cv2.warpPerspective(T_map, M, (W8, H8), flags=flag, borderMode=cv2.BORDER_REPLICATE)
        gp = cv2.warpPerspective(gray_map, M, (W8, H8), flags=flag, borderMode=cv2.BORDER_REPLICATE)
        fw = cv2.warpPerspective(fg_f, M, (W8, H8), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0) > 0.60
        if int(fw.sum()) < 48:
            fw[:] = True
        w_raw[j] = w
        fg_w[j] = fw

        # 0.94-shrunk target polygon mask (Ch2) cleanly inside panel boundary
        ap_s = (c + 0.94 * (arr_pts - c)).astype(np.float32)
        pts_sh = cv2.perspectiveTransform(ap_s.reshape(1, -1, 2), M)[0]
        mj = np.zeros((H8, W8), dtype=np.uint8)
        cv2.fillPoly(mj, [np.round(pts_sh).astype(np.int32)], 1)
        if int(mj.sum()) < 24:
            box_sh = (c + 0.94 * (box - c)).astype(np.float32)
            cv2.fillPoly(mj, [np.round(cv2.perspectiveTransform(box_sh.reshape(1, -1, 2), M)[0]).astype(np.int32)], 1)
        masks[j] = mj

        vm = (mj > 0) & fw
        if int(vm.sum()) < 24:
            vm = mj > 0
        vms[j] = vm

        meds[j] = float(np.median(w[vm]))
        g_med[j] = float(np.median(gp[vm]))

        pl = _fit_trimmed_plane_135(w, vm)
        planes[j] = pl
        dt = w - pl
        q1, q3 = np.quantile(dt[vm], [0.25, 0.75])
        iqrs[j] = float(q3 - q1)

        if is_color_frame:
            w_v7 = v7bt.warp_portrait(T_map, pts, shrink=0.94)
            w_cl_v7 = cv2.morphologyEx(w_v7, cv2.MORPH_CLOSE, ELLIPSE_17, borderType=cv2.BORDER_REPLICATE)
            dv_in = np.where(w_cl_v7 >= 232.0, w_cl_v7 - w_v7, 0.0)[6:-6, 6:-6]
            dm = float(dv_in.max())
            dc = int((dv_in >= 18.0).sum())
            dip_max[j] = dm
            dip_cnt[j] = dc
            is_v7_ring = (dm >= 28.0) and (dc >= 35)
            ring_v7[j] = is_v7_ring

            # Use un-shrunk polygon eroded by K5 for exact parity with verified V7=330, NEW_EDGE=9
            mj_full = np.zeros((H8, W8), dtype=np.uint8)
            cv2.fillPoly(mj_full, [np.round(cv2.perspectiveTransform(arr_pts.reshape(1, -1, 2), M)[0]).astype(np.int32)], 1)
            m_er2 = (cv2.erode(mj_full, K5) > 0) & fw
            if int(m_er2.sum()) < 16:
                m_er2 = vm

            w_zero_out = np.where(m_er2, w, 0.0).astype(np.float32)
            w_cl_in = cv2.morphologyEx(w_zero_out, cv2.MORPH_CLOSE, ELLIPSE_17, borderType=cv2.BORDER_CONSTANT)
            dv_edge = np.where(m_er2 & (w_cl_in >= 238.0), w_cl_in - w, 0.0)
            dm_e = float(dv_edge.max())
            dc_e = int((dv_edge >= 22.0).sum())
            is_edge_ring = enable_edge_ring and (dm_e >= 32.0) and (dc_e >= 30)
            ring_edge[j] = is_edge_ring

            if not is_v7_ring and is_edge_ring:
                dip_max[j] = max(dm, dm_e)
                dip_cnt[j] = max(dc, dc_e)

            if is_v7_ring or is_edge_ring:
                ring_any[j] = True
                rep_core = (dv_edge >= 18.0) | (m_er2 & (w_cl_in >= 232.0) & ((w_cl_in - w) >= 15.0))
                if not np.any(rep_core):
                    rep_core = m_er2 & (w_cl_in >= 225.0) & ((w_cl_in - w) >= 12.0)
                rep_dil = (cv2.dilate(rep_core.astype(np.uint8), K3) > 0) & m_er2
                w_rep[j] = np.where(rep_dil, np.maximum(w, 275.0), w)
            else:
                w_rep[j] = w
        else:
            w_rep[j] = w

    sig_det = max(float(np.median(iqrs)) / 1.35, 1.2)
    tens = np.empty((n, H8, W8, 3), dtype=np.uint8)
    r_pk_top16 = np.zeros(n, dtype=np.float32)

    if n > 1:
        dx = cxs[:, None] - cxs[None, :]
        dy = cys[:, None] - cys[None, :]
        dist_mat = np.sqrt((dx * 2.5) ** 2 + dy ** 2)
        np.fill_diagonal(dist_mat, 1e9)
        k_lim = min(8, n - 1)
        ksp_all = np.argpartition(dist_mat, k_lim - 1, axis=1)[:, :k_lim]
        w_nan = np.where(fg_w, w_raw, np.nan)

    for j in range(n):
        if n > 1:
            ksp = ksp_all[j]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                tmpl_raw = np.nanmedian(w_nan[ksp], axis=0).astype(np.float32)
            tmpl_raw = np.where(np.isnan(tmpl_raw), meds[j], tmpl_raw)
            tmpl_raw_f = tmpl_raw[::-1, ::-1]
            vm = vms[j]
            if float(np.abs((w_raw[j] - tmpl_raw)[vm]).mean()) <= float(np.abs((w_raw[j] - tmpl_raw_f)[vm]).mean()):
                kr = tmpl_raw
            else:
                kr = tmpl_raw_f
            sig_raw = max(sig_det, 0.5 * float(np.median(np.abs(meds[ksp] - meds[j]))), 1.5)
        else:
            kr = np.full((H8, W8), meds[j], dtype=np.float32)
            sig_raw = sig_det

        w_r = w_rep[j]
        r_det = w_r - planes[j]
        r_sp = w_r - kr

        if is_color_frame:
            h_scale = float(np.clip((255.0 - meds[j]) / 100.0, 0.62, 1.0))
            inv_sqrt_h = 1.0 / np.sqrt(h_scale)
            r_det = np.where(r_det > 0.0, r_det * inv_sqrt_h, r_det)
            r_sp = np.where(r_sp > 0.0, r_sp * inv_sqrt_h, r_sp)

        fw = fg_w[j]
        ch0 = np.where(fw, r_det / sig_det, 0.0).astype(np.float32)
        ch1 = np.where(fw, r_sp / sig_raw, 0.0).astype(np.float32)

        in_vals = ch0[vms[j]]
        if len(in_vals) >= 16:
            r_pk_top16[j] = float(np.mean(np.sort(in_vals)[-16:]))
        elif len(in_vals) > 0:
            r_pk_top16[j] = float(np.mean(in_vals))

        tens[j, :, :, 0] = np.clip(np.round((ch0 - C_LO) / (C_HI - C_LO) * 255.0), 0.0, 255.0).astype(np.uint8)
        tens[j, :, :, 1] = np.clip(np.round((ch1 - C_LO) / (C_HI - C_LO) * 255.0), 0.0, 255.0).astype(np.uint8)
        tens[j, :, :, 2] = (masks[j] * 255).astype(np.uint8)

    return tens, {
        "g_med": g_med,
        "dip_max": dip_max,
        "dip_cnt": dip_cnt,
        "ring_v7": ring_v7,
        "ring_edge": ring_edge,
        "ring_any": ring_any,
        "r_pk_top16": r_pk_top16,
    }


def compute_train_adj_to_pos(
    tr_keys: list[str],
    tr_slices: dict[str, tuple[int, int]],
    oof_polys: dict[str, list[list[list[float]]]],
    y_anom: np.ndarray,
) -> np.ndarray:
    """Flag negative panels whose slightly buffered polygon touches any GT hotspot panel in the same frame."""
    adj_to_pos = np.zeros(len(y_anom), dtype=bool)
    for k in tr_keys:
        s, e = tr_slices[k]
        if e <= s:
            continue
        yk = y_anom[s:e]
        if not np.any(yk == 1) or not np.any(yk == 0):
            continue
        polys_s = [gc.as_polygon(p) for p in oof_polys[k]]
        pos_bufs = [
            polys_s[j].buffer(0.25 * np.sqrt(max(polys_s[j].area, 1.0)))
            for j in range(e - s)
            if yk[j] == 1 and not polys_s[j].is_empty
        ]
        if not pos_bufs:
            continue
        u_pos = unary_union(pos_bufs)
        for j in range(e - s):
            if yk[j] == 0 and not polys_s[j].is_empty and polys_s[j].intersects(u_pos):
                adj_to_pos[s + j] = True
    return adj_to_pos


def render_ring_v2_audit(
    te_keys: list[str],
    te_slices: dict[str, tuple[int, int]],
    by_key: dict[str, dict[str, Any]],
    te_polys: dict[str, Any],
    ring_v7: np.ndarray,
    ring_edge: np.ndarray,
    dip_max: np.ndarray,
    dip_cnt: np.ndarray,
) -> Path:
    """Render 4x5 audit: Top 2 rows = V7 rings, Bottom 2 rows = NEW edge rings (~V7)."""
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    N_te = len(ring_v7)
    p2k = [""] * N_te
    p2j = np.zeros(N_te, dtype=np.int32)
    for k in te_keys:
        a, b = te_slices[k]
        for j in range(b - a):
            p2k[a + j] = k
            p2j[a + j] = j

    rng = np.random.RandomState(2026)
    idx_v7 = np.flatnonzero(ring_v7)
    idx_new = np.flatnonzero(ring_edge & ~ring_v7)
    pick_v7 = rng.choice(idx_v7, size=min(10, len(idx_v7)), replace=False) if len(idx_v7) > 0 else np.array([], np.int64)
    pick_new = rng.choice(idx_new, size=min(10, len(idx_new)), replace=False) if len(idx_new) > 0 else np.array([], np.int64)

    img_cache: dict[str, np.ndarray] = {}
    rows = []
    for tag, pick, bcol in [("V7_RING", pick_v7, (0, 255, 0)), ("NEW_EDGE", pick_new, (0, 255, 255))]:
        for r in range(2):
            tiles = []
            for c in range(5):
                ii = r * 5 + c
                if ii < len(pick):
                    p = int(pick[ii])
                    k = p2k[p]
                    j = int(p2j[p])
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
                    cv2.putText(t, f"{Path(k).stem[5:]} j={j}", (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1)
                    cv2.putText(t, f"{tag} dm={dip_max[p]:.0f}", (3, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.34, bcol, 1)
                else:
                    t = np.zeros((136, 136, 3), dtype=np.uint8)
                tiles.append(t)
            rows.append(np.hstack(tiles))

    out_p = SCRATCH_DIR / "v8_audit_ring_v2.jpg"
    cv2.imencode(".jpg", np.vstack(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(str(out_p))
    return out_p


def build_all(refresh: bool = False, disable_edge_ring: bool = False) -> dict[str, Any]:
    meta_path = ART8 / "v8_ctx135_meta.pkl"
    tr_path = ART8 / "v8_ctx135_tr.npy"
    te_path = ART8 / "v8_ctx135_te.npy"
    val_path = ART8 / "v8_ctx135_val.npy"
    if not refresh and meta_path.exists() and tr_path.exists() and te_path.exists() and val_path.exists():
        gc.log("Reusing cached V8 1.35x masked context tensors")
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
    with (ART4 / "v4_ir_data.pkl").open("rb") as f:
        v4d = pickle.load(f)
    with (ART7 / "v7_tarc_meta.pkl").open("rb") as f:
        meta7 = pickle.load(f)

    t_tbl = meta7["t_tbl"]
    pal_bgr = meta7["pal_bgr"]
    by_key = {m["key"]: m for m in ds["train_frames"] + ds["test_frames"]}
    y_anom = pack_ir["y_anom"].astype(np.int32)
    grp = pack_ir["row_groups"]
    col_te = v4d["col_te"].astype(bool)

    # 1. Train IR (26,617 panels, all MONO)
    tr_keys = pack_ir["tr_keys"]
    tr_slices = pack_ir["tr_slices"]
    N_tr = len(y_anom)
    tr_tens = np.empty((N_tr, H8, W8, 3), dtype=np.uint8)
    poly_geom_tr = np.zeros((N_tr, 5), dtype=np.float32)
    tr_pk = np.zeros(N_tr, dtype=np.float32)

    for k in tr_keys:
        s, e = tr_slices[k]
        if e <= s:
            continue
        im = gc.read_im(by_key[k]["image"])
        fg_f = (im.max(2) > 6).astype(np.float32)
        gray = (0.299 * im[:, :, 2] + 0.587 * im[:, :, 1] + 0.114 * im[:, :, 0]).astype(np.float32)
        u8, dg = extract_ctx135_frame(gray, gray, fg_f, oof_polys[k], is_color_frame=False)
        tr_tens[s:e] = u8
        tr_pk[s:e] = dg["r_pk_top16"]
        poly_geom_tr[s:e] = compute_poly_geom_frame(oof_polys[k])

    adj_to_pos = compute_train_adj_to_pos(tr_keys, tr_slices, oof_polys, y_anom)
    np.save(tr_path, tr_tens)
    del tr_tens
    g2_ap = average_precision_score(y_anom[grp == "G02"], tr_pk[grp == "G02"])
    g3_ap = average_precision_score(y_anom[grp == "G03"], tr_pk[grp == "G03"])
    g4_ap = average_precision_score(y_anom[grp == "G04"], tr_pk[grp == "G04"])
    gc.log(
        f"[Train 1.35x] Saved {tr_path.name} ({N_tr}, {H8}, {W8}, 3) | adj_to_pos={int(adj_to_pos.sum())} | "
        f"1D r_pk AP={average_precision_score(y_anom, tr_pk):.4f} (G02={g2_ap:.4f} G03={g3_ap:.4f} G04={g4_ap:.4f}) ({time.time()-t0:.1f}s)"
    )

    # 2. Test IR (26,733 panels: 200 COLOR via T_arc + 496 MONO via gray)
    te_keys = pack_ir["te_keys"]
    te_slices = pack_ir["te_slices"]
    N_te = len(col_te)
    te_tens = np.empty((N_te, H8, W8, 3), dtype=np.uint8)
    poly_geom_te = np.zeros((N_te, 5), dtype=np.float32)
    te_diag = {
        "g_med": np.zeros(N_te, dtype=np.float32),
        "dip_max": np.zeros(N_te, dtype=np.float32),
        "dip_cnt": np.zeros(N_te, dtype=np.int32),
        "ring_v7": np.zeros(N_te, dtype=bool),
        "ring_edge": np.zeros(N_te, dtype=bool),
        "ring_any": np.zeros(N_te, dtype=bool),
        "r_pk_top16": np.zeros(N_te, dtype=np.float32),
    }

    for k in te_keys:
        s, e = te_slices[k]
        if e <= s:
            continue
        is_c = bool(col_te[s])
        im = gc.read_im(by_key[k]["image"])
        fg_f = (im.max(2) > 6).astype(np.float32)
        gray = (0.299 * im[:, :, 2] + 0.587 * im[:, :, 1] + 0.114 * im[:, :, 0]).astype(np.float32)
        T_map = v7bt.to_tarc_map(im, t_tbl) if is_c else gray
        u8, dg = extract_ctx135_frame(
            T_map, gray, fg_f, te_polys[k], is_color_frame=is_c,
            enable_edge_ring=(is_c and not disable_edge_ring),
        )
        te_tens[s:e] = u8
        poly_geom_te[s:e] = compute_poly_geom_frame(te_polys[k])
        for dk in te_diag:
            te_diag[dk][s:e] = dg[dk]

    np.save(te_path, te_tens)
    del te_tens

    col_idx = meta7["col_idx"]
    n_rv7 = int(te_diag["ring_v7"][col_idx].sum())
    n_redge_new = int((te_diag["ring_edge"][col_idx] & ~te_diag["ring_v7"][col_idx]).sum())
    n_rany = int(te_diag["ring_any"][col_idx].sum())
    ring_audit_p = render_ring_v2_audit(
        te_keys, te_slices, by_key, te_polys,
        te_diag["ring_v7"], te_diag["ring_edge"], te_diag["dip_max"], te_diag["dip_cnt"],
    )
    gc.log(
        f"[Test 1.35x] Saved {te_path.name} ({N_te}, {H8}, {W8}, 3) | "
        f"COLOR rings: V7={n_rv7}, NEW_EDGE={n_redge_new}, ANY={n_rany} -> {ring_audit_p} ({time.time()-t0:.1f}s)"
    )

    # 3. Clean Synthetic T_arc Wide-Field Val (19,215 panels on G02+G06+G09+G12)
    wide_val_groups = {"G02", "G06", "G09", "G12"}
    val_keys = [k for k in tr_keys if by_key[k]["group"] in wide_val_groups and tr_slices[k][1] > tr_slices[k][0]]
    val_nrows = sum(tr_slices[k][1] - tr_slices[k][0] for k in val_keys)
    val_tens = np.empty((val_nrows, H8, W8, 3), dtype=np.uint8)
    val_tr_indices = meta7["val_tr_indices"]
    val_diag = {
        "g_med": np.zeros(val_nrows, dtype=np.float32),
        "dip_max": np.zeros(val_nrows, dtype=np.float32),
        "dip_cnt": np.zeros(val_nrows, dtype=np.int32),
        "ring_v7": np.zeros(val_nrows, dtype=bool),
        "ring_edge": np.zeros(val_nrows, dtype=bool),
        "ring_any": np.zeros(val_nrows, dtype=bool),
        "r_pk_top16": np.zeros(val_nrows, dtype=np.float32),
    }

    cur = 0
    for fi_v, k in enumerate(val_keys):
        s, e = tr_slices[k]
        cnt = e - s
        im = gc.read_im(by_key[k]["image"])
        pos_local = {j for j in range(cnt) if y_anom[s + j] == 1}
        im_deg = v6rp.degrade_wide_frame_clean(im, oof_polys[k], pos_local, pal_bgr, seed=2026 + fi_v)
        fg_f = (im_deg.max(2) > 6).astype(np.float32)
        gray = (0.299 * im_deg[:, :, 2] + 0.587 * im_deg[:, :, 1] + 0.114 * im_deg[:, :, 0]).astype(np.float32)
        T_map = v7bt.to_tarc_map(im_deg, t_tbl)
        u8, dg = extract_ctx135_frame(
            T_map, gray, fg_f, oof_polys[k], is_color_frame=True,
            enable_edge_ring=(not disable_edge_ring),
        )
        val_tens[cur : cur + cnt] = u8
        for dk in val_diag:
            val_diag[dk][cur : cur + cnt] = dg[dk]
        cur += cnt
    assert cur == val_nrows
    np.save(val_path, val_tens)
    del val_tens

    y_val = y_anom[val_tr_indices]
    ap_val_1d = float(average_precision_score(y_val, val_diag["r_pk_top16"]))
    gc.log(
        f"[SynVal 1.35x] Saved {val_path.name} ({val_nrows}, {H8}, {W8}, 3) | "
        f"pos={int(y_val.sum())}, ring_v7={int(val_diag['ring_v7'].sum())}, ring_any={int(val_diag['ring_any'].sum())}, "
        f"1D r_pk AP={ap_val_1d:.4f} ({time.time()-t0:.1f}s)"
    )

    meta = {
        "adj_to_pos": adj_to_pos,
        "poly_geom_tr": poly_geom_tr,
        "poly_geom_te": poly_geom_te,
        "te_diag": te_diag,
        "val_diag": val_diag,
        "val_keys": val_keys,
        "val_tr_indices": val_tr_indices,
        "y_val": y_val,
        "groups_val": meta7["groups_val"],
        "val_trks_strict": meta7["val_trks_strict"],
        "val_trks_wide": meta7["val_trks_wide"],
        "col_idx": col_idx,
        "ring_audit_path": str(ring_audit_p),
        "ring_edge_params": {"dm_min": 32.0, "dc_min": 30, "disabled": disable_edge_ring},
    }
    tmp = meta_path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(meta, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, meta_path)
    gc.log(f"V8 Step 1 finished cleanly in {time.time()-t0:.1f}s -> {meta_path}")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--disable-edge-ring", action="store_true")
    args = parser.parse_args()
    build_all(refresh=args.refresh, disable_edge_ring=args.disable_edge_ring)
