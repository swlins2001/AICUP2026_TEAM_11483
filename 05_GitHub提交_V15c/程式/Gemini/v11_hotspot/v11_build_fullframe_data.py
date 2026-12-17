"""V11 Step 1: Build Native 512x640 Vignette-Free 4-Channel Full-Frame Cache, Ring-Repaired T_rep, Dual Targets & Real-GT Bank."""
from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCH_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache", "torch"))

import argparse
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

CODE_DIR = Path(__file__).resolve().parents[1]
V4_DIR = CODE_DIR / "v4_hotspot"
V6_DIR = CODE_DIR / "v6_hotspot"
V7_DIR = CODE_DIR / "v7_hotspot"
V8_DIR = CODE_DIR / "v8_hotspot"
for _p in (str(CODE_DIR), str(V4_DIR), str(V6_DIR), str(V7_DIR), str(V8_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

import gemini_common as gc
import v4_train_fusion as v4tf
import v6_build_rpure as v6rp
import v7_build_tarc as v7bt

ART4 = CODE_DIR / "artifacts_v4"
ART7 = CODE_DIR / "artifacts_v7"
ART8 = CODE_DIR / "artifacts_v8"
ART11 = CODE_DIR / "artifacts_v11"
ART11.mkdir(parents=True, exist_ok=True)
SCRATCH_DIR = (Path(__file__).resolve().parents[3] / "產出" / "gemini" / "audit_scratch")

H_IR, W_IR = 512, 640
H_TPL, W_TPL = 128, 80
DST_TPL = np.array([[0, 0], [W_TPL - 1, 0], [W_TPL - 1, H_TPL - 1], [0, H_TPL - 1]], dtype=np.float32)

K3 = np.ones((3, 3), dtype=np.uint8)
K5 = np.ones((5, 5), dtype=np.uint8)
ELLIPSE_17 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
_RIDGE3 = np.diag([1e-3, 1e-2, 1e-2]).astype(np.float32)


def oriented_box_portrait(pts: np.ndarray) -> np.ndarray:
    """Consistent 4-corner portrait orientation for any panel polygon."""
    box = cv2.boxPoints(cv2.minAreaRect(pts.astype(np.float32))).astype(np.float32)
    if np.linalg.norm(box[1] - box[0]) > np.linalg.norm(box[2] - box[1]):
        box = np.roll(box, -1, axis=0)
    if (box[0, 1] + box[1, 1]) > (box[2, 1] + box[3, 1]):
        box = np.roll(box, 2, axis=0)
    if box[0, 0] > box[1, 0]:
        box = box[[1, 0, 3, 2]]
    return box


def precompute_frame_geom(polys: list[list[list[float]]], H: int = H_IR, W: int = W_IR) -> dict[str, Any]:
    """Precompute static foreground, seam map, polygon ID map, and local plane design matrices for one frame."""
    fg = np.zeros((H, W), dtype=np.uint8)
    fg_er = np.zeros((H, W), dtype=np.uint8)
    poly_id = np.full((H, W), -1, dtype=np.int16)
    p_entries: list[dict[str, Any]] = []

    for j, poly in enumerate(polys):
        arr = np.asarray(poly, dtype=np.float32)
        if len(arr) < 3:
            continue
        x0 = max(0, int(np.floor(arr[:, 0].min())))
        y0 = max(0, int(np.floor(arr[:, 1].min())))
        x1 = min(W, int(np.ceil(arr[:, 0].max())) + 1)
        y1 = min(H, int(np.ceil(arr[:, 1].max())) + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        loc = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        pts_i = np.round(arr - np.array([x0, y0], dtype=np.float32)).astype(np.int32)
        cv2.fillPoly(loc, [pts_i], 1)
        m = loc > 0
        npix = int(m.sum())
        if npix == 0:
            continue

        fg[y0:y1, x0:x1][m] = 1
        poly_id[y0:y1, x0:x1][m] = j

        # Erode 1px for seam preservation
        loc_er = cv2.erode(loc, K3, iterations=1) > 0
        if int(loc_er.sum()) < max(4, npix // 4):
            loc_er = m
        fg_er[y0:y1, x0:x1][loc_er] = 1

        # Erode 2px (or 1px for small wide-field panels) for ring repair & clean median
        min_d = min(x1 - x0, y1 - y0)
        if min_d >= 22:
            loc_r = cv2.erode(loc, K5, iterations=1) > 0
        elif min_d >= 10:
            loc_r = loc_er
        else:
            loc_r = m
        if int(loc_r.sum()) < 4:
            loc_r = loc_er

        # Local normalized grid [-1, 1] for fast trimmed linear plane fitting
        bh, bw = y1 - y0, x1 - x0
        gx = np.linspace(-1.0, 1.0, bw, dtype=np.float32) if bw > 1 else np.zeros(1, dtype=np.float32)
        gy = np.linspace(-1.0, 1.0, bh, dtype=np.float32) if bh > 1 else np.zeros(1, dtype=np.float32)
        gxx, gyy = np.meshgrid(gx, gy)
        design = np.stack([np.ones_like(gxx[m]), gxx[m], gyy[m]], axis=-1).astype(np.float32)

        p_entries.append({
            "idx": j,
            "bbox": (y0, y1, x0, x1),
            "m": m,
            "m_er": loc_er,
            "m_ring": loc_r,
            "design": design,
            "box": oriented_box_portrait(arr),
            "area": float(cv2.contourArea(arr)),
        })

    fg_b = fg > 0
    fg_er_b = fg_er > 0
    ch3_seam = np.zeros((H, W), dtype=np.float32)
    ch3_seam[fg_b] = 0.35
    ch3_seam[fg_er_b] = 1.0
    fg_f = fg_b.astype(np.float32)
    den_bg = np.maximum(cv2.GaussianBlur(fg_f, (0, 0), 35.0), 1e-4).astype(np.float32)

    return {
        "H": H,
        "W": W,
        "fg": fg_b,
        "fg_f": fg_f,
        "fg_er": fg_er_b,
        "ch3_seam": ch3_seam,
        "poly_id": poly_id,
        "den_bg": den_bg,
        "polys": p_entries,
        "n_polys": len(polys),
    }


def _fit_trimmed_plane_fast(vals: np.ndarray, design: np.ndarray) -> np.ndarray:
    """Fast trimmed [q15, q85] 2D linear plane fit inside a single polygon."""
    n = vals.size
    if n < 20:
        return np.full(n, float(np.median(vals)) if n > 0 else 0.0, dtype=np.float32)
    q15, q85 = np.quantile(vals, [0.15, 0.85])
    trim = (vals >= q15) & (vals <= q85)
    if int(trim.sum()) < 12:
        trim = np.ones(n, dtype=bool)
    A = design[trim]
    coef = np.linalg.solve(A.T @ A + _RIDGE3, A.T @ vals[trim])
    return (design @ coef).astype(np.float32)


def repair_rings_fullframe(T_raw: np.ndarray, precomp: dict[str, Any], is_color: bool) -> np.ndarray:
    """Groove-safe interior-only over-range ring repair (NEVER bridges inter-panel seams)."""
    if not is_color or not precomp["polys"]:
        return T_raw.astype(np.float32)
    T_rep = T_raw.astype(np.float32).copy()
    for pe in precomp["polys"]:
        y0, y1, x0, x1 = pe["bbox"]
        y0p = max(0, y0 - 2)
        y1p = min(precomp["H"], y1 + 2)
        x0p = max(0, x0 - 2)
        x1p = min(precomp["W"], x1 + 2)
        sub_t = T_raw[y0p:y1p, x0p:x1p].astype(np.float32)
        m_er_full = np.zeros_like(sub_t, dtype=bool)
        oy0, oy1 = y0 - y0p, y1 - y0p
        ox0, ox1 = x0 - x0p, x1 - x0p
        m_er_full[oy0:oy1, ox0:ox1] = pe["m_ring"]
        if int(m_er_full.sum()) < 16:
            continue
        t_zero = np.where(m_er_full, sub_t, 0.0).astype(np.float32)
        t_cl = cv2.morphologyEx(t_zero, cv2.MORPH_CLOSE, ELLIPSE_17, borderType=cv2.BORDER_CONSTANT)
        dv = np.where(m_er_full & (t_cl >= 230.0), t_cl - sub_t, 0.0)
        if float(dv.max()) >= 22.0 and int((dv >= 18.0).sum()) >= 18:
            rep_core = m_er_full & (t_cl >= 230.0) & ((t_cl - sub_t) >= 15.0)
            rep_dil = (cv2.dilate(rep_core.astype(np.uint8), K3) > 0) & m_er_full
            sub_out = np.where(rep_dil, np.maximum(sub_t, 275.0), sub_t)
            T_rep[y0:y1, x0:x1][pe["m"]] = sub_out[oy0:oy1, ox0:ox1][pe["m"]]
    return T_rep


def build_4ch_fullframe(T_rep: np.ndarray, precomp: dict[str, Any]) -> np.ndarray:
    """Build (4, 512, 640) float32 normalized tensor [GlobalNorm, SmoothBG_Resid, FullPoly_PlaneResid, SeamMap]."""
    H, W = precomp["H"], precomp["W"]
    fg = precomp["fg"]
    fg_f = precomp["fg_f"]
    T_f = T_rep.astype(np.float32)

    fg_vals = T_f[fg]
    if fg_vals.size >= 16:
        q25, fg_med, q75 = np.quantile(fg_vals, [0.25, 0.50, 0.75])
        fg_iqr = max(float(q75 - q25) / 1.35, 10.0)
    else:
        fg_med, fg_iqr = float(T_f.mean()), 15.0

    # Ch0: Global thermal field
    ch0 = np.clip((T_f - fg_med) / fg_iqr, -4.0, 10.0) * fg_f

    # Ch1: Vignette-free foreground-normalized smooth-BG residual (sigma=35)
    num_bg = cv2.GaussianBlur(T_f * fg_f, (0, 0), 35.0)
    bg_35 = num_bg / precomp["den_bg"]
    ch1 = np.clip((T_f - bg_35) / fg_iqr, -5.0, 10.0) * fg_f

    # Ch2: Full-1.00-polygon within-panel trimmed-plane residual
    ch2 = np.zeros((H, W), dtype=np.float32)
    iqrs_loc = []
    planes_cache: list[tuple[dict[str, Any], np.ndarray, np.ndarray]] = []
    for pe in precomp["polys"]:
        y0, y1, x0, x1 = pe["bbox"]
        vals = T_f[y0:y1, x0:x1][pe["m"]]
        pl = _fit_trimmed_plane_fast(vals, pe["design"])
        dt = vals - pl
        if vals.size >= 12:
            lq1, lq3 = np.quantile(dt, [0.25, 0.75])
            iqrs_loc.append(float(lq3 - lq1))
        planes_cache.append((pe, dt, vals))
    loc_sig = max(float(np.median(iqrs_loc)) / 1.35 if iqrs_loc else fg_iqr, 8.0)
    for pe, dt, _ in planes_cache:
        y0, y1, x0, x1 = pe["bbox"]
        ch2[y0:y1, x0:x1][pe["m"]] = np.clip(dt / loc_sig, -4.0, 10.0)

    # Rescale channels gently to O(1) NN-friendly range while keeping tails crisp
    out = np.empty((4, H, W), dtype=np.float32)
    out[0] = ch0 * 0.25
    out[1] = ch1 * 0.25
    out[2] = ch2 * 0.25
    out[3] = precomp["ch3_seam"]
    return out


def compute_poly_diag_frame(T_rep: np.ndarray, precomp: dict[str, Any], is_color: bool) -> dict[str, np.ndarray]:
    """Compute clean vignette-free per-polygon physical diagnostics matching Rosetta Stone features."""
    n = precomp["n_polys"]
    keys = ("rmax", "rp95", "rmed", "rp10", "sp_int", "T_max", "T_p98", "T_p95", "T_med", "hot_a4", "ch0_p95")
    out = {k: np.zeros(n, dtype=np.float32) for k in keys}
    if n == 0:
        return out

    T_f = T_rep.astype(np.float32)
    fg_f = precomp["fg_f"]
    bg_35 = cv2.GaussianBlur(T_f * fg_f, (0, 0), 35.0) / precomp["den_bg"]
    resid = T_f - bg_35

    iqrs_loc = []
    dt_list: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
    for pe in precomp["polys"]:
        j = pe["idx"]
        y0, y1, x0, x1 = pe["bbox"]
        vals = T_f[y0:y1, x0:x1][pe["m_er"]]
        if vals.size < 4:
            vals = T_f[y0:y1, x0:x1][pe["m"]]
        rvals = resid[y0:y1, x0:x1][pe["m_er"]]
        if rvals.size < 4:
            rvals = resid[y0:y1, x0:x1][pe["m"]]
        # Plane on full m
        vals_m = T_f[y0:y1, x0:x1][pe["m"]]
        pl_m = _fit_trimmed_plane_fast(vals_m, pe["design"])
        dt_m = vals_m - pl_m
        if vals_m.size >= 12:
            lq1, lq3 = np.quantile(dt_m, [0.25, 0.75])
            iqrs_loc.append(float(lq3 - lq1))
        dt_list.append((j, vals, rvals, dt_m))

    sig_det = max(float(np.median(iqrs_loc)) / 1.35 if iqrs_loc else 8.0, 2.5)
    for j, vals, rvals, dt_m in dt_list:
        if vals.size == 0:
            continue
        p10, p50, p85, p95, p98 = np.percentile(vals, [10, 50, 85, 95, 98])
        rp10, r50, r95 = np.percentile(rvals, [10, 50, 95])
        ch0_loc = dt_m / sig_det
        out["T_max"][j] = float(vals.max())
        out["T_p98"][j] = float(p98)
        out["T_p95"][j] = float(p95)
        out["T_med"][j] = float(p50)
        out["sp_int"][j] = float(vals.max() - p85)
        out["rmax"][j] = float(rvals.max())
        out["rp95"][j] = float(r95)
        out["rmed"][j] = float(r50)
        out["rp10"][j] = float(rp10)
        out["hot_a4"][j] = float((ch0_loc > 4.0).mean())
        out["ch0_p95"][j] = float(np.percentile(ch0_loc, 95))
    return out


def build_all(refresh: bool = False) -> None:
    t0 = time.time()
    idx_path = ART11 / "v11_frame_index.pkl"
    if not refresh and idx_path.exists() and (ART11 / "tr_t_rep_512x640.npy").exists():
        gc.log("Reusing existing Step 1 artifacts in artifacts_v11")
        return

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
    with (ART8 / "v8_ctx135_meta.pkl").open("rb") as f:
        meta8 = pickle.load(f)

    t_tbl = meta7["t_tbl"]
    pal_bgr = meta7["pal_bgr"]
    by_key = {m["key"]: m for m in ds["train_frames"] + ds["test_frames"]}
    tr_keys = pack_ir["tr_keys"]
    te_keys = pack_ir["te_keys"]
    tr_slices = pack_ir["tr_slices"]
    te_slices = pack_ir["te_slices"]
    y_anom = pack_ir["y_anom"].astype(np.int32)
    row_groups = pack_ir["row_groups"]
    col_te = v4d["col_te"].astype(bool)

    N_tr, N_te = len(y_anom), len(col_te)
    assert len(tr_keys) == 1046 and len(te_keys) == 696

    # Allocate compact float16 T_rep caches & uint8 dual targets
    tr_t_rep = np.zeros((len(tr_keys), H_IR, W_IR), dtype=np.float16)
    te_t_rep = np.zeros((len(te_keys), H_IR, W_IR), dtype=np.float16)
    tr_targets = np.zeros((len(tr_keys), 2, H_IR, W_IR), dtype=np.uint8)

    tr_precomp: list[dict[str, Any]] = []
    te_precomp: list[dict[str, Any]] = []
    tr_gt_boxes: list[list[np.ndarray]] = []
    real_gt_bank: list[dict[str, Any]] = []

    tr_diag = {k: np.zeros(N_tr, dtype=np.float32) for k in ("rmax", "rp95", "rmed", "rp10", "sp_int", "T_max", "T_p98", "T_p95", "T_med", "hot_a4", "ch0_p95")}
    te_diag = {k: np.zeros(N_te, dtype=np.float32) for k in ("rmax", "rp95", "rmed", "rp10", "sp_int", "T_max", "T_p98", "T_p95", "T_med", "hot_a4", "ch0_p95")}

    gc.log(f"[Step 1] Precomputing {len(tr_keys)} Train IR frames, GT targets, and Real-GT Hotspot Bank...")
    bench_t = 0.0
    for fi, k in enumerate(tr_keys):
        rec = by_key[k]
        grp = str(rec["group"])
        fold_l = int(v4tf.LOGO_FOLD[grp])
        im = gc.read_im(rec["image"])
        gray = (0.299 * im[:, :, 2] + 0.587 * im[:, :, 1] + 0.114 * im[:, :, 0]).astype(np.float32)
        polys = oof_polys[k]
        pc = precompute_frame_geom(polys)
        tr_precomp.append(pc)
        tr_t_rep[fi] = gray.astype(np.float16)

        if fi < 40:
            tb = time.time()
            _ = build_4ch_fullframe(gray, pc)
            bench_t += time.time() - tb

        s, e = tr_slices[k]
        dg = compute_poly_diag_frame(gray, pc, is_color=False)
        for dk in tr_diag:
            tr_diag[dk][s:e] = dg[dk]

        # Build Target Ch0 (full GT hotspot polygon mask) & Ch1 (thermal core mask inside GT)
        gt_hs = [o for o in rec["evaluation_gt"] if o["label"] == "hotspot"]
        gt_boxes_f = []
        pmask = tr_targets[fi, 0]
        cmask = tr_targets[fi, 1]
        for o in gt_hs:
            pts = np.asarray(o["points"], dtype=np.float32)
            pts_i = np.round(pts).astype(np.int32)
            cv2.fillPoly(pmask, [pts_i], 1)
            gt_boxes_f.append(oriented_box_portrait(pts))

            # Compute panel-interior trimmed-plane residual inside this GT polygon
            x0 = max(0, int(np.floor(pts[:, 0].min())))
            y0 = max(0, int(np.floor(pts[:, 1].min())))
            x1 = min(W_IR, int(np.ceil(pts[:, 0].max())) + 1)
            y1 = min(H_IR, int(np.ceil(pts[:, 1].max())) + 1)
            if x1 <= x0 or y1 <= y0:
                continue
            loc = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
            cv2.fillPoly(loc, [np.round(pts - np.array([x0, y0], dtype=np.float32)).astype(np.int32)], 1)
            m = loc > 0
            if int(m.sum()) < 12:
                continue
            gx = np.linspace(-1.0, 1.0, x1 - x0, dtype=np.float32) if (x1 - x0) > 1 else np.zeros(1, dtype=np.float32)
            gy = np.linspace(-1.0, 1.0, y1 - y0, dtype=np.float32) if (y1 - y0) > 1 else np.zeros(1, dtype=np.float32)
            gxx, gyy = np.meshgrid(gx, gy)
            des = np.stack([np.ones_like(gxx[m]), gxx[m], gyy[m]], axis=-1).astype(np.float32)
            vals = gray[y0:y1, x0:x1][m]
            pl = _fit_trimmed_plane_fast(vals, des)
            dT_vec = np.maximum(vals - pl, 0.0)
            max_dT = float(dT_vec.max())
            thr_core = max(0.38 * max_dT, 12.0)
            core_loc = np.zeros_like(loc)
            core_bool = dT_vec >= thr_core
            if int(core_bool.sum()) < 4:
                q90 = float(np.percentile(dT_vec, 90.0))
                core_bool = dT_vec >= max(q90, 4.0)
            core_loc[m] = core_bool.astype(np.uint8)
            core_loc = (cv2.dilate(core_loc, K3, iterations=1) & loc)
            cmask[y0:y1, x0:x1] = np.maximum(cmask[y0:y1, x0:x1], core_loc)

            # Extract canonical 128x80 real-GT template for Copy-Paste augmentation
            # Store frame-level positive dT warped cleanly
            dT_sub = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
            dT_sub[m] = dT_vec
            dT_full = np.zeros((H_IR, W_IR), dtype=np.float32)
            dT_full[y0:y1, x0:x1] = dT_sub
            c_full = np.zeros((H_IR, W_IR), dtype=np.float32)
            c_full[y0:y1, x0:x1] = core_loc.astype(np.float32)

            ob = oriented_box_portrait(pts)
            M_tpl = cv2.getPerspectiveTransform(ob, DST_TPL)
            dT_tpl = cv2.warpPerspective(dT_full, M_tpl, (W_TPL, H_TPL), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            core_tpl = (cv2.warpPerspective(c_full, M_tpl, (W_TPL, H_TPL), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0) > 0.35).astype(np.uint8)
            peak_dT = float(dT_tpl.max())
            area_frac15 = float((dT_tpl >= 15.0).mean())
            if peak_dT >= 15.0 and area_frac15 >= 0.015:
                real_gt_bank.append({
                    "group": grp,
                    "fold_logo": fold_l,
                    "cause": gc.subtype(o["label"], o.get("reason")),
                    "delta_T": np.clip(dT_tpl, 0.0, 220.0).astype(np.float16),
                    "core": core_tpl,
                    "peak_dT": peak_dT,
                    "area_frac15": area_frac15,
                })
        tr_gt_boxes.append(gt_boxes_f)

    gc.log(f"[Bench] build_4ch_fullframe speed: {1000.0 * bench_t / 40.0:.2f} ms/frame")
    bank_by_fold = {f: sum(1 for x in real_gt_bank if x["fold_logo"] == f) for f in range(4)}
    gc.log(f"[Real-GT Bank] Kept {len(real_gt_bank)}/444 verified high-energy patches | per LOGO fold={bank_by_fold}")

    # Test IR (696 frames): 200 COLOR via T_arc + groove-safe ring repair, 496 MONO via gray
    te_is_color = np.zeros(len(te_keys), dtype=bool)
    for fi, k in enumerate(te_keys):
        s, e = te_slices[k]
        is_c = (e > s) and bool(col_te[s])
        te_is_color[fi] = is_c
        im = gc.read_im(by_key[k]["image"])
        T_raw = v7bt.to_tarc_map(im, t_tbl) if is_c else (0.299 * im[:, :, 2] + 0.587 * im[:, :, 1] + 0.114 * im[:, :, 0]).astype(np.float32)
        polys = te_polys[k]
        pc = precompute_frame_geom(polys)
        te_precomp.append(pc)
        T_rep = repair_rings_fullframe(T_raw, pc, is_color=is_c)
        te_t_rep[fi] = T_rep.astype(np.float16)
        dg = compute_poly_diag_frame(T_rep, pc, is_color=is_c)
        for dk in te_diag:
            te_diag[dk][s:e] = dg[dk]

    # SynVal (197 wide frames: G02, G06, G09, G12) matching meta8["val_keys"]
    val_keys = list(meta8["val_keys"])
    val_fi_map = {k: i for i, k in enumerate(tr_keys)}
    synval_t_rep = np.zeros((len(val_keys), H_IR, W_IR), dtype=np.float16)
    synval_frame_idx = np.array([val_fi_map[k] for k in val_keys], dtype=np.int32)
    for vi, k in enumerate(val_keys):
        s, e = tr_slices[k]
        cnt = e - s
        im = gc.read_im(by_key[k]["image"])
        pos_local = {j for j in range(cnt) if y_anom[s + j] == 1}
        im_deg = v6rp.degrade_wide_frame_clean(im, oof_polys[k], pos_local, pal_bgr, seed=2026 + vi)
        T_raw = v7bt.to_tarc_map(im_deg, t_tbl)
        pc = tr_precomp[val_fi_map[k]]
        T_rep = repair_rings_fullframe(T_raw, pc, is_color=True)
        synval_t_rep[vi] = T_rep.astype(np.float16)

    # Save arrays & metadata
    np.save(ART11 / "tr_t_rep_512x640.npy", tr_t_rep)
    np.save(ART11 / "te_t_rep_512x640.npy", te_t_rep)
    np.save(ART11 / "synval_t_rep_512x640.npy", synval_t_rep)
    np.save(ART11 / "tr_targets_512x640.npy", tr_targets)

    # Verify NaN/Inf
    assert np.isfinite(tr_t_rep).all() and np.isfinite(te_t_rep).all() and np.isfinite(synval_t_rep).all()

    with (ART11 / "v11_real_gt_bank.pkl").open("wb") as f:
        pickle.dump(real_gt_bank, f, protocol=pickle.HIGHEST_PROTOCOL)
    with (ART11 / "v11_phys_diag.pkl").open("wb") as f:
        pickle.dump({"tr_diag": tr_diag, "te_diag": te_diag}, f, protocol=pickle.HIGHEST_PROTOCOL)
    with idx_path.open("wb") as f:
        pickle.dump({
            "tr_keys": tr_keys,
            "te_keys": te_keys,
            "tr_slices": tr_slices,
            "te_slices": te_slices,
            "tr_groups": [str(by_key[k]["group"]) for k in tr_keys],
            "tr_folds": [int(v4tf.LOGO_FOLD[str(by_key[k]["group"])]) for k in tr_keys],
            "te_is_color": te_is_color,
            "tr_precomp": tr_precomp,
            "te_precomp": te_precomp,
            "tr_gt_boxes": tr_gt_boxes,
            "val_keys": val_keys,
            "synval_frame_idx": synval_frame_idx,
            "val_tr_indices": meta8["val_tr_indices"],
            "y_val": meta8["y_val"],
            "groups_val": meta8["groups_val"],
            "t_tbl": t_tbl,
            "pal_bgr": pal_bgr,
            "y_anom": y_anom,
            "row_groups": row_groups,
            "col_te": col_te,
        }, f, protocol=pickle.HIGHEST_PROTOCOL)

    # Sanity visual check: 2 frames (G02 pos train + test_280 COLOR with shadow)
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    g02_fi = next(i for i, k in enumerate(tr_keys) if by_key[k]["group"] == "G02" and tr_targets[i, 0].max() > 0)
    t280_fi = next(i for i, k in enumerate(te_keys) if "test_280" in k)

    def _vis_4ch(ch4: np.ndarray, title: str, tgt: np.ndarray | None = None) -> np.ndarray:
        panels = []
        names = ["Ch0_Global", "Ch1_BG35_NoVig", "Ch2_Plane1.0", "Ch3_Seam"]
        for c in range(4):
            v = ch4[c]
            if c < 3:
                # Map [-1.0, +2.0] (which is -4..+8 sigma) to [0, 255] INFERNO
                u8 = np.clip(np.round((v + 1.0) / 3.0 * 255.0), 0, 255).astype(np.uint8)
                col = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)
            else:
                u8 = np.clip(np.round(v * 255.0), 0, 255).astype(np.uint8)
                col = cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)
            if tgt is not None and c == 0:
                cnt0, _ = cv2.findContours(tgt[0], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cnt1, _ = cv2.findContours(tgt[1], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(col, cnt0, -1, (0, 255, 0), 2)
                cv2.drawContours(col, cnt1, -1, (255, 255, 0), 1)
            sm = cv2.resize(col, (320, 256))
            cv2.putText(sm, f"{title} {names[c]}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            panels.append(sm)
        return np.hstack(panels)

    c_tr = build_4ch_fullframe(tr_t_rep[g02_fi], tr_precomp[g02_fi])
    c_te = build_4ch_fullframe(te_t_rep[t280_fi], te_precomp[t280_fi])
    row1 = _vis_4ch(c_tr, Path(tr_keys[g02_fi]).stem, tr_targets[g02_fi])
    row2 = _vis_4ch(c_te, "test_280", None)
    sanity_p = SCRATCH_DIR / "v11_step1_4ch_sanity.jpg"
    cv2.imencode(".jpg", np.vstack([row1, row2]), [int(cv2.IMWRITE_JPEG_QUALITY), 88])[1].tofile(str(sanity_p))

    gc.log(
        f"[Step 1 DONE in {time.time()-t0:.1f}s] Saved caches in {ART11} | sanity={sanity_p}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    build_all(refresh=args.refresh)
