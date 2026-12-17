"""V11 Step B1: Build 5-Channel 2.40x Wide-Context 192x144 Scale-Invariant Tensors."""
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
V11_DIR = Path(__file__).resolve().parent
for _p in (str(CODE_DIR), str(V11_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

import gemini_common as gc
import v11_build_fullframe_data as v11d

ART8 = CODE_DIR / "artifacts_v8"
ART11 = CODE_DIR / "artifacts_v11"
ART11.mkdir(parents=True, exist_ok=True)
SCRATCH_DIR = (Path(__file__).resolve().parents[3] / "產出" / "gemini" / "audit_scratch")

H_W, W_W = 192, 144
EXPAND_W = 2.40
C0_LO, C0_HI = -4.0, 12.0
C12_LO, C12_HI = -3.0, 12.0
DST_W = np.array([[0, 0], [W_W - 1, 0], [W_W - 1, H_W - 1], [0, H_W - 1]], dtype=np.float32)
K3 = np.ones((3, 3), dtype=np.uint8)

_GX, _GY = np.meshgrid(np.linspace(-1.0, 1.0, W_W, dtype=np.float32), np.linspace(-1.0, 1.0, H_W, dtype=np.float32))
_PLANE_DESIGN_W = np.stack([np.ones_like(_GX), _GX, _GY], axis=-1).reshape(-1, 3)
_PLANE_RIDGE_W = np.diag([1e-3, 1e-2, 1e-2]).astype(np.float32)


def _fit_trimmed_plane_w(w: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    v = w[valid_mask]
    if v.size < 24:
        return np.full((H_W, W_W), float(np.median(w)), dtype=np.float32)
    q15, q85 = np.quantile(v, [0.15, 0.85])
    trim = valid_mask & (w >= q15) & (w <= q85)
    if int(trim.sum()) < 16:
        trim = valid_mask
    fm = trim.ravel()
    A = _PLANE_DESIGN_W[fm]
    coef = np.linalg.solve(A.T @ A + _PLANE_RIDGE_W, A.T @ w.ravel()[fm])
    return (_PLANE_DESIGN_W @ coef).reshape(H_W, W_W).astype(np.float32)


def extract_widectx240_frame(
    T_rep: np.ndarray,
    pc: dict[str, Any],
    polys: list[list[list[float]]],
    is_color_frame: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract (n, 192, 144, 5) uint8 [BG35_NoVig, Plane1.0, 8NN_Rsp, FullTargetMask, NbrPanelsMask]."""
    n = len(polys)
    if n == 0:
        return np.empty((0, H_W, W_W, 5), dtype=np.uint8), np.empty(0, dtype=np.float32)

    T_rep_f = T_rep.astype(np.float32)
    T_raw_f = np.minimum(T_rep_f, 255.0)
    fg_f = pc["fg_f"]
    fg_er_f = pc["fg_er"].astype(np.float32)
    bg_35 = cv2.GaussianBlur(T_raw_f * fg_f, (0, 0), 35.0) / pc["den_bg"]
    r_bg35_full = (T_rep_f - bg_35) * fg_f

    w_raw = np.empty((n, H_W, W_W), dtype=np.float32)
    w_rep = np.empty((n, H_W, W_W), dtype=np.float32)
    w_bg = np.empty((n, H_W, W_W), dtype=np.float32)
    planes = np.empty((n, H_W, W_W), dtype=np.float32)
    m_tgt = np.zeros((n, H_W, W_W), dtype=np.uint8)
    m_nbr = np.zeros((n, H_W, W_W), dtype=np.uint8)
    fg_w = np.zeros((n, H_W, W_W), dtype=bool)
    vms = np.zeros((n, H_W, W_W), dtype=bool)
    meds = np.zeros(n, dtype=np.float32)
    iqrs = np.zeros(n, dtype=np.float32)
    cxs = np.zeros(n, dtype=np.float32)
    cys = np.zeros(n, dtype=np.float32)

    for j, pts in enumerate(polys):
        arr_pts = np.asarray(pts, dtype=np.float32)
        cxs[j] = float(arr_pts[:, 0].mean())
        cys[j] = float(arr_pts[:, 1].mean())
        box = v11d.oriented_box_portrait(arr_pts)
        c = box.mean(axis=0)
        box_exp = (c + EXPAND_W * (box - c)).astype(np.float32)
        M = cv2.getPerspectiveTransform(box_exp, DST_W)
        area = max(float(cv2.contourArea(arr_pts)), 1.0)
        flag = cv2.INTER_AREA if area > 90 * 65 else cv2.INTER_LINEAR

        wr = cv2.warpPerspective(T_raw_f, M, (W_W, H_W), flags=flag, borderMode=cv2.BORDER_REPLICATE)
        wp = cv2.warpPerspective(T_rep_f, M, (W_W, H_W), flags=flag, borderMode=cv2.BORDER_REPLICATE)
        wb = cv2.warpPerspective(r_bg35_full, M, (W_W, H_W), flags=flag, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        fw = cv2.warpPerspective(fg_f, M, (W_W, H_W), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0) > 0.55
        nbr_er = cv2.warpPerspective(fg_er_f, M, (W_W, H_W), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0) > 0.45
        if int(fw.sum()) < 48:
            fw[:] = True

        w_raw[j] = wr
        w_rep[j] = wp
        w_bg[j] = wb
        fg_w[j] = fw

        # Full 1.00 un-shrunk target polygon mask (preserves edge/corner hotspots!)
        pts_w = cv2.perspectiveTransform(arr_pts.reshape(1, -1, 2), M)[0]
        mj = np.zeros((H_W, W_W), dtype=np.uint8)
        cv2.fillPoly(mj, [np.round(pts_w).astype(np.int32)], 1)
        if int(mj.sum()) < 16:
            box_w = cv2.perspectiveTransform(box.reshape(1, -1, 2), M)[0]
            cv2.fillPoly(mj, [np.round(box_w).astype(np.int32)], 1)
        m_tgt[j] = mj
        m_dil = cv2.dilate(mj, K3, iterations=1) > 0
        m_nbr[j] = (nbr_er & (~m_dil)).astype(np.uint8)

        vm = (mj > 0) & fw
        if int(vm.sum()) < 16:
            vm = mj > 0
        vms[j] = vm
        meds[j] = float(np.median(wr[vm]))

        pl = _fit_trimmed_plane_w(wr, vm)
        planes[j] = pl
        dt = wr - pl
        q1, q3 = np.quantile(dt[vm], [0.25, 0.75])
        iqrs[j] = float(q3 - q1)

    sig_det = max(float(np.median(iqrs)) / 1.35, 1.2)
    tens = np.empty((n, H_W, W_W, 5), dtype=np.uint8)
    pk_rdet = np.zeros(n, dtype=np.float32)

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
            kr = np.full((H_W, W_W), meds[j], dtype=np.float32)
            sig_raw = sig_det

        r_bg = w_bg[j]
        r_det = w_rep[j] - planes[j]
        r_sp = w_rep[j] - kr

        if is_color_frame:
            h_scale = float(np.clip((255.0 - meds[j]) / 100.0, 0.62, 1.0))
            inv_sqrt_h = 1.0 / np.sqrt(h_scale)
            r_bg = np.where(r_bg > 0.0, r_bg * inv_sqrt_h, r_bg)
            r_det = np.where(r_det > 0.0, r_det * inv_sqrt_h, r_det)
            r_sp = np.where(r_sp > 0.0, r_sp * inv_sqrt_h, r_sp)

        fw = fg_w[j]
        ch0 = np.where(fw, r_bg / sig_det, 0.0).astype(np.float32)
        ch1 = np.where(fw, r_det / sig_det, 0.0).astype(np.float32)
        ch2 = np.where(fw, r_sp / sig_raw, 0.0).astype(np.float32)

        in_vals = ch1[vms[j]]
        if in_vals.size >= 16:
            pk_rdet[j] = float(np.mean(np.sort(in_vals)[-16:]))
        elif in_vals.size > 0:
            pk_rdet[j] = float(np.mean(in_vals))

        tens[j, :, :, 0] = np.clip(np.round((ch0 - C0_LO) / (C0_HI - C0_LO) * 255.0), 0.0, 255.0).astype(np.uint8)
        tens[j, :, :, 1] = np.clip(np.round((ch1 - C12_LO) / (C12_HI - C12_LO) * 255.0), 0.0, 255.0).astype(np.uint8)
        tens[j, :, :, 2] = np.clip(np.round((ch2 - C12_LO) / (C12_HI - C12_LO) * 255.0), 0.0, 255.0).astype(np.uint8)
        tens[j, :, :, 3] = m_tgt[j] * 255
        tens[j, :, :, 4] = m_nbr[j] * 255

    return tens, pk_rdet


def build_all(refresh: bool = False) -> None:
    t0 = time.time()
    tr_p = ART11 / "v11_wctx_tr.npy"
    te_p = ART11 / "v11_wctx_te.npy"
    val_p = ART11 / "v11_wctx_val.npy"
    if not refresh and tr_p.exists() and te_p.exists() and val_p.exists() and (ART11 / "v11_wctx_meta.pkl").exists():
        gc.log("Reusing cached V11 WideCtx240 tensors")
        return

    with (ART11 / "v11_frame_index.pkl").open("rb") as f:
        idx = pickle.load(f)
    with (gc.ART_DIR / "oof_polygons_v1.pkl").open("rb") as f:
        oof_polys = pickle.load(f)
    with (gc.ART_DIR / "test_polygons_v1.pkl").open("rb") as f:
        te_polys = pickle.load(f)

    tr_t = np.load(ART11 / "tr_t_rep_512x640.npy", mmap_mode="r")
    te_t = np.load(ART11 / "te_t_rep_512x640.npy", mmap_mode="r")
    sv_t = np.load(ART11 / "synval_t_rep_512x640.npy", mmap_mode="r")

    tr_keys, te_keys = idx["tr_keys"], idx["te_keys"]
    tr_slices, te_slices = idx["tr_slices"], idx["te_slices"]
    tr_pc, te_pc = idx["tr_precomp"], idx["te_precomp"]
    te_is_color = idx["te_is_color"]
    y_anom, row_groups = idx["y_anom"], idx["row_groups"]
    val_keys, synval_fi = idx["val_keys"], idx["synval_frame_idx"]
    y_val = idx["y_val"]

    N_tr = len(y_anom)
    N_te = sum(te_slices[k][1] - te_slices[k][0] for k in te_keys)
    N_sv = len(y_val)

    gc.log(f"[WideCtx240] Building Train ({N_tr}), Test ({N_te}), SynVal ({N_sv}) at ({H_W}x{W_W}x5, expand={EXPAND_W})...")

    # Stream directly to disk via open_memmap so RAM footprint stays tiny!
    mm_tr = np.lib.format.open_memmap(tr_p, mode="w+", dtype=np.uint8, shape=(N_tr, H_W, W_W, 5))
    tr_pk = np.zeros(N_tr, dtype=np.float32)
    for fi, k in enumerate(tr_keys):
        s, e = tr_slices[k]
        if e <= s:
            continue
        u8, pk = extract_widectx240_frame(tr_t[fi], tr_pc[fi], oof_polys[k], is_color_frame=False)
        mm_tr[s:e] = u8
        tr_pk[s:e] = pk
        if (fi + 1) % 250 == 0:
            gc.log(f"  Train frames: {fi+1}/{len(tr_keys)} ({time.time()-t0:.1f}s)")
    mm_tr.flush()
    del mm_tr

    mm_te = np.lib.format.open_memmap(te_p, mode="w+", dtype=np.uint8, shape=(N_te, H_W, W_W, 5))
    te_pk = np.zeros(N_te, dtype=np.float32)
    for fi, k in enumerate(te_keys):
        s, e = te_slices[k]
        if e <= s:
            continue
        u8, pk = extract_widectx240_frame(te_t[fi], te_pc[fi], te_polys[k], is_color_frame=bool(te_is_color[fi]))
        mm_te[s:e] = u8
        te_pk[s:e] = pk
        if (fi + 1) % 200 == 0:
            gc.log(f"  Test frames:  {fi+1}/{len(te_keys)} ({time.time()-t0:.1f}s)")
    mm_te.flush()
    del mm_te

    mm_sv = np.lib.format.open_memmap(val_p, mode="w+", dtype=np.uint8, shape=(N_sv, H_W, W_W, 5))
    sv_pk = np.zeros(N_sv, dtype=np.float32)
    cur = 0
    for vi, k in enumerate(val_keys):
        fi = int(synval_fi[vi])
        s, e = tr_slices[k]
        cnt = e - s
        u8, pk = extract_widectx240_frame(sv_t[vi], tr_pc[fi], oof_polys[k], is_color_frame=True)
        mm_sv[cur : cur + cnt] = u8
        sv_pk[cur : cur + cnt] = pk
        cur += cnt
    assert cur == N_sv
    mm_sv.flush()
    del mm_sv

    # Log 1D peak AP check + render 3-case sanity montage
    g2_ap = average_precision_score(y_anom[row_groups == "G02"], tr_pk[row_groups == "G02"])
    g4_ap = average_precision_score(y_anom[row_groups == "G04"], tr_pk[row_groups == "G04"])
    sv_ap = average_precision_score(y_val, sv_pk)
    gc.log(f"[WideCtx240] 1D r_det_top16 AP: Train={average_precision_score(y_anom, tr_pk):.4f} (G02={g2_ap:.4f} G04={g4_ap:.4f}) | SynVal={sv_ap:.4f}")

    # Sanity visual montage: test_280:79 (shadow), test_644:32 (bleed), test_310:77 (edge spike), test_309:26 (edge spike)
    te_mm = np.load(te_p, mmap_mode="r")
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    targets_vis = [("test/IR/image/test_280.jpg", 79, "280:79 SHADOW"),
                   ("test/IR/image/test_644.jpg", 32, "644:32 BLEED"),
                   ("test/IR/image/test_310.jpg", 77, "310:77 EDGE"),
                   ("test/IR/image/test_309.jpg", 26, "309:26 EDGE")]
    rows = []
    for fk, li, lbl in targets_vis:
        s, e = te_slices[fk]
        if s + li >= e:
            continue
        arr = te_mm[s + li]
        tiles = []
        cnames = ["Ch0_BG35", "Ch1_Pln1", "Ch2_8NN", "Ch3_Tgt1", "Ch4_Nbr"]
        for c in range(5):
            if c < 3:
                col = cv2.applyColorMap(arr[:, :, c], cv2.COLORMAP_INFERNO)
            else:
                col = cv2.cvtColor(arr[:, :, c], cv2.COLOR_GRAY2BGR)
            cv2.putText(col, f"{lbl} {cnames[c]}", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1)
            tiles.append(col)
        rows.append(np.hstack(tiles))
    sanity_p = SCRATCH_DIR / "v11_stepB_wctx240_sanity.jpg"
    if rows:
        cv2.imencode(".jpg", np.vstack(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 90])[1].tofile(str(sanity_p))

    with (ART11 / "v11_wctx_meta.pkl").open("wb") as f:
        pickle.dump({"tr_pk": tr_pk, "te_pk": te_pk, "sv_pk": sv_pk, "sanity_path": str(sanity_p)}, f, protocol=pickle.HIGHEST_PROTOCOL)
    gc.log(f"[WideCtx240 DONE in {time.time()-t0:.1f}s] -> {sanity_p}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    build_all(refresh=args.refresh)
