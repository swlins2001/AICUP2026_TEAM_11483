"""V6 Step 1 (Revised): Build Clean R_pure V4-Scale Tensors for Test COLOR & Clean Synthetic Ironbow Holdout."""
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
for _p in (str(CODE_DIR), str(V4_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

import gemini_common as gc
import v4_features as v4fe

ART4 = CODE_DIR / "artifacts_v4"
ART6 = CODE_DIR / "artifacts_v6"
ART6.mkdir(parents=True, exist_ok=True)

H4, W4 = v4fe.H4, v4fe.W4  # 128, 80
K5 = np.ones((5, 5), np.uint8)
DST_V4 = np.array([[0, 0], [W4 - 1, 0], [W4 - 1, H4 - 1], [0, H4 - 1]], dtype=np.float32)


def poly_to_quad_aligned(pts: list[list[float]]) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float32)
    box = cv2.boxPoints(cv2.minAreaRect(arr))
    ys = np.argsort(box[:, 1])
    top = box[ys[:2]]
    bot = box[ys[2:]]
    tl, tr = top[np.argsort(top[:, 0])]
    bl, br = bot[np.argsort(bot[:, 0])]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def repair_enclosed_rings(im_bgr: np.ndarray, wh_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Strict 4-cardinal-side enclosed desaturated isotherm core detector."""
    w210 = wh_raw >= 210.0
    B = im_bgr[:, :, 0].astype(np.float32)
    G = im_bgr[:, :, 1].astype(np.float32)
    R = im_bgr[:, :, 2].astype(np.float32)
    mx = np.maximum(np.maximum(R, G), B)
    mn = np.minimum(np.minimum(R, G), B)
    cand = (~w210) & ((mx - mn) < 45.0) & (mx > 105.0)
    if not np.any(cand):
        return np.zeros(wh_raw.shape, dtype=bool), wh_raw

    H, W = w210.shape
    has_u = np.zeros((H, W), dtype=bool)
    has_d = np.zeros((H, W), dtype=bool)
    has_l = np.zeros((H, W), dtype=bool)
    has_r = np.zeros((H, W), dtype=bool)
    for d in range(1, 6):
        has_u[d:, :] |= w210[:-d, :]
        has_d[:-d, :] |= w210[d:, :]
        has_l[:, d:] |= w210[:, :-d]
        has_r[:, :-d] |= w210[:, d:]

    ring_core = cand & has_u & has_d & has_l & has_r
    wh_out = np.where(ring_core, 255.0, wh_raw).astype(np.float32)
    return ring_core, wh_out


def extract_rpure_frame_v6(
    im_bgr: np.ndarray,
    polys: list[list[list[float]]],
    cube: np.ndarray,
    shrink: float = 0.92,
    use_ring_repair: bool = True,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Extract clean R_pure mapped directly to exact V4 [-3, +12] sigma scale."""
    n = len(polys)
    if n == 0:
        return np.empty((0, H4, W4, 3), dtype=np.uint8), {
            "g_med": np.empty(0, np.float32),
            "rw_top16": np.empty(0, np.float32),
            "rt_top16": np.empty(0, np.float32),
            "rsig_max": np.empty(0, np.float32),
            "ring_px": np.empty(0, np.int32),
        }

    B = im_bgr[:, :, 0].astype(np.float32)
    G = im_bgr[:, :, 1].astype(np.float32)
    R = im_bgr[:, :, 2].astype(np.float32)
    wh_raw = np.where((R > 175.0) & (G > 135.0), np.minimum(np.minimum(R, G), B), 0.0).astype(np.float32)
    T = v4fe.invert_palette(im_bgr, cube)
    gray = 0.299 * R + 0.587 * G + 0.114 * B

    if use_ring_repair:
        ring_core, wh = repair_enclosed_rings(im_bgr, wh_raw)
        if np.any(ring_core):
            T = np.where(ring_core, 260.0, T).astype(np.float32)
    else:
        ring_core = np.zeros(wh_raw.shape, dtype=bool)
        wh = wh_raw

    Lw = np.empty((n, H4, W4), dtype=np.float32)
    Lt = np.empty((n, H4, W4), dtype=np.float32)
    g_med = np.empty(n, dtype=np.float32)
    ring_px = np.zeros(n, dtype=np.int32)

    rc_f = ring_core.astype(np.float32)
    for j, pts in enumerate(polys):
        q = poly_to_quad_aligned(pts)
        c = q.mean(axis=0, keepdims=True)
        qs = (c + (q - c) * shrink).astype(np.float32)
        area = max(float(cv2.contourArea(qs)), 1.0)
        flag = cv2.INTER_AREA if area > H4 * W4 else cv2.INTER_LINEAR
        M = cv2.getPerspectiveTransform(qs, DST_V4)
        wp = cv2.warpPerspective(wh, M, (W4, H4), flags=flag, borderMode=cv2.BORDER_REPLICATE)
        tp = cv2.warpPerspective(T, M, (W4, H4), flags=flag, borderMode=cv2.BORDER_REPLICATE)
        gp = cv2.warpPerspective(gray, M, (W4, H4), flags=flag, borderMode=cv2.BORDER_REPLICATE)
        g_med[j] = float(np.median(gp))
        if np.any(ring_core):
            rp = cv2.warpPerspective(rc_f, M, (W4, H4), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            ring_px[j] = int((rp[4:-4, 4:-4] > 0.3).sum())

        Lw[j] = cv2.GaussianBlur(np.maximum(0.0, wp - cv2.GaussianBlur(wp, (0, 0), 14.0)), (3, 3), 0.8)
        Lt[j] = cv2.GaussianBlur(np.maximum(0.0, tp - cv2.GaussianBlur(tp, (0, 0), 14.0)), (3, 3), 0.8)

    if n >= 8:
        tmpl_w = cv2.dilate(np.percentile(Lw, 75.0, axis=0).astype(np.float32), K5)
        tmpl_t = cv2.dilate(np.percentile(Lt, 75.0, axis=0).astype(np.float32), K5)
    else:
        tmpl_w = np.zeros((H4, W4), dtype=np.float32)
        tmpl_t = np.zeros((H4, W4), dtype=np.float32)

    Rw = np.maximum(0.0, Lw - tmpl_w[None])
    Rt = np.maximum(0.0, Lt - tmpl_t[None])
    R_sig = np.maximum(Rw / 18.0, Rt / 11.0)

    rw_in = Rw[:, 4:-4, 4:-4].reshape(n, -1)
    rt_in = Rt[:, 4:-4, 4:-4].reshape(n, -1)
    rw_top16 = np.mean(np.sort(rw_in, axis=1)[:, -16:], axis=1).astype(np.float32)
    rt_top16 = np.mean(np.sort(rt_in, axis=1)[:, -16:], axis=1).astype(np.float32)
    rsig_max = R_sig[:, 4:-4, 4:-4].max(axis=(1, 2)).astype(np.float32)

    st = np.stack([R_sig, 0.85 * R_sig, R_sig], axis=-1)
    u8 = np.round(np.clip((st - v4fe.Q_LO) / (v4fe.Q_HI - v4fe.Q_LO) * 255.0, 0.0, 255.0)).astype(np.uint8)
    return u8, {
        "g_med": g_med,
        "rw_top16": rw_top16,
        "rt_top16": rt_top16,
        "rsig_max": rsig_max,
        "ring_px": ring_px,
    }


def degrade_wide_frame_clean(
    im_gray_bgr: np.ndarray,
    polys: list[list[list[float]]],
    pos_local_set: set[int],
    pal_u8: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Clean realistic Ironbow wide-field degradation (centered vignetting + edge strip + jbox + +-0.5px jitter -> LUT -> JPEG q=85)."""
    rng = np.random.default_rng(seed)
    h, w = im_gray_bgr.shape[:2]
    fg = im_gray_bgr.max(2) > 12
    t = cv2.cvtColor(im_gray_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if int(fg.sum()) < 20 or len(polys) == 0:
        return im_gray_bgr.copy()

    _, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = xx / float(max(w - 1, 1))
    col_ramp = 75.0 * (xn - 0.5)
    cur_med = float(np.median(t[fg]))
    target_med = float(rng.uniform(140.0, 175.0))
    t_mod = np.clip(t + col_ramp + (target_med - cur_med), 0.0, 224.0)

    # Recurring left-edge strip + bottom-center jbox on EVERY panel (subtle +-0.5px natural jitter)
    art = np.zeros((h, w), dtype=np.float32)
    src_p = np.array([[0, 0], [W4 - 1, 0], [W4 - 1, H4 - 1], [0, H4 - 1]], dtype=np.float32)
    strip = np.zeros((H4, W4), dtype=np.float32)
    sw = int(rng.integers(5, 9))
    strip[3:-3, :sw] = float(rng.uniform(18.0, 34.0))
    cv2.circle(strip, (int(0.50 * W4), int(0.92 * H4)), 3, float(rng.uniform(16.0, 30.0)), -1)

    for pts in polys:
        q = poly_to_quad_aligned(pts)
        q_jit = q + rng.uniform(-0.5, 0.5, size=(4, 2)).astype(np.float32)
        Minv = cv2.getPerspectiveTransform(src_p, q_jit)
        back = cv2.warpPerspective(strip, Minv, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        art = np.maximum(art, back)

    t_syn = np.minimum(t_mod + art, 228.0)
    for j in pos_local_set:
        pts = np.round(np.asarray(polys[j], dtype=np.float32)).astype(np.int32)
        pm = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(pm, [pts], 1)
        ys, xs = np.where(pm > 0)
        if len(ys) > 5:
            loc = t[ys, xs] - float(np.median(t[ys, xs]))
            boost = np.maximum(0.0, loc - 12.0) * 1.65
            t_syn[ys, xs] = np.maximum(t_syn[ys, xs], np.clip(t_mod[ys, xs] + boost, 0.0, 255.0))

    t_u8 = np.clip(t_syn, 0.0, 255.0).astype(np.uint8)
    t_u8[~fg] = 0
    bgr_syn = pal_u8[t_u8]
    bgr_syn[~fg] = 0
    ok, enc = cv2.imencode(".jpg", bgr_syn, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def build_all(refresh: bool = False, val_only: bool = False) -> dict[str, Any]:
    meta_path = ART6 / "v6_rpure_meta.pkl"
    col_ten_path = ART6 / "v6_col_rpure_tensors.npy"
    val_ten_path = ART6 / "v6_ironbow_clean_val_tensors.npy"
    if not refresh and not val_only and meta_path.exists() and col_ten_path.exists() and val_ten_path.exists():
        gc.log("Reusing cached V6 R_pure tensors & clean Ironbow val benchmark")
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
    with (gc.ART_DIR / "flight_graphs_v1.pkl").open("rb") as f:
        graphs = pickle.load(f)
    with (ART4 / "v4_ir_data.pkl").open("rb") as f:
        v4d = pickle.load(f)

    pal = v4d["pal"]
    pal_u8 = np.clip(np.round(pal), 0, 255).astype(np.uint8)
    cube = v4fe.build_palette_cube(pal)
    by_key = {m["key"]: m for m in ds["train_frames"] + ds["test_frames"]}

    te_keys = pack_ir["te_keys"]
    te_slices = pack_ir["te_slices"]
    col_te = v4d["col_te"].astype(bool)
    diag_keys = ("g_med", "rw_top16", "rt_top16", "rsig_max", "ring_px")

    if val_only and meta_path.exists() and col_ten_path.exists():
        with meta_path.open("rb") as f:
            old_meta = pickle.load(f)
        use_ring = bool(old_meta["use_ring_repair"])
        ring_panels_check = int(old_meta["ring_panels_raw"])
        col_idx = old_meta["col_idx"]
        col_diag = old_meta["col_diag"]
        gc.log(f"[val-only] Reusing {col_ten_path.name} ({len(col_idx)} COLOR panels, use_ring_repair={use_ring})")
    else:
        ring_panels_check = 0
        for k in te_keys:
            s, e = te_slices[k]
            if e > s and bool(col_te[s]):
                im = gc.read_im(by_key[k]["image"])
                B, G, R = im[:, :, 0].astype(np.float32), im[:, :, 1].astype(np.float32), im[:, :, 2].astype(np.float32)
                wh_raw = np.where((R > 175.0) & (G > 135.0), np.minimum(np.minimum(R, G), B), 0.0).astype(np.float32)
                rc, _ = repair_enclosed_rings(im, wh_raw)
                if np.any(rc):
                    rc_u8 = rc.astype(np.uint8)
                    H, W = rc_u8.shape
                    for pts_l in te_polys[k]:
                        pts = np.round(np.asarray(pts_l, dtype=np.float32)).astype(np.int32)
                        x0, y0 = max(0, int(pts[:, 0].min())), max(0, int(pts[:, 1].min()))
                        x1, y1 = min(W, int(pts[:, 0].max()) + 1), min(H, int(pts[:, 1].max()) + 1)
                        if x1 > x0 and y1 > y0 and np.any(rc_u8[y0:y1, x0:x1]):
                            ring_panels_check += 1

        use_ring = ring_panels_check <= 800
        gc.log(f"[Ring Guard Check] Test COLOR panels with strict 4-side enclosed ring pixels = {ring_panels_check}/16390 -> use_ring_repair={use_ring}")
        if not use_ring:
            gc.log("WARNING: ring_panels_check > 800, disabling ring repair to keep pure wh_raw.")

        col_idx = np.flatnonzero(col_te)
        col_tens = np.empty((len(col_idx), H4, W4, 3), dtype=np.uint8)
        col_diag = {dk: np.zeros(len(col_idx), dtype=np.float32 if dk != "ring_px" else np.int32) for dk in diag_keys}

        pos_cur = 0
        for k in te_keys:
            s, e = te_slices[k]
            if e == s or not bool(col_te[s]):
                continue
            im = gc.read_im(by_key[k]["image"])
            u8, dg = extract_rpure_frame_v6(im, te_polys[k], cube, shrink=0.92, use_ring_repair=use_ring)
            cnt = e - s
            col_tens[pos_cur : pos_cur + cnt] = u8
            for dk in diag_keys:
                col_diag[dk][pos_cur : pos_cur + cnt] = dg[dk]
            pos_cur += cnt
        assert pos_cur == len(col_idx)
        np.save(col_ten_path, col_tens)
        gc.log(f"[Test COLOR] Saved {col_ten_path.name} shape={col_tens.shape}, ring_px>0 panels={int((col_diag['ring_px']>0).sum())}")

    # Extract Clean Synthetic Ironbow Wide-Field Holdout (G02 + G06 + G09 + G12)
    wide_val_groups = {"G02", "G06", "G09", "G12"}
    val_keys = [k for k in pack_ir["tr_keys"] if by_key[k]["group"] in wide_val_groups and pack_ir["tr_slices"][k][1] > pack_ir["tr_slices"][k][0]]
    y_anom = pack_ir["y_anom"].astype(np.int32)
    val_nrows = sum(pack_ir["tr_slices"][k][1] - pack_ir["tr_slices"][k][0] for k in val_keys)
    val_tens = np.empty((val_nrows, H4, W4, 3), dtype=np.uint8)
    val_diag = {dk: np.zeros(val_nrows, dtype=np.float32 if dk != "ring_px" else np.int32) for dk in diag_keys}
    val_tr_indices = np.zeros(val_nrows, dtype=np.int64)
    val_slices: dict[str, tuple[int, int]] = {}
    tr_row_to_val: dict[int, int] = {}

    cur = 0
    for fi_v, k in enumerate(val_keys):
        s, e = pack_ir["tr_slices"][k]
        cnt = e - s
        val_slices[k] = (cur, cur + cnt)
        for j in range(cnt):
            val_tr_indices[cur + j] = s + j
            tr_row_to_val[s + j] = cur + j
        im = gc.read_im(by_key[k]["image"])
        pos_local = {j for j in range(cnt) if y_anom[s + j] == 1}
        im_deg = degrade_wide_frame_clean(im, oof_polys[k], pos_local, pal_u8, seed=2026 + fi_v)
        u8, dg = extract_rpure_frame_v6(im_deg, oof_polys[k], cube, shrink=0.92, use_ring_repair=use_ring)
        val_tens[cur : cur + cnt] = u8
        for dk in diag_keys:
            val_diag[dk][cur : cur + cnt] = dg[dk]
        cur += cnt

    def _remap(trks: list[list[int]]) -> list[list[int]]:
        out_t = []
        for g in trks:
            sub = [tr_row_to_val[i] for i in g if i in tr_row_to_val]
            if len(sub) > 1:
                out_t.append(sub)
        return out_t

    val_trks_s = _remap(graphs["IR"]["tr_tracks_strict"])
    val_trks_w = _remap(graphs["IR"]["tr_tracks_wide"])

    np.save(val_ten_path, val_tens)
    y_val = y_anom[val_tr_indices]
    groups_val = pack_ir["row_groups"][val_tr_indices]
    meta = {
        "use_ring_repair": use_ring,
        "ring_panels_raw": ring_panels_check,
        "col_idx": col_idx,
        "col_diag": col_diag,
        "val_keys": val_keys,
        "val_slices": val_slices,
        "val_tr_indices": val_tr_indices,
        "y_val": y_val,
        "groups_val": groups_val,
        "val_diag": val_diag,
        "val_trks_strict": val_trks_s,
        "val_trks_wide": val_trks_w,
    }
    with meta_path.with_suffix(".tmp").open("wb") as f:
        pickle.dump(meta, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(meta_path.with_suffix(".tmp"), meta_path)

    from sklearn.metrics import average_precision_score
    ap_val_rw = float(average_precision_score(y_val, val_diag["rw_top16"]))
    ap_val_rs = float(average_precision_score(y_val, val_diag["rsig_max"]))
    gm_neg_p99 = float(np.percentile(val_diag["g_med"][y_val == 0], 99.0))
    gc.log(f"[Clean Ironbow Val] {len(val_keys)} frames, {val_nrows} panels ({int(y_val.sum())} pos), g_med_neg_p99={gm_neg_p99:.1f}")
    gc.log(f"[Clean Ironbow Val] 1D AP: rw_top16={ap_val_rw:.4f}, rsig_max={ap_val_rs:.4f} | Step 1 finished in {time.time()-t0:.1f}s")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--val-only", action="store_true")
    args = parser.parse_args()
    build_all(refresh=args.refresh, val_only=args.val_only)
