"""V7 Step 1: Empirical Ironbow T_arc LUT + Interior Over-Range Ring Repair + Same-Brightness/Column Tensors."""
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
from sklearn.metrics import average_precision_score

CODE_DIR = Path(__file__).resolve().parents[1]
V4_DIR = CODE_DIR / "v4_hotspot"
V6_DIR = CODE_DIR / "v6_hotspot"
for _p in (str(CODE_DIR), str(V4_DIR), str(V6_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

import gemini_common as gc
import v4_features as v4fe
import v6_build_rpure as v6rp

ART4 = CODE_DIR / "artifacts_v4"
ART7 = CODE_DIR / "artifacts_v7"
ART7.mkdir(parents=True, exist_ok=True)
SCRATCH_DIR = (Path(__file__).resolve().parents[3] / "產出" / "gemini" / "audit_scratch")

H4, W4 = v4fe.H4, v4fe.W4  # 128, 80
Q_LO, Q_HI = v4fe.Q_LO, v4fe.Q_HI
DST_V4 = np.array([[0, 0], [W4 - 1, 0], [W4 - 1, H4 - 1], [0, H4 - 1]], dtype=np.float32)
ELLIPSE_17 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
K5 = np.ones((5, 5), dtype=np.uint8)


def build_ironbow_tarc_lut(by_key: dict[str, dict[str, Any]], col_frames: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample Test COLOR frames to build empirical 1D Ironbow arc-length LUT and 32^3 RGB->T_arc cube."""
    rgb_s = []
    for k in col_frames[::5]:
        im = gc.read_im(by_key[k]["image"])
        rgb = im[:, :, ::-1].reshape(-1, 3)
        rgb = rgb[rgb.max(axis=1) > 20]
        if len(rgb) > 0:
            rgb_s.append(rgb[::8])
    rgb_all = np.concatenate(rgb_s, axis=0).astype(np.float32)
    L = 0.299 * rgb_all[:, 0] + 0.587 * rgb_all[:, 1] + 0.114 * rgb_all[:, 2]

    lut = np.zeros((256, 3), dtype=np.float32)
    cnts = np.zeros(256, dtype=np.int32)
    for b in range(256):
        sel = (L >= b - 0.5) & (L < b + 0.5)
        cnts[b] = int(sel.sum())
        if cnts[b] >= 20:
            lut[b] = np.median(rgb_all[sel], axis=0)
    valid = np.where(cnts >= 20)[0]
    for c in range(3):
        lut[:, c] = np.interp(np.arange(256), valid, lut[valid, c])

    segs = np.sqrt(((lut[16:] - lut[15:-1]) ** 2).sum(axis=1))
    arc = np.concatenate([[0.0], np.cumsum(segs)])
    arc = (arc / max(float(arc[-1]), 1e-6) * 255.0).astype(np.float32)

    grid = np.linspace(0.0, 255.0, 32, dtype=np.float32)
    rr, gg, bb = np.meshgrid(grid, grid, grid, indexing="ij")
    pts = np.stack([rr, gg, bb], axis=-1).reshape(-1, 3)
    d3 = np.sqrt(((pts[:, None, :] - lut[None, 15:, :]) ** 2).sum(axis=2))
    t_tbl = arc[d3.argmin(axis=1)].reshape(32, 32, 32).astype(np.float32)

    # Uniform 256-entry BGR palette indexed by T_arc in [0, 255] for clean synthetic rendering
    pal_bgr = np.zeros((256, 3), dtype=np.uint8)
    for c in range(3):
        vals = np.interp(np.arange(256, dtype=np.float32), arc, lut[15:, 2 - c])  # RGB -> BGR
        pal_bgr[:, c] = np.clip(np.round(vals), 0, 255).astype(np.uint8)
    pal_bgr[0] = np.array([0, 0, 0], dtype=np.uint8)
    pal_bgr[255] = np.array([255, 255, 255], dtype=np.uint8)
    return lut, t_tbl, pal_bgr


def to_tarc_map(im_bgr: np.ndarray, t_tbl: np.ndarray) -> np.ndarray:
    """Invert Ironbow BGR frame into linear arc-length T_arc in [0, 255]."""
    rgb = im_bgr[:, :, ::-1]
    ri = np.clip((rgb[:, :, 0].astype(np.int32) * 31 + 127) // 255, 0, 31)
    gi = np.clip((rgb[:, :, 1].astype(np.int32) * 31 + 127) // 255, 0, 31)
    bi = np.clip((rgb[:, :, 2].astype(np.int32) * 31 + 127) // 255, 0, 31)
    T = t_tbl[ri, gi, bi].copy()
    T[rgb.max(axis=2) < 18] = 0.0
    return T


def warp_portrait(img_1ch: np.ndarray, poly: list[list[float]], shrink: float = 0.94) -> np.ndarray:
    """Warp panel polygon into tall portrait (H4=128, W4=80) canonical coordinates."""
    pts = np.asarray(poly, dtype=np.float32)
    box = cv2.boxPoints(cv2.minAreaRect(pts)).astype(np.float32)
    c = box.mean(axis=0)
    box = c + shrink * (box - c)
    if np.linalg.norm(box[1] - box[0]) > np.linalg.norm(box[2] - box[1]):
        box = np.roll(box, -1, axis=0)
    if (box[0, 1] + box[1, 1]) > (box[2, 1] + box[3, 1]):
        box = np.roll(box, 2, axis=0)
    if box[0, 0] > box[1, 0]:
        box = box[[1, 0, 3, 2]]
    M = cv2.getPerspectiveTransform(box, DST_V4)
    return cv2.warpPerspective(img_1ch, M, (W4, H4), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def warp_and_repair_tarc(T_map: np.ndarray, gray_map: np.ndarray, polys: list[list[list[float]]], shrink: float = 0.94):
    """Warp all panels in a frame, repair genuine interior over-range rings, and extract same-brightness/column V4 tensors."""
    n = len(polys)
    if n == 0:
        return np.empty((0, H4, W4, 3), dtype=np.uint8), {
            "g_med": np.empty(0, np.float32),
            "dip_max": np.empty(0, np.float32),
            "dip_cnt": np.empty(0, np.int32),
            "ring_flag": np.empty(0, bool),
            "tarc_pk_top16": np.empty(0, np.float32),
        }

    warps_raw = np.empty((n, H4, W4), dtype=np.float32)
    warps_rep = np.empty((n, H4, W4), dtype=np.float32)
    g_med = np.empty(n, dtype=np.float32)
    dip_max = np.zeros(n, dtype=np.float32)
    dip_cnt = np.zeros(n, dtype=np.int32)
    ring_flag = np.zeros(n, dtype=bool)

    for j, pts in enumerate(polys):
        w = warp_portrait(T_map, pts, shrink=shrink)
        gp = warp_portrait(gray_map, pts, shrink=shrink)
        warps_raw[j] = w
        g_med[j] = float(np.median(gp))

        w_cl = cv2.morphologyEx(w, cv2.MORPH_CLOSE, ELLIPSE_17, borderType=cv2.BORDER_REPLICATE)
        dv_in = np.where(w_cl >= 232.0, w_cl - w, 0.0)[6:-6, 6:-6]
        dm = float(dv_in.max())
        dc = int((dv_in >= 18.0).sum())
        dip_max[j] = dm
        dip_cnt[j] = dc

        if dm >= 28.0 and dc >= 35:
            ring_flag[j] = True
            rm = np.zeros((H4, W4), dtype=np.uint8)
            rm[5:-5, 5:-5] = ((w_cl[5:-5, 5:-5] >= 232.0) & ((w_cl[5:-5, 5:-5] - w[5:-5, 5:-5]) >= 15.0)).astype(np.uint8)
            rm_dil = cv2.dilate(rm, K5) > 0
            warps_rep[j] = np.where(rm_dil, np.maximum(w, 275.0), w)
        else:
            warps_rep[j] = w

    # Brightness-matched & column-matched templates computed from UNREPAIRED warps_raw
    meds = np.median(warps_raw[:, 12:-12, 8:-8].reshape(n, -1), axis=1)
    cxs = np.array([np.asarray(p, dtype=np.float32)[:, 0].mean() for p in polys], dtype=np.float32)
    cys = np.array([np.asarray(p, dtype=np.float32)[:, 1].mean() for p in polys], dtype=np.float32)

    tens = np.empty((n, H4, W4, 3), dtype=np.uint8)
    tarc_pk_top16 = np.zeros(n, dtype=np.float32)

    for j in range(n):
        if n > 1:
            dt = np.abs(meds - meds[j])
            dt[j] = 1e9
            k_sim = np.argsort(dt)[: min(12, n - 1)]
            tmpl_sim = np.median(warps_raw[k_sim], axis=0)

            dc_d = np.sqrt(((cxs - cxs[j]) * 3.0) ** 2 + (cys - cys[j]) ** 2) + 2.0 * np.abs(meds - meds[j])
            dc_d[j] = 1e9
            k_col = np.argsort(dc_d)[: min(8, n - 1)]
            tmpl_col = np.median(warps_raw[k_col], axis=0)

            ref_res = (warps_raw[k_sim] - tmpl_sim)[:, 10:-10, 8:-8]
            iqr_noise = float(np.percentile(ref_res, 75.0) - np.percentile(ref_res, 25.0))
            sc = max(iqr_noise, 4.0)
        else:
            tmpl_sim = np.full((H4, W4), meds[j], dtype=np.float32)
            tmpl_col = tmpl_sim
            sc = 6.0

        w = warps_rep[j]
        h_scale = float(np.clip((255.0 - meds[j]) / 100.0, 0.62, 1.0))
        inv_sqrt_h = 1.0 / np.sqrt(h_scale)

        r_sim = w - tmpl_sim
        r_sim_h = np.where(r_sim > 0.0, r_sim * inv_sqrt_h, r_sim)
        r_col = w - tmpl_col
        r_col_h = np.where(r_col > 0.0, r_col * inv_sqrt_h, r_col)

        ch0 = (w - meds[j]) / max(sc * 1.25, 5.0)
        ch1 = r_sim_h / sc
        ch2 = r_col_h / sc

        tarc_pk_top16[j] = float(np.mean(np.sort(ch2[4:-4, 4:-4].ravel())[-16:]))
        st = np.stack([ch0, ch1, ch2], axis=-1)
        tens[j] = np.clip(np.round((st - Q_LO) / (Q_HI - Q_LO) * 255.0), 0.0, 255.0).astype(np.uint8)

    return tens, {
        "g_med": g_med,
        "dip_max": dip_max,
        "dip_cnt": dip_cnt,
        "ring_flag": ring_flag,
        "tarc_pk_top16": tarc_pk_top16,
    }


def render_ring_audit(
    col_keys: list[str],
    col_slices: dict[str, tuple[int, int]],
    by_key: dict[str, dict[str, Any]],
    te_polys: dict[str, Any],
    ring_flag: np.ndarray,
    dip_max: np.ndarray,
    dip_cnt: np.ndarray,
) -> Path:
    """Render 20 random ring-repaired COLOR panels with pad=35 3x3 context."""
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    N_col = len(ring_flag)
    p2k = [None] * N_col
    p2j = np.zeros(N_col, dtype=np.int32)
    for k in col_keys:
        a, b = col_slices[k]
        for j in range(b - a):
            p2k[a + j] = k
            p2j[a + j] = j

    rng = np.random.RandomState(2026)
    idxs = np.flatnonzero(ring_flag)
    pick = rng.choice(idxs, size=min(20, len(idxs)), replace=False) if len(idxs) > 0 else np.array([], dtype=np.int64)
    img_cache: dict[str, np.ndarray] = {}
    rows = []
    for r in range(4):
        tiles = []
        for c in range(5):
            ii = r * 5 + c
            if ii < len(pick):
                p = int(pick[ii])
                k = str(p2k[p])
                j = int(p2j[p])
                if k not in img_cache:
                    img_cache[k] = gc.read_im(by_key[k]["image"])
                im = img_cache[k]
                H, W = im.shape[:2]
                pts = np.round(np.asarray(te_polys[k][j], dtype=np.float32)).astype(np.int32)
                x0, y0 = max(0, int(pts[:, 0].min()) - 35), max(0, int(pts[:, 1].min()) - 35)
                x1, y1 = min(W, int(pts[:, 0].max()) + 36), min(H, int(pts[:, 1].max()) + 36)
                vis = im.copy()
                cv2.polylines(vis, [pts], True, (0, 255, 0), 1)
                t = cv2.resize(vis[y0:y1, x0:x1], (136, 136), interpolation=cv2.INTER_LINEAR)
                cv2.putText(t, f"{Path(k).stem[5:]} j={j}", (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
                cv2.putText(t, f"dip={dip_max[p]:.0f} c={dip_cnt[p]}", (3, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
            else:
                t = np.zeros((136, 136, 3), dtype=np.uint8)
            tiles.append(t)
        rows.append(np.hstack(tiles))
    out_p = SCRATCH_DIR / "v7_audit_ring_panels.jpg"
    cv2.imencode(".jpg", np.vstack(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(str(out_p))
    return out_p


def build_all(refresh: bool = False) -> dict[str, Any]:
    meta_path = ART7 / "v7_tarc_meta.pkl"
    col_ten_path = ART7 / "v7_col_tarc_tensors.npy"
    val_ten_path = ART7 / "v7_ironbow_val_tensors.npy"
    if not refresh and meta_path.exists() and col_ten_path.exists() and val_ten_path.exists():
        gc.log("Reusing cached V7 T_arc tensors & Clean Ironbow Val benchmark")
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

    by_key = {m["key"]: m for m in ds["train_frames"] + ds["test_frames"]}
    te_keys = pack_ir["te_keys"]
    te_slices = pack_ir["te_slices"]
    col_te = v4d["col_te"].astype(bool)
    col_frames = [k for k in te_keys if te_slices[k][1] > te_slices[k][0] and bool(col_te[te_slices[k][0]])]

    lut_rgb, t_tbl, pal_bgr = build_ironbow_tarc_lut(by_key, col_frames)
    gc.log(f"[T_arc LUT] Built from {len(col_frames[::5])} COLOR frames cleanly.")

    # 1. Process all 200 Test COLOR frames (16,390 panels)
    col_idx = np.flatnonzero(col_te)
    col_tens = np.empty((len(col_idx), H4, W4, 3), dtype=np.uint8)
    diag_keys = ("g_med", "dip_max", "dip_cnt", "ring_flag", "tarc_pk_top16")
    col_diag = {
        "g_med": np.zeros(len(col_idx), dtype=np.float32),
        "dip_max": np.zeros(len(col_idx), dtype=np.float32),
        "dip_cnt": np.zeros(len(col_idx), dtype=np.int32),
        "ring_flag": np.zeros(len(col_idx), dtype=bool),
        "tarc_pk_top16": np.zeros(len(col_idx), dtype=np.float32),
    }
    col_slices: dict[str, tuple[int, int]] = {}
    pos_cur = 0
    for k in col_frames:
        s, e = te_slices[k]
        cnt = e - s
        im = gc.read_im(by_key[k]["image"])
        T_map = to_tarc_map(im, t_tbl)
        gray = 0.299 * im[:, :, 2].astype(np.float32) + 0.587 * im[:, :, 1].astype(np.float32) + 0.114 * im[:, :, 0].astype(np.float32)
        u8, dg = warp_and_repair_tarc(T_map, gray, te_polys[k], shrink=0.94)
        col_tens[pos_cur : pos_cur + cnt] = u8
        for dk in diag_keys:
            col_diag[dk][pos_cur : pos_cur + cnt] = dg[dk]
        col_slices[k] = (pos_cur, pos_cur + cnt)
        pos_cur += cnt
    assert pos_cur == len(col_idx)
    np.save(col_ten_path, col_tens)
    n_ring = int(col_diag["ring_flag"].sum())
    gc.log(f"[Test COLOR T_arc] Saved {col_ten_path.name} shape={col_tens.shape}, ring_repaired={n_ring}/16390")

    ring_audit_path = render_ring_audit(
        col_frames, col_slices, by_key, te_polys,
        col_diag["ring_flag"], col_diag["dip_max"], col_diag["dip_cnt"],
    )
    gc.log(f"[Ring Visual Audit] Saved {ring_audit_path}")

    # 2. Build Clean Synthetic T_arc Wide-Field Val Benchmark (G02 + G06 + G09 + G12)
    wide_val_groups = {"G02", "G06", "G09", "G12"}
    val_keys = [k for k in pack_ir["tr_keys"] if by_key[k]["group"] in wide_val_groups and pack_ir["tr_slices"][k][1] > pack_ir["tr_slices"][k][0]]
    y_anom = pack_ir["y_anom"].astype(np.int32)
    val_nrows = sum(pack_ir["tr_slices"][k][1] - pack_ir["tr_slices"][k][0] for k in val_keys)
    val_tens = np.empty((val_nrows, H4, W4, 3), dtype=np.uint8)
    val_diag = {
        "g_med": np.zeros(val_nrows, dtype=np.float32),
        "dip_max": np.zeros(val_nrows, dtype=np.float32),
        "dip_cnt": np.zeros(val_nrows, dtype=np.int32),
        "ring_flag": np.zeros(val_nrows, dtype=bool),
        "tarc_pk_top16": np.zeros(val_nrows, dtype=np.float32),
    }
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
        im_deg = v6rp.degrade_wide_frame_clean(im, oof_polys[k], pos_local, pal_bgr, seed=2026 + fi_v)
        T_map = to_tarc_map(im_deg, t_tbl)
        gray = 0.299 * im_deg[:, :, 2].astype(np.float32) + 0.587 * im_deg[:, :, 1].astype(np.float32) + 0.114 * im_deg[:, :, 0].astype(np.float32)
        u8, dg = warp_and_repair_tarc(T_map, gray, oof_polys[k], shrink=0.94)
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
    ap_val_1d = float(average_precision_score(y_val, val_diag["tarc_pk_top16"]))
    gm_neg_p99 = float(np.percentile(val_diag["g_med"][y_val == 0], 99.0))
    gc.log(f"[Clean T_arc Ironbow Val] {len(val_keys)} frames, {val_nrows} panels ({int(y_val.sum())} pos), ring_repaired={int(val_diag['ring_flag'].sum())}, g_med_neg_p99={gm_neg_p99:.1f}, 1D tarc_pk_top16 AP={ap_val_1d:.4f}")

    meta = {
        "lut_rgb": lut_rgb,
        "t_tbl": t_tbl,
        "pal_bgr": pal_bgr,
        "col_frames": col_frames,
        "col_slices": col_slices,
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
        "ring_audit_path": str(ring_audit_path),
    }
    with meta_path.with_suffix(".tmp").open("wb") as f:
        pickle.dump(meta, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(meta_path.with_suffix(".tmp"), meta_path)
    gc.log(f"V7 Step 1 finished cleanly in {time.time()-t0:.1f}s -> {meta_path}")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    build_all(refresh=args.refresh)
