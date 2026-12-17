"""V10 Step 2: Context-Dominant Fusion, Touching-Neighbor Bleed Arbiter, Duplicate NMS, Clean MONO_CLOSE/MED & Audit."""
from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCH_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache", "torch"))

import argparse
import collections
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from shapely.geometry import Polygon
from sklearn.metrics import average_precision_score

CODE_DIR = Path(__file__).resolve().parents[1]
V4_DIR = CODE_DIR / "v4_hotspot"
V5_DIR = CODE_DIR / "v5_hotspot"
V6_DIR = CODE_DIR / "v6_hotspot"
V7_DIR = CODE_DIR / "v7_hotspot"
V8_DIR = CODE_DIR / "v8_hotspot"
for _p in (str(CODE_DIR), str(V4_DIR), str(V5_DIR), str(V6_DIR), str(V7_DIR), str(V8_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

import gemini_common as gc
import gemini_models as gm
import gemini_run as gr
import v4_train_fusion as v4tf
import v5_train_fusion as v5tf
import v8_build_ctx135 as v8b

ART4 = CODE_DIR / "artifacts_v4"
ART5 = CODE_DIR / "artifacts_v5"
ART6 = CODE_DIR / "artifacts_v6"
ART7 = CODE_DIR / "artifacts_v7"
ART8 = CODE_DIR / "artifacts_v8"
ART10 = CODE_DIR / "artifacts_v10"
ART10.mkdir(parents=True, exist_ok=True)
BASE_V3_FIX = gc.OUT_DIR / "summit_v3_formatfix_20261116_092600.json"
REPORT_DIR = gc.OUT_DIR / "validation_reports"
SCRATCH_DIR = (Path(__file__).resolve().parents[3] / "產出" / "gemini" / "audit_scratch")
LOGO_FOLD = v4tf.LOGO_FOLD


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))).astype(np.float32)


def _softmax4(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64) - np.max(logits, axis=1, keepdims=True)
    ez = np.exp(np.clip(z, -20.0, 20.0))
    return (ez / np.maximum(np.sum(ez, axis=1, keepdims=True), 1e-9)).astype(np.float32)


def _f_beta(rec: float, prec: float, beta: float = 0.80) -> float:
    if rec <= 0.0 or prec <= 0.0:
        return 0.0
    b2 = beta * beta
    return float((1.0 + b2) * prec * rec / (b2 * prec + rec))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _poly_iou(pts_a: Any, pts_b: Any) -> float:
    pa = gc.as_polygon(pts_a)
    pb = gc.as_polygon(pts_b)
    if pa.is_empty or pb.is_empty:
        return 0.0
    inter = pa.intersection(pb).area
    return float(inter / max(pa.area + pb.area - inter, 1e-9))


def _calibrate_val_per_fold_q92(val_z: np.ndarray, y_val: np.ndarray, val_fold_logo: np.ndarray) -> np.ndarray:
    out = np.zeros_like(val_z, dtype=np.float32)
    for fold in sorted(set(int(f) for f in val_fold_logo)):
        vm = val_fold_logo == fold
        neg = vm & (y_val == 0)
        q50 = float(np.percentile(val_z[neg], 50.0))
        q92 = float(np.percentile(val_z[neg], 92.0))
        out[vm] = (val_z[vm] - q50) / max(q92 - q50, 0.50)
    return out


def _precompute_col_geometry_and_bleed(
    te_keys: list[str],
    te_slices: dict[str, tuple[int, int]],
    te_polys: dict[str, list[list[list[float]]]],
    col_te: np.ndarray,
    col_idx: np.ndarray,
    te_tens: np.ndarray,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]], np.ndarray, np.ndarray]:
    """Precompute touching & duplicate IR pairs + physical core vs outside Ch0 peak stats on COLOR."""
    col_pos = {int(gi): p for p, gi in enumerate(col_idx)}
    dup_pairs_all: list[tuple[int, int]] = []
    touch_pairs_col: list[tuple[int, int]] = []

    for k in te_keys:
        s, e = te_slices[k]
        if e - s < 2:
            continue
        polys_k = te_polys[k]
        sh_polys = [gc.as_polygon(p) for p in polys_k]
        bbs = []
        for p in polys_k:
            arr = np.asarray(p, dtype=np.float32)
            bbs.append((float(arr[:, 0].min()), float(arr[:, 1].min()), float(arr[:, 0].max()), float(arr[:, 1].max())))

        is_c = bool(col_te[s])
        for a in range(e - s):
            pa = sh_polys[a]
            x0a, y0a, x1a, y1a = bbs[a]
            wa, ha = x1a - x0a, y1a - y0a
            for b in range(a + 1, e - s):
                x0b, y0b, x1b, y1b = bbs[b]
                if x1a < x0b - 10.0 or x1b < x0a - 10.0 or y1a < y0b - 10.0 or y1b < y0a - 10.0:
                    continue
                pb = sh_polys[b]
                if not pa.is_empty and not pb.is_empty:
                    inter = pa.intersection(pb).area
                    if inter > 0.0:
                        min_a = max(min(pa.area, pb.area), 1e-6)
                        iou = inter / max(pa.area + pb.area - inter, 1e-6)
                        if iou >= 0.30 or (inter / min_a) >= 0.60:
                            dup_pairs_all.append((s + a, s + b))
                if is_c:
                    dx = max(0.0, max(x0a - x1b, x0b - x1a))
                    dy = max(0.0, max(y0a - y1b, y0b - y1a))
                    ox = max(0.0, min(x1a, x1b) - max(x0a, x0b))
                    oy = max(0.0, min(y1a, y1b) - max(y0a, y0b))
                    wb, hb = x1b - x0b, y1b - y0b
                    if (dx <= 8.0 and oy >= 0.40 * min(ha, hb)) or (dy <= 8.0 and ox >= 0.40 * min(wa, wb)):
                        touch_pairs_col.append((col_pos[s + a], col_pos[s + b]))

    k9 = np.ones((9, 9), dtype=np.uint8)
    k3 = np.ones((3, 3), dtype=np.uint8)
    k17 = np.ones((17, 17), dtype=np.uint8)
    in_core_max = np.zeros(len(col_idx), dtype=np.float32)
    out_max = np.zeros(len(col_idx), dtype=np.float32)

    for p, gi in enumerate(col_idx):
        arr = te_tens[int(gi)]
        ch0 = arr[:, :, 0].astype(np.float32) / 255.0 * (v8b.C_HI - v8b.C_LO) + v8b.C_LO
        m_u8 = (arr[:, :, 2] > 127).astype(np.uint8)
        core = cv2.erode(m_u8, k9) > 0
        if not np.any(core):
            core = cv2.erode(m_u8, k3) > 0
        if not np.any(core):
            core = m_u8 > 0
        in_core_max[p] = float(ch0[core].max()) if np.any(core) else 0.0
        outer = (cv2.dilate(m_u8, k17) > 0) & (m_u8 == 0)
        out_max[p] = float(ch0[outer].max()) if np.any(outer) else -3.0

    return dup_pairs_all, touch_pairs_col, in_core_max, out_max


def _apply_col_bleed_and_dup(
    sel_col: np.ndarray,
    cons_col: np.ndarray,
    ctx_only_col: np.ndarray,
    col_ring_strong: np.ndarray,
    touch_pairs_col: list[tuple[int, int]],
    dup_pairs_col_local: list[tuple[int, int]],
    in_core_max: np.ndarray,
    out_max: np.ndarray,
) -> tuple[np.ndarray, list[tuple[int, int]], int]:
    """Apply duplicate-polygon NMS + conservative touching-neighbor bleed arbitration."""
    out = sel_col.copy()
    dup_sup = 0
    for pa, pb in dup_pairs_col_local:
        if out[pa] and out[pb]:
            if cons_col[pa] >= cons_col[pb]:
                out[pb] = False
            else:
                out[pa] = False
            dup_sup += 1

    bleed_pairs: list[tuple[int, int]] = []
    # Sort touching pairs by max cons score descending for deterministic order
    active = []
    for pa, pb in touch_pairs_col:
        if out[pa] and out[pb]:
            a, b = (pa, pb) if cons_col[pa] >= cons_col[pb] else (pb, pa)
            active.append((float(cons_col[a]), a, b))
    active.sort(reverse=True)

    for _, a, b in active:
        if not (out[a] and out[b]):
            continue
        if col_ring_strong[b]:
            continue
        if (ctx_only_col[a] - ctx_only_col[b] >= 0.16) and (ctx_only_col[b] < 0.62):
            if out_max[b] > in_core_max[b] + 0.6:
                out[b] = False
                bleed_pairs.append((a, b))

    return out, bleed_pairs, dup_sup


def main(t_col_override: float | None = None, audit_only: bool = False) -> dict[str, Any]:
    t0 = time.time()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)

    ds = gc.load_dataset_index()
    with (gc.ART_DIR / "oof_polygons_v1.pkl").open("rb") as f:
        oof_polys = pickle.load(f)
    with (gc.ART_DIR / "test_polygons_v1.pkl").open("rb") as f:
        te_polys = pickle.load(f)
    with (gc.ART_DIR / "features_EO_v1.pkl").open("rb") as f:
        pack_eo = pickle.load(f)
    with (gc.ART_DIR / "features_IR_v1.pkl").open("rb") as f:
        pack_ir = pickle.load(f)
    with (gc.ART_DIR / "models_results_v1.pkl").open("rb") as f:
        mres_v1 = pickle.load(f)
    with (gc.ART_DIR / "flight_graphs_v1.pkl").open("rb") as f:
        graphs = pickle.load(f)
    with (ART4 / "v4_ir_data.pkl").open("rb") as f:
        v4d = pickle.load(f)
    with (ART4 / "v4_cnn_preds.pkl").open("rb") as f:
        v4c = pickle.load(f)
    with (ART4 / "v4_fusion_results.pkl").open("rb") as f:
        v4f = pickle.load(f)
    with (ART5 / "v5_maxvit_preds.pkl").open("rb") as f:
        v5m = pickle.load(f)
    with (ART5 / "v5_swin_preds.pkl").open("rb") as f:
        v5s = pickle.load(f)
    with (ART6 / "v6_model_preds.pkl").open("rb") as f:
        v6p = pickle.load(f)
    with (ART7 / "v7_model_preds.pkl").open("rb") as f:
        v7p = pickle.load(f)
    with (ART8 / "v8_ctx135_meta.pkl").open("rb") as f:
        meta8 = pickle.load(f)
    with (ART8 / "v8_model_preds.pkl").open("rb") as f:
        v8p = pickle.load(f)
    with (ART10 / "v10_model_preds.pkl").open("rb") as f:
        v10p = pickle.load(f)
    te_tens = np.load(ART8 / "v8_ctx135_te.npy", mmap_mode="r")

    v1_files = sorted(gc.OUT_DIR.glob("summit_v1_*_v1.json"))
    v8_files = sorted(gc.OUT_DIR.glob("summit_v8_*_v8.json"))
    assert v1_files and v8_files and BASE_V3_FIX.exists()
    s1_sub = json.loads(v1_files[-1].read_text(encoding="utf-8"))
    s8_sub = json.loads(v8_files[-1].read_text(encoding="utf-8"))
    base_data = json.loads(BASE_V3_FIX.read_text(encoding="utf-8"))

    te_keys = pack_ir["te_keys"]
    te_slices = pack_ir["te_slices"]
    y = pack_ir["y_anom"].astype(np.int32)
    grp = pack_ir["row_groups"]
    fold_logo = np.array([LOGO_FOLD[str(g)] for g in grp], dtype=np.int32)
    n_p_tr = np.expm1(np.maximum(pack_ir["X_tr"][:, 478], 0.0))
    n_p_te = np.expm1(np.maximum(pack_ir["X_te"][:, 478], 0.0))
    col_te = v4d["col_te"].astype(bool)
    N_tr, N_te = len(y), len(col_te)

    def _sub_mask(sub: dict[str, list[dict[str, Any]]]) -> np.ndarray:
        m = np.zeros(N_te, dtype=bool)
        for k in te_keys:
            a, b = te_slices[k]
            for j, o in enumerate(sub[k]):
                if o["label"] == "hotspot":
                    m[a + j] = True
        return m

    m1_te, m8_te = _sub_mask(s1_sub), _sub_mask(s8_sub)
    by_key_tr = {m["key"]: m for m in ds["train_frames"] if m["mod"] == "IR"}
    pos_frames, empty_frames = v4tf.precompute_exact_ir_tiou(pack_ir["tr_keys"], pack_ir["tr_slices"], by_key_tr, oof_polys)
    g_ir = graphs["IR"]

    col_idx = meta8["col_idx"]
    col_pos = {int(gi): p for p, gi in enumerate(col_idx)}
    y_val = meta8["y_val"].astype(np.int32)
    val_tr_indices = meta8["val_tr_indices"]
    val_fold_logo = np.array([LOGO_FOLD[str(g)] for g in meta8["groups_val"]], dtype=np.int32)
    g_med_col = meta8["te_diag"]["g_med"][col_idx]
    ring_any_col = meta8["te_diag"]["ring_any"][col_idx].astype(bool)
    col_ring_strong = (
        (meta8["te_diag"]["dip_max"][col_idx] >= 32.0)
        & (meta8["te_diag"]["dip_cnt"][col_idx] >= 30)
        & ring_any_col
    )
    n_ring = int(ring_any_col.sum())

    m_cnx10 = v10p["v10_da_cnx"]
    m_ft = v10p["v10_da_cnx_ft"]
    ft_col_ok = bool(m_ft["col_diag"]["strict_trk_agree"] >= 0.74)
    ft_mono_ok = bool((m_ft["per_group_ap"]["G02"] >= 0.90) and (m_ft["per_group_ap"]["G04"] >= 0.64))
    gc.log(
        f"[V10 Gates] ft_col_ok={ft_col_ok} (Top1200_agr={m_ft['col_diag']['strict_trk_agree']:.4f}), "
        f"ft_mono_ok={ft_mono_ok} (G02={m_ft['per_group_ap']['G02']:.4f}, G04={m_ft['per_group_ap']['G04']:.4f})"
    )

    dup_pairs_all, touch_pairs_col, in_core_max, out_max = _precompute_col_geometry_and_bleed(
        te_keys, te_slices, te_polys, col_te, col_idx, te_tens,
    )
    dup_pairs_col_local = [(col_pos[a], col_pos[b]) for a, b in dup_pairs_all if col_te[a] and col_te[b]]
    gc.log(f"[Precompute] dup_pairs_all={len(dup_pairs_all)} (COLOR={len(dup_pairs_col_local)}), touch_pairs_col={len(touch_pairs_col)}")

    # =========================================================================
    # 1. REGIME A (COLOR): Context-Dominant Global (q50, q92) Fusion (NO debias_q92!)
    # =========================================================================
    has_t = np.zeros(N_te, dtype=bool)
    for gl in g_ir["te_tracks_strict"]:
        if len(gl) > 1:
            has_t[gl] = True
    hc_col = has_t[col_idx]
    g_bins = [(0, 110), (110, 145), (145, 175), (175, 200), (200, 220), (220, 260)]
    g_masks = [(g_med_col >= lo) & (g_med_col < hi) for lo, hi in g_bins]

    def _norm_col(cz_raw: np.ndarray) -> np.ndarray:
        q50 = float(np.percentile(cz_raw, 50.0))
        q92 = float(np.percentile(cz_raw, 92.0))
        sc = max(q92 - q50, 0.50)
        return _sigmoid(((cz_raw - q50) / sc - 1.55) * 1.15)

    def _col_metrics(sc_sub: np.ndarray) -> tuple[float, float, list[float]]:
        full = np.zeros(N_te, dtype=np.float32)
        full[col_idx] = sc_sub
        ts_tmp, _ = gm._compute_loo_track_means(full, g_ir["te_tracks_strict"], g_ir["te_tracks_wide"])
        tcorr = float(np.corrcoef(sc_sub[hc_col], ts_tmp[col_idx][hc_col])[0, 1])

        top1200 = np.argsort(sc_sub)[-1200:]
        in_top = np.zeros(N_te, dtype=bool)
        in_top[col_idx[top1200]] = True
        ts_t, _ = gm._compute_loo_track_means(in_top.astype(np.float32), g_ir["te_tracks_strict"], g_ir["te_tracks_wide"])
        top_hc = in_top[col_idx] & hc_col
        agree = float(ts_t[col_idx][top_hc].mean()) if int(top_hc.sum()) > 0 else 0.0

        sel_top = np.zeros(len(sc_sub), dtype=bool)
        sel_top[top1200] = True
        gd = [round(100.0 * float((sel_top & gm_k).sum()) / max(int(gm_k.sum()), 1), 1) for gm_k in g_masks]
        return tcorr, agree, gd

    if ft_col_ok:
        streams_spec = [
            ("v10_da_cnx",     0.36, True,  m_cnx10["val_z"],                     m_cnx10["col_z"]),
            ("v10_da_cnx_ft",  0.24, True,  m_ft["val_z"],                        m_ft["col_z"]),
            ("v8_ctx135_cnx",  0.22, True,  v8p["v8_ctx135_cnx"]["val_z"],        v8p["v8_ctx135_cnx"]["col_z"]),
            ("v6_clean_cnx_t", 0.09, False, v7p["existing"]["v6_clean_cnx"]["val_z"], v7p["existing"]["v6_clean_cnx"]["col_z"]),
            ("v7_tarc_cnx",    0.09, False, v7p["v7_tarc_cnx"]["val_z"],          v7p["v7_tarc_cnx"]["col_z"]),
        ]
    else:
        streams_spec = [
            ("v10_da_cnx",     0.50, True,  m_cnx10["val_z"],                     m_cnx10["col_z"]),
            ("v8_ctx135_cnx",  0.30, True,  v8p["v8_ctx135_cnx"]["val_z"],        v8p["v8_ctx135_cnx"]["col_z"]),
            ("v6_clean_cnx_t", 0.10, False, v7p["existing"]["v6_clean_cnx"]["val_z"], v7p["existing"]["v6_clean_cnx"]["col_z"]),
            ("v7_tarc_cnx",    0.10, False, v7p["v7_tarc_cnx"]["val_z"],          v7p["v7_tarc_cnx"]["col_z"]),
        ]

    gc.log("\n=== Regime A (COLOR): Context-Dominant Global (q50, q92) + R8 Ring Boost + Bleed Arbiter ===")
    base_col_sub = np.zeros(len(col_idx), dtype=np.float32)
    ctx_only_sub = np.zeros(len(col_idx), dtype=np.float32)
    ctx_w_sum = 0.0
    anchor_val_z = np.zeros(len(y_val), dtype=np.float32)
    anchor_w_sum = 0.0

    for sname, wt, is_ctx, vz_raw, cz_raw in streams_spec:
        pc = _norm_col(cz_raw)
        base_col_sub += wt * pc
        if is_ctx:
            ctx_only_sub += wt * pc
            ctx_w_sum += wt
        if sname != "v10_da_cnx":
            vz_n = _calibrate_val_per_fold_q92(vz_raw, y_val, val_fold_logo)
            anchor_val_z += wt * _sigmoid((vz_n - 1.55) * 1.15)
            anchor_w_sum += wt
        tc_s, ag_s, gd_s = _col_metrics(pc)
        gc.log(f"  {sname:16s} (w={wt:.2f}, ctx={int(is_ctx)}): trk={tc_s:.4f} Top1200_agr={ag_s:.4f} g_bins={gd_s}")

    ctx_only_sub /= max(ctx_w_sum, 1e-6)
    anchor_val_z /= max(anchor_w_sum, 1e-6)

    # Gated R8 Ring Boost (all 338 true bright rings preserved!)
    col_gate = col_ring_strong & (base_col_sub >= 0.28)
    base_col_sub = np.clip(base_col_sub + 0.08 * col_gate.astype(np.float32), 0.0, 1.0)
    gc.log(f"  [Gated R8 Ring +0.08] Test_COL={int(col_gate.sum())}/{int(col_ring_strong.sum())}")

    base_col_te_full = np.zeros(N_te, dtype=np.float32)
    base_col_te_full[col_idx] = base_col_sub
    ts_ct, tw_ct = gm._compute_loo_track_means(base_col_te_full, g_ir["te_tracks_strict"], g_ir["te_tracks_wide"])
    cons_col_te_full = (0.74 * base_col_te_full + 0.26 * (0.65 * ts_ct + 0.35 * tw_ct)).astype(np.float32)
    cons_col_sub = cons_col_te_full[col_idx]

    tc_ens, ag_ens, gd_ens = _col_metrics(cons_col_sub)
    gc.log(f"  ENSEMBLE COLOR: trk_corr={tc_ens:.4f} | Top1200_agree={ag_ens:.4f} | g_bins={gd_ens}")

    # SynVal F1 on anchor_val (excluding v10_da_cnx) for sanity
    ts_av, tw_av = gm._compute_loo_track_means(anchor_val_z, meta8["val_trks_strict"], meta8["val_trks_wide"])
    cons_av = (0.74 * anchor_val_z + 0.26 * (0.65 * ts_av + 0.35 * tw_av)).astype(np.float32)
    wide_val_groups = {"G02", "G06", "G09", "G12"}

    gc.log("  --- COLOR Calibration Operating Table (with Bleed & Dup Arbitration) ---")
    t_grid = np.linspace(0.30, 0.56, 53)
    op_rows = []
    for tc in t_grid:
        sel_raw = cons_col_sub >= float(tc)
        sel_arb, b_pairs, d_sup = _apply_col_bleed_and_dup(
            sel_raw, cons_col_sub, ctx_only_sub, col_ring_strong,
            touch_pairs_col, dup_pairs_col_local, in_core_max, out_max,
        )
        cnt_raw, cnt_arb = int(sel_raw.sum()), int(sel_arb.sum())
        v1_r = int((sel_arb & m1_te[col_idx]).sum()) / 353.0
        ring_r = int((sel_arb & ring_any_col).sum()) / max(n_ring, 1)

        in_sel = np.zeros(N_te, dtype=bool)
        in_sel[col_idx[sel_arb]] = True
        ts_sel, _ = gm._compute_loo_track_means(in_sel.astype(np.float32), g_ir["te_tracks_strict"], g_ir["te_tracks_wide"])
        sel_hc = sel_arb & hc_col
        agree_t = float(ts_sel[col_idx][sel_hc].mean()) if int(sel_hc.sum()) > 0 else 0.0

        m_av = np.zeros(N_tr, dtype=bool)
        m_av[val_tr_indices] = cons_av >= float(tc)
        f1_av, _, _, _, _ = v4tf.eval_exact_tiou(m_av, pos_frames, empty_frames, subset_groups=wide_val_groups)
        adj_left = sum(1 for a, b in touch_pairs_col if sel_arb[a] and sel_arb[b])
        op_rows.append((float(tc), cnt_raw, cnt_arb, len(b_pairs), d_sup, v1_r, ring_r, agree_t, adj_left, f1_av, sel_arb))

    if t_col_override is not None:
        chosen = min(op_rows, key=lambda r: abs(r[0] - float(t_col_override)))
    else:
        elig = [r for r in op_rows if 1180 <= r[2] <= 1300 and r[5] >= 0.88 and r[6] >= 0.78]
        if not elig:
            elig = [r for r in op_rows if 1120 <= r[2] <= 1340 and r[5] >= 0.86]
        if not elig:
            elig = [min(op_rows, key=lambda r: abs(r[2] - 1235))]
        # [V13c clean] Maximize cross-frame track agreement, tie-break by synthetic-val F1 then proximity to 1240
        chosen = max(elig, key=lambda r: (round(r[7], 4), r[9], -abs(r[2] - 1240)))

    best_t_col = chosen[0]
    sel_col_final, bleed_pairs_final, dup_col_final = _apply_col_bleed_and_dup(
        cons_col_sub >= best_t_col, cons_col_sub, ctx_only_sub, col_ring_strong,
        touch_pairs_col, dup_pairs_col_local, in_core_max, out_max,
    )

    show_ts = {0.32, 0.34, 0.36, 0.38, 0.40, 0.42, 0.44, 0.46, 0.48, round(best_t_col, 3)}
    for r in op_rows:
        tc, cr, ca, nb, nd, v1r, rgr, agr, adjl, f1av, s_arb = r
        if round(tc, 3) in show_ts or abs(tc - best_t_col) <= 0.016:
            sf = np.zeros(N_te, dtype=bool); sf[col_idx] = s_arb
            v8k = int((sf & m8_te).sum())
            newh = int((sf & ~m8_te).sum())
            drph = int((col_te & m8_te & ~sf).sum())
            bstr = " ".join(f"{100*(s_arb&gm_k).sum()/max(int(gm_k.sum()),1):4.1f}%" for gm_k in g_masks)
            mk = " <-- CHOSEN" if abs(tc - best_t_col) < 1e-4 else ""
            gc.log(
                f"    t={tc:.3f} | COL {cr:4d}->{ca:4d} (bld=-{nb:3d}) | V1={v1r:.0%} R8={rgr:.0%} agr={agr:.3f} "
                f"| V8k={v8k:4d} NEW={newh:3d} DRP={drph:3d} adj={adjl:3d} anchVal={f1av:.3f} | g[{bstr}]{mk}"
            )

    # =========================================================================
    # 2. REGIME B (MONO_WIDE, n>=28) — Exclude v10_da_cnx!
    # =========================================================================
    v4_cnx_oof = 0.60 * v4c["convnext_tiny"]["oof_z_cal"] + 0.40 * v4c["convnext_tiny_s2"]["oof_z_cal"]
    v4_cnx_te = 0.60 * v4c["convnext_tiny"]["te_z_cal"] + 0.40 * v4c["convnext_tiny_s2"]["te_z_cal"]
    v8_cnx_oof, v8_cnx_te = v8p["v8_ctx135_cnx"]["oof_z_cal"], v8p["v8_ctx135_cnx"]["te_z_cal"]
    v6_cnx_oof, v6_cnx_te = v6p["v6_clean_cnx"]["oof_z_cal"], v6p["v6_clean_cnx"]["te_z_cal"]
    v7_cnx_oof, v7_cnx_te = v7p["v7_tarc_cnx"]["oof_z_cal"], v7p["v7_tarc_cnx"]["te_z_cal"]
    mv_oof, mv_te = v5m["oof_z_cal"], v5m["te_z_cal"]
    rn_oof, rn_te = pack_ir["rnet_tr"][:, 0], pack_ir["rnet_te"][:, 0]
    ft_oof, ft_te = m_ft["oof_z_cal"], m_ft["te_z_cal"]

    w_tr_neg = (n_p_tr >= 28.0) & (y == 0)

    def _norm_w(o: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q50 = float(np.median(o[w_tr_neg]))
        q99 = float(np.percentile(o[w_tr_neg], 99.0))
        sc = max(q99 - q50, 0.2)
        return (o - q50) / sc, (t - q50) / sc

    w_v8_o, w_v8_t = _norm_w(v8_cnx_oof, v8_cnx_te)
    w_ft_o, w_ft_t = _norm_w(ft_oof, ft_te)
    w_c6_o, w_c6_t = _norm_w(v6_cnx_oof, v6_cnx_te)
    w_c7_o, w_c7_t = _norm_w(v7_cnx_oof, v7_cnx_te)
    w_c4_o, w_c4_t = _norm_w(v4_cnx_oof, v4_cnx_te)
    w_mv_o, w_mv_t = _norm_w(mv_oof, mv_te)
    w_rn_o, w_rn_t = _norm_w(rn_oof, rn_te)

    def _mw_score(s_v8, s_ft, s_c6, s_c7, s_c4, s_mv, s_rn) -> np.ndarray:
        ctx_part = (0.18 * _sigmoid((s_v8 - 1.0) * 1.8) + 0.12 * _sigmoid((s_ft - 1.0) * 1.8)) if ft_mono_ok else (0.30 * _sigmoid((s_v8 - 1.0) * 1.8))
        return (
            ctx_part
            + 0.22 * _sigmoid((s_c6 - 1.0) * 1.8)
            + 0.16 * _sigmoid((s_c7 - 1.0) * 1.8)
            + 0.12 * _sigmoid((s_c4 - 1.0) * 1.8)
            + 0.12 * _sigmoid((s_mv - 1.0) * 1.8)
            + 0.08 * _sigmoid((s_rn - 1.0) * 1.8)
        ).astype(np.float32)

    base_mw_oof = _mw_score(w_v8_o, w_ft_o, w_c6_o, w_c7_o, w_c4_o, w_mv_o, w_rn_o)
    base_mw_te = _mw_score(w_v8_t, w_ft_t, w_c6_t, w_c7_t, w_c4_t, w_mv_t, w_rn_t)

    ts_mwo, tw_mwo = gm._compute_loo_track_means(base_mw_oof, g_ir["tr_tracks_strict"], g_ir["tr_tracks_wide"])
    ts_mwt, tw_mwt = gm._compute_loo_track_means(base_mw_te, g_ir["te_tracks_strict"], g_ir["te_tracks_wide"])
    cons_mw_oof = (0.72 * base_mw_oof + 0.28 * (0.65 * ts_mwo + 0.35 * tw_mwo)).astype(np.float32)
    cons_mw_te = (0.72 * base_mw_te + 0.28 * (0.65 * ts_mwt + 0.35 * tw_mwt)).astype(np.float32)

    # [V13c clean] MONO_WIDE threshold is chosen ONLY by train-set LOGO TIoU (no test-set prior).
    best_mw_f1, raw_tw_mono = -1.0, 0.56
    for tw_t in np.linspace(0.42, 0.72, 61):
        m_sub = (n_p_tr >= 28.0) & (cons_mw_oof >= float(tw_t))
        f1, _, _, _, _ = v4tf.eval_exact_tiou(m_sub, pos_frames, empty_frames, subset_groups=wide_val_groups)
        if f1 > best_mw_f1:
            best_mw_f1, raw_tw_mono = f1, float(tw_t)
    tw_mono = raw_tw_mono
    f1_tw, _, _, _, _ = v4tf.eval_exact_tiou((n_p_tr >= 28.0) & (cons_mw_oof >= tw_mono), pos_frames, empty_frames, subset_groups=wide_val_groups)
    gc.log(
        f"\n=== Regime B (MONO_WIDE, ft_mono_ok={ft_mono_ok}): Clean LOGO AP={average_precision_score(y[n_p_tr>=28.0], cons_mw_oof[n_p_tr>=28.0]):.4f} | "
        f"tw_mono={tw_mono:.3f} (train LOGO TIoU={f1_tw:.4f}) ==="
    )

    # =========================================================================
    # 3. REGIME C (MONO_CLOSE/MED, n<28) — Proven V8 Weights & Grid
    # =========================================================================
    def _cm_score(s_v8, s_ft, s_c4, s_c6, s_c7, s_mv, s_tab) -> np.ndarray:
        return (
            0.15 * _sigmoid((s_v8 - 1.0) * 2.0)
            + 0.25 * _sigmoid((s_c4 - 1.0) * 2.0)
            + 0.22 * _sigmoid((s_c6 - 1.0) * 2.0)
            + 0.16 * _sigmoid((s_c7 - 1.0) * 2.0)
            + 0.12 * _sigmoid((s_mv - 1.0) * 2.0)
            + 0.10 * _sigmoid(s_tab)
        ).astype(np.float32)

    base_cm_oof = _cm_score(v8_cnx_oof, ft_oof, v4_cnx_oof, v6_cnx_oof, v7_cnx_oof, mv_oof, v4f["tab_oof_z"])
    base_cm_te = _cm_score(v8_cnx_te, ft_te, v4_cnx_te, v6_cnx_te, v7_cnx_te, mv_te, v4f["tab_te_z"])

    ts_cmo, tw_cmo = gm._compute_loo_track_means(base_cm_oof, g_ir["tr_tracks_strict"], g_ir["tr_tracks_wide"])
    ts_cmt, tw_cmt = gm._compute_loo_track_means(base_cm_te, g_ir["te_tracks_strict"], g_ir["te_tracks_wide"])
    cons_cm0_oof = (0.72 * base_cm_oof + 0.28 * (0.65 * ts_cmo + 0.35 * tw_cmo)).astype(np.float32)
    cons_cm0_te = (0.72 * base_cm_te + 0.28 * (0.65 * ts_cmt + 0.35 * tw_cmt)).astype(np.float32)

    pg_tr, pg_te = meta8["poly_geom_tr"], meta8["poly_geom_te"]
    bad_tr = (pg_tr[:, 3] < 0.72) | (pg_tr[:, 2] > 4.2) | (pg_tr[:, 1] < 0.22)
    bad_te = (pg_te[:, 3] < 0.72) | (pg_te[:, 2] > 4.2) | (pg_te[:, 1] < 0.22)
    use_geom_guard = int(((y == 1) & (n_p_tr < 28.0) & bad_tr).sum()) == 0

    fn4 = v4d["feat_names"]
    j_fcc, j_psat = fn4.index("eo_frame_max_sat_cc_frac"), fn4.index("eo_partner_sat_frac")
    glare_tr = (np.clip((v4d["F_tr"][:, j_fcc] - 0.02) / 0.06, 0.0, 1.0) * (0.5 + 0.5 * np.clip(v4d["F_tr"][:, j_psat] / 0.05, 0.0, 1.0))).astype(np.float32)
    glare_te = (np.clip((v4d["F_te"][:, j_fcc] - 0.02) / 0.06, 0.0, 1.0) * (0.5 + 0.5 * np.clip(v4d["F_te"][:, j_psat] / 0.05, 0.0, 1.0))).astype(np.float32)

    neg_close_groups = ("G05", "G07", "G08", "G10", "G11")
    fold_close_params = {}
    for hold_fold in (0, 1, 3):
        tr_folds = {0, 1, 3} - {hold_fold}
        bf_b, bpair = -1.0, (0.12, 0.54)
        for al in (0.08, 0.12, 0.18):
            sc = cons_cm0_oof - al * glare_tr
            if use_geom_guard:
                sc = np.where(bad_tr, sc * 0.5, sc)
            for tc in np.linspace(0.46, 0.66, 41):
                m_sub = (n_p_tr < 28.0) & (sc >= float(tc))
                f1, rec, prec, _, _ = v4tf.eval_exact_tiou(m_sub, pos_frames, empty_frames, subset_folds=tr_folds)
                nfp_tr = sum(v4tf.eval_exact_tiou(m_sub, pos_frames, empty_frames, subset_groups={g})[4] for g in neg_close_groups if LOGO_FOLD[g] in tr_folds)
                if nfp_tr <= 18:
                    fb = _f_beta(rec, prec, beta=0.80)
                    if fb > bf_b:
                        bf_b, bpair = fb, (al, float(tc))
        fold_close_params[hold_fold] = bpair
        gc.log(f"  Close Holdout F{hold_fold} (V8 regimeC, beta=0.80, negFP<=18): score={bf_b:.4f}, alpha={bpair[0]:.2f}, tc={bpair[1]:.3f}")

    alpha_cons = float(np.median([fold_close_params[f][0] for f in (0, 1, 3)]))
    tc_cons = float(np.median([fold_close_params[f][1] for f in (0, 1, 3)]))
    cons_cm_oof = (cons_cm0_oof - alpha_cons * glare_tr).astype(np.float32)
    cons_cm_te = (cons_cm0_te - alpha_cons * glare_te).astype(np.float32)
    if use_geom_guard:
        cons_cm_oof = np.where(bad_tr, cons_cm_oof * 0.5, cons_cm_oof).astype(np.float32)
        cons_cm_te = np.where(bad_te, cons_cm_te * 0.5, cons_cm_te).astype(np.float32)

    nested_mask = np.zeros(N_tr, dtype=bool)
    for f_id in range(4):
        m_f = fold_logo == f_id
        al_f, tc_f = fold_close_params.get(f_id, (alpha_cons, tc_cons))
        sc_cf = cons_cm0_oof - al_f * glare_tr
        if use_geom_guard:
            sc_cf = np.where(bad_tr, sc_cf * 0.5, sc_cf)
        nested_mask[m_f] = np.where(n_p_tr[m_f] < 28.0, sc_cf[m_f] >= tc_f, cons_mw_oof[m_f] >= tw_mono)
    cons_mask = np.where(n_p_tr < 28.0, cons_cm_oof >= tc_cons, cons_mw_oof >= tw_mono)

    nf1, nr, np_, ngt, npr = v4tf.eval_exact_tiou(nested_mask, pos_frames, empty_frames)
    cf1, cr, cp_, cgt, cpr = v4tf.eval_exact_tiou(cons_mask, pos_frames, empty_frames)
    gc.log("\n==========================================================")
    gc.log(f"V10 CLEAN LOGO NESTED TIoU_hotspot : F1={nf1:.5f} (R={nr:.4f}, P={np_:.4f}, {npr}/{ngt})")
    gc.log(f"V10 CLEAN CONSENSUS TIoU_hotspot   : F1={cf1:.5f} (R={cr:.4f}, P={cp_:.4f}, {cpr}/{cgt})")
    neg_fp_tot = 0
    for g in sorted({f["group"] for f in by_key_tr.values()}):
        gf1_n, _, _, gg, gp_n = v4tf.eval_exact_tiou(nested_mask, pos_frames, empty_frames, subset_groups={g})
        if gg > 0:
            gc.log(f"  {g} (GT={gg:3d}): Nested F1={gf1_n:.4f} ({gp_n:3d})")
        else:
            neg_fp_tot += gp_n
            gc.log(f"  {g} (Neg   ): Nested FP={gp_n:3d}")
    gc.log(f"  TOTAL Neg-group FP (G05..G12) = {neg_fp_tot}")

    # Combine Test mask across Regimes A, B, C + All-IR duplicate polygon NMS
    cons_te = np.where(n_p_te >= 28.0, cons_mw_te, cons_cm_te).astype(np.float32)
    cons_te[col_idx] = cons_col_sub

    test_mask = np.where(n_p_te >= 28.0, cons_mw_te >= tw_mono, cons_cm_te >= tc_cons)
    test_mask[col_idx] = sel_col_final
    dup_mono_sup = 0
    for ga, gb in dup_pairs_all:
        if not col_te[ga] and test_mask[ga] and test_mask[gb]:
            if cons_te[ga] >= cons_te[gb]:
                test_mask[gb] = False
            else:
                test_mask[ga] = False
            dup_mono_sup += 1
    gc.log(f"[Post-Cleanup] COLOR bleed_sup={len(bleed_pairs_final)}, COLOR dup_sup={dup_col_final}, MONO dup_sup={dup_mono_sup}")

    # =========================================================================
    # 4. Root-Cause Prediction & Official OOF Check
    # =========================================================================
    eo_crack_ir_keys = {k.replace("/EO/", "/IR/") for k, objs in base_data.items() if "/EO/" in k and any(o["label"] == "crack" for o in objs)}
    v8_c_te_ir = v8p["v8_ctx135_cnx"]["te_cause"]
    v7_te_c_ir = v7p["v7_tarc_cnx"]["te_cause"].copy(); v7_te_c_ir[col_idx] = v7p["v7_tarc_cnx"]["col_c"]
    v6_te_c_ir = v6p["v6_clean_cnx"]["te_cause"].copy(); v6_te_c_ir[col_idx] = v7p["existing"]["v6_clean_cnx"]["col_c"]
    v4_te_c_ir = 0.60 * v4c["convnext_tiny"]["te_cause"] + 0.40 * v4c["convnext_tiny_s2"]["te_cause"]
    v4_te_c_ir[col_idx] = 0.60 * v7p["existing"]["v4_cnx_s1"]["col_c"] + 0.40 * v7p["existing"]["v4_cnx_s2"]["col_c"]
    mv_te_c_ir = v5m["te_cause"].copy(); mv_te_c_ir[col_idx] = v7p["existing"]["v5_maxvit"]["col_c"]

    if ft_mono_ok:
        cnn_c_tr = (
            0.14 * _softmax4(v8p["v8_ctx135_cnx"]["oof_cause"])
            + 0.12 * _softmax4(m_ft["oof_cause"])
            + 0.22 * (0.60 * _softmax4(v4c["convnext_tiny"]["oof_cause"]) + 0.40 * _softmax4(v4c["convnext_tiny_s2"]["oof_cause"]))
            + 0.19 * _softmax4(v6p["v6_clean_cnx"]["oof_cause"])
            + 0.14 * _softmax4(v7p["v7_tarc_cnx"]["oof_cause"])
            + 0.11 * _softmax4(v5m["oof_cause"])
            + 0.08 * _softmax4(v5s["oof_cause"])
        ).astype(np.float32)
        cnn_c_te = (
            0.14 * _softmax4(v8_c_te_ir)
            + 0.12 * _softmax4(m_ft["te_cause"])
            + 0.22 * _softmax4(v4_te_c_ir)
            + 0.19 * _softmax4(v6_te_c_ir)
            + 0.14 * _softmax4(v7_te_c_ir)
            + 0.11 * _softmax4(mv_te_c_ir)
            + 0.08 * _softmax4(v5s["te_cause"])
        ).astype(np.float32)
    else:
        cnn_c_tr = (
            0.22 * _softmax4(v8p["v8_ctx135_cnx"]["oof_cause"])
            + 0.23 * (0.60 * _softmax4(v4c["convnext_tiny"]["oof_cause"]) + 0.40 * _softmax4(v4c["convnext_tiny_s2"]["oof_cause"]))
            + 0.20 * _softmax4(v6p["v6_clean_cnx"]["oof_cause"])
            + 0.15 * _softmax4(v7p["v7_tarc_cnx"]["oof_cause"])
            + 0.12 * _softmax4(v5m["oof_cause"])
            + 0.08 * _softmax4(v5s["oof_cause"])
        ).astype(np.float32)
        cnn_c_te = (
            0.22 * _softmax4(v8_c_te_ir)
            + 0.23 * _softmax4(v4_te_c_ir)
            + 0.20 * _softmax4(v6_te_c_ir)
            + 0.15 * _softmax4(v7_te_c_ir)
            + 0.12 * _softmax4(mv_te_c_ir)
            + 0.08 * _softmax4(v5s["te_cause"])
        ).astype(np.float32)

    frame_ids = np.zeros(N_tr, dtype=np.int32)
    for fi, k in enumerate(pack_ir["tr_keys"]):
        s, e = pack_ir["tr_slices"][k]
        frame_ids[s:e] = fi

    cause_ir = v5tf.train_v5_ir_cause_predictors(
        pack_ir=pack_ir, F_tr=v4d["F_tr"], F_te=v4d["F_te"],
        cnn_cause_tr=cnn_c_tr, cnn_cause_te=cnn_c_te,
        frame_ids=frame_ids, test_mask=test_mask, eo_crack_ir_keys=eo_crack_ir_keys,
    )
    te_cause_final = list(cause_ir["te_cause"])
    for idx_c in np.flatnonzero(col_te & test_mask):
        te_cause_final[int(idx_c)] = "hotspot_internal"

    packs = {"EO": pack_eo, "IR": pack_ir}
    pred_oof = gr.build_predictions_dict(
        ds["train_frames"], oof_polys, packs,
        {"EO": mres_v1["EO"]["s2"]["consensus_mask"], "IR": nested_mask},
        {"EO": mres_v1["EO"]["cause"]["oof_cause"], "IR": cause_ir["oof_cause"]},
        is_train=True,
    )
    eval_full = gc.evaluate_predictions(ds["train_frames"], pred_oof)
    mf = eval_full["metrics"]
    proj = 0.70 * mf["F1_TIoU"] + 0.30 * 1.0
    gc.log(
        f"\nFULL 2,092-FRAME OFFICIAL OOF (V10 IR + V3 EO): F1_TIoU={mf['F1_TIoU']:.5f} | ProjScore={proj:.5f} | "
        f"CauseCov={eval_full['cause_coverage']:.2f} | panel={mf['solar_panel']['F1']:.5f} crack={mf['crack']['F1']:.5f} hotspot={mf['hotspot']['F1']:.5f}"
    )

    gc.log("\n--- V10 Test Hotspot Distribution by Regime ---")
    reg_defs = [
        ("COLOR", col_te),
        ("MONO_CLOSE", (~col_te) & (n_p_te < 12)),
        ("MONO_MED", (~col_te) & (n_p_te >= 12) & (n_p_te < 28)),
        ("MONO_MH", (~col_te) & (n_p_te >= 28) & (n_p_te < 50)),
        ("MONO_WIDE", (~col_te) & (n_p_te >= 50)),
    ]
    for rname, cond in reg_defs:
        tot = int((test_mask & cond).sum())
        fc = sum(1 for k in te_keys if te_slices[k][1] > te_slices[k][0] and cond[te_slices[k][0]] and test_mask[te_slices[k][0] : te_slices[k][1]].any())
        gc.log(f"  {rname:12s}: {tot:4d} hotspots in {fc:3d} frames")
    gc.log(f"  TOTAL Test hotspots = {int(test_mask.sum())} | Causes={dict(collections.Counter(te_cause_final[int(i)] for i in np.flatnonzero(test_mask)))}")

    # =========================================================================
    # 5. Render ALL 5 Visual Audit Montages (2.5x Wide Context!)
    # =========================================================================
    by_key_te = {m["key"]: m for m in ds["test_frames"] if m["mod"] == "IR"}
    p2k = [""] * N_te
    p2j = np.zeros(N_te, dtype=np.int32)
    for k in te_keys:
        a, b = te_slices[k]
        for j in range(b - a):
            p2k[a + j] = k
            p2j[a + j] = j

    g_med_full = meta8["te_diag"]["g_med"]
    img_cache: dict[str, np.ndarray] = {}

    def _get_im(k: str) -> np.ndarray:
        if k not in img_cache:
            img_cache[k] = gc.read_im(by_key_te[k]["image"])
        return img_cache[k]

    def _tile_25x(gi: int, title: str, bcol: tuple[int, int, int], sz: int = 144) -> np.ndarray:
        k, j = p2k[gi], int(p2j[gi])
        im = _get_im(k)
        H, W = im.shape[:2]
        pts = np.asarray(te_polys[k][j], dtype=np.float32)
        x0, y0 = pts.min(axis=0); x1, y1 = pts.max(axis=0)
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        half = max(x1 - x0, y1 - y0, 8.0) * 1.35
        rx0, ry0 = int(max(0, cx - half)), int(max(0, cy - half))
        rx1, ry1 = int(min(W, cx + half)), int(min(H, cy + half))
        crop = im[ry0:ry1, rx0:rx1].copy()
        cv2.polylines(crop, [(pts - np.array([rx0, ry0], np.float32)).astype(np.int32)], True, (0, 255, 0), 1)
        t = cv2.resize(crop, (sz, sz), interpolation=cv2.INTER_LINEAR)
        cv2.rectangle(t, (0, 0), (sz - 1, sz - 1), bcol, 2)
        cv2.rectangle(t, (0, 0), (sz, 19), (0, 0, 0), -1)
        cv2.putText(t, title, (2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 255, 255), 1)
        return t

    # Montage 1: 8 Full COLOR Frames
    rows1 = []
    # [V13c clean] audit frames picked automatically: the 8 COLOR frames with the most predicted hotspots
    _col_keys = [kk for kk in te_keys if te_slices[kk][1] > te_slices[kk][0] and col_te[te_slices[kk][0]]]
    _top8 = sorted(_col_keys, key=lambda kk: (-int(test_mask[te_slices[kk][0]:te_slices[kk][1]].sum()), kk))[:8]
    for st in [Path(kk).stem for kk in _top8]:
        k = f"test/IR/image/{st}.jpg"
        im = _get_im(k)
        vis = cv2.resize(im, (640, 480), interpolation=cv2.INTER_AREA)
        sx, sy = 640.0 / im.shape[1], 480.0 / im.shape[0]
        s, e = te_slices[k]
        nb = nc = nr = 0
        for j, pts_l in enumerate(te_polys[k]):
            gi = s + j
            pts = (np.asarray(pts_l, np.float32) * [sx, sy]).astype(np.int32)
            if test_mask[gi] and m8_te[gi]:
                cv2.polylines(vis, [pts], True, (0, 255, 0), 2); nb += 1
            elif test_mask[gi]:
                cv2.polylines(vis, [pts], True, (255, 255, 0), 2); nc += 1
            elif m8_te[gi]:
                cv2.polylines(vis, [pts], True, (0, 0, 255), 2); nr += 1
        cv2.rectangle(vis, (0, 0), (640, 24), (0, 0, 0), -1)
        cv2.putText(vis, f"{st}: V10={nb+nc} (both_grn={nb}, NEW_cyn={nc}, V8drop_red={nr})", (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
        rows1.append(vis)
    p_m1 = SCRATCH_DIR / "v10_audit_8full_color.jpg"
    cv2.imencode(".jpg", np.vstack([np.hstack(rows1[r : r + 2]) for r in range(0, 8, 2)]), [int(cv2.IMWRITE_JPEG_QUALITY), 88])[1].tofile(str(p_m1))

    # Montage 2: 40 V10_NEW vs 40 V8_DROPPED in 2.5x wide context
    rng = np.random.RandomState(2026)
    v10_new_c = np.flatnonzero(col_te & test_mask & (~m8_te))
    v8_drp_c = np.flatnonzero(col_te & m8_te & (~test_mask))
    p_new = rng.choice(v10_new_c, size=min(40, len(v10_new_c)), replace=False) if len(v10_new_c) else np.array([], np.int64)
    p_drp = rng.choice(v8_drp_c, size=min(40, len(v8_drp_c)), replace=False) if len(v8_drp_c) else np.array([], np.int64)

    def _grid(idxs, pfx, bcol, cols=10):
        ts = [_tile_25x(int(gi), f"{pfx} {Path(p2k[int(gi)]).stem[5:]}:{int(p2j[int(gi)])} {cons_te[int(gi)]:.2f}", bcol) for gi in idxs]
        while len(ts) % cols != 0 or len(ts) == 0:
            ts.append(np.zeros((144, 144, 3), dtype=np.uint8))
        return np.vstack([np.hstack(ts[r : r + cols]) for r in range(0, len(ts), cols)])

    p_m2 = SCRATCH_DIR / "v10_audit_v10_new_vs_v8_drop.jpg"
    cv2.imencode(".jpg", np.vstack([_grid(p_new, "NEW", (255, 255, 0)), _grid(p_drp, "DRP", (0, 0, 255))]), [int(cv2.IMWRITE_JPEG_QUALITY), 88])[1].tofile(str(p_m2))

    # Montage 3: 50 Random V10 COLOR predictions
    col_sel_gis = np.flatnonzero(col_te & test_mask)
    p_50 = rng.choice(col_sel_gis, size=min(50, len(col_sel_gis)), replace=False)
    p_m3 = SCRATCH_DIR / "v10_audit_50_random_v10_color.jpg"
    cv2.imencode(".jpg", _grid(p_50, "V10", (0, 255, 0)), [int(cv2.IMWRITE_JPEG_QUALITY), 88])[1].tofile(str(p_m3))

    # Montage 4: ALL touching neighbors suppressed by Bleed Arbiter
    bleed_tiles = []
    for a_p, b_p in bleed_pairs_final:
        gi_a, gi_b = int(col_idx[a_p]), int(col_idx[b_p])
        k, ja, jb = p2k[gi_a], int(p2j[gi_a]), int(p2j[gi_b])
        im = _get_im(k)
        H, W = im.shape[:2]
        pa = np.asarray(te_polys[k][ja], np.float32)
        pb = np.asarray(te_polys[k][jb], np.float32)
        both_pts = np.vstack([pa, pb])
        x0, y0 = both_pts.min(axis=0); x1, y1 = both_pts.max(axis=0)
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        half = max(x1 - x0, y1 - y0, 12.0) * 0.95
        rx0, ry0 = int(max(0, cx - half)), int(max(0, cy - half))
        rx1, ry1 = int(min(W, cx + half)), int(min(H, cy + half))
        crop = im[ry0:ry1, rx0:rx1].copy()
        cv2.polylines(crop, [(pa - np.array([rx0, ry0], np.float32)).astype(np.int32)], True, (0, 255, 0), 1)
        cv2.polylines(crop, [(pb - np.array([rx0, ry0], np.float32)).astype(np.int32)], True, (0, 0, 255), 1)
        t = cv2.resize(crop, (160, 160), interpolation=cv2.INTER_LINEAR)
        cv2.rectangle(t, (0, 0), (160, 20), (0, 0, 0), -1)
        cv2.putText(t, f"{Path(k).stem[5:]} G:{ctx_only_sub[a_p]:.2f} R:{ctx_only_sub[b_p]:.2f}", (2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 255, 255), 1)
        bleed_tiles.append(t)
    cols_b = 8
    while len(bleed_tiles) % cols_b != 0 or len(bleed_tiles) == 0:
        bleed_tiles.append(np.zeros((160, 160, 3), dtype=np.uint8))
    p_m4 = SCRATCH_DIR / "v10_audit_bleed_suppressed.jpg"
    cv2.imencode(".jpg", np.vstack([np.hstack(bleed_tiles[r : r + cols_b]) for r in range(0, len(bleed_tiles), cols_b)]), [int(cv2.IMWRITE_JPEG_QUALITY), 88])[1].tofile(str(p_m4))

    # Montage 5: ALL V10 MONO_CLOSE/MED predictions + ALL V8_DROPPED_MONO
    mono_v10 = np.flatnonzero((~col_te) & (n_p_te < 28) & test_mask)
    mono_v8_drp = np.flatnonzero((~col_te) & (n_p_te < 28) & m8_te & (~test_mask))
    p_m5 = SCRATCH_DIR / "v10_audit_mono_cm.jpg"
    cv2.imencode(".jpg", np.vstack([_grid(mono_v10, "M10", (0, 255, 0)), _grid(mono_v8_drp, "MDRP", (0, 0, 255))]), [int(cv2.IMWRITE_JPEG_QUALITY), 88])[1].tofile(str(p_m5))

    gc.log(f"Rendered all 5 V10 audit montages -> {SCRATCH_DIR} (V10_NEW_C={len(v10_new_c)}, V8_DRP_C={len(v8_drp_c)}, Bleed={len(bleed_pairs_final)}, MONO_CM={len(mono_v10)}, MONO_DRP={len(mono_v8_drp)})")

    if audit_only:
        return {"best_t_col": best_t_col, "total_hs": int(test_mask.sum())}

    # =========================================================================
    # 6. Export V10 Submission JSON + Official Format Check
    # =========================================================================
    v10_sub: dict[str, list[dict[str, Any]]] = {}
    eo_cracks = 0
    for k in ds["test_keys"]:
        objs = base_data[k]
        if "/EO/" in k:
            v10_sub[k] = [dict(o) for o in objs]
            eo_cracks += sum(1 for o in objs if o["label"] == "crack")
        else:
            s, e = te_slices[k]
            f_mask = test_mask[s:e]
            f_causes = te_cause_final[s:e]
            polys_k = te_polys[k]
            new_objs = []
            for o, p_raw, is_hs, c_name in zip(objs, polys_k, f_mask, f_causes):
                assert _poly_iou(o["points"], p_raw) > 0.99
                if bool(is_hs):
                    new_objs.append({"label": "hotspot", "points": o["points"], "reason": gc.REASONS[c_name]})
                else:
                    new_objs.append({"label": "solar_panel", "points": o["points"]})
            v10_sub[k] = new_objs

    ts = gc.stamp()
    out_json = gc.OUT_DIR / f"summit_v10_dactx_{ts}_v10.json"
    with out_json.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(v10_sub, ensure_ascii=False, indent=2, allow_nan=False))

    ok_official, official_msg = gc.check_submission_official(out_json, ds["kit_dir"])

    by_key_te_all = {m["key"]: m for m in ds["test_frames"]}
    invalid_shapely = 0
    oob_cnt = 0
    lbl_cnt = collections.Counter()
    sub_cnt = collections.Counter()
    for k in ds["test_keys"]:
        im = gc.read_im(by_key_te_all[k]["image"])
        h, w = im.shape[:2]
        for o in v10_sub[k]:
            lbl_cnt[o["label"]] += 1
            if o["label"] in ("crack", "hotspot"):
                sub_cnt[gc.subtype(o["label"], o.get("reason"))] += 1
            for x, y_v in o["points"]:
                if not (0.0 <= float(x) < float(w) and 0.0 <= float(y_v) < float(h)):
                    oob_cnt += 1
            if not Polygon(o["points"]).is_valid:
                invalid_shapely += 1

    raw_bytes = out_json.read_bytes()
    has_bom = raw_bytes.startswith(b"\xef\xbb\xbf")
    crlf_cnt = raw_bytes.count(b"\r\n")
    report_path = REPORT_DIR / f"validation_report_v10_{ts}.txt"
    rep = "\n".join([
        "========================================================================================",
        "AI CUP 2026 SOLAR V10 SUBMISSION EXPORT & AUDIT REPORT",
        "========================================================================================",
        f"Submission Path   : {out_json}",
        f"File Size         : {len(raw_bytes):,} bytes ({len(raw_bytes)/(1024*1024):.2f} MiB)",
        f"SHA-256           : {_sha256(out_json)}",
        f"BOM={has_bom} | CRLF={crlf_cnt} | InvalidShapely={invalid_shapely} | OOB={oob_cnt}",
        f"EO Cracks         : {eo_cracks}",
        f"Label Counts      : {dict(lbl_cnt)}",
        f"Root-Cause Counts : {dict(sub_cnt)} ({len(sub_cnt)}/6 covered)",
        f"Gates             : ft_col_ok={ft_col_ok}, ft_mono_ok={ft_mono_ok}",
        f"Thresholds        : t_col={best_t_col:.3f} (bleed_sup={len(bleed_pairs_final)}, dup_sup={dup_col_final}+{dup_mono_sup}) | tw_mono={tw_mono:.3f} | tc_close={tc_cons:.3f} (alpha={alpha_cons:.2f}, geom_guard={use_geom_guard})",
        f"Full LOGO OOF     : F1_TIoU={mf['F1_TIoU']:.5f} | ProjScore={proj:.5f} | hotspot={mf['hotspot']['F1']:.5f} | Consensus={cf1:.5f} | neg_FP={neg_fp_tot}",
        f"COLOR Ens Metrics : trk_corr={tc_ens:.4f} | Top1200_agree={ag_ens:.4f} | g_bins={gd_ens}",
        f"Official Checker  : ok={ok_official}",
        official_msg.strip(),
        f"Audit 1 (Full)    : {p_m1}",
        f"Audit 2 (Diff)    : {p_m2}",
        f"Audit 3 (Rand50)  : {p_m3}",
        f"Audit 4 (Bleed)   : {p_m4}",
        f"Audit 5 (MonoCM)  : {p_m5}",
        "========================================================================================",
    ]) + "\n"
    report_path.write_text(rep, encoding="utf-8")
    print(rep)

    fus_out = {
        "best_t_col": best_t_col, "tw_mono": tw_mono, "tc_cons": tc_cons, "alpha_cons": alpha_cons,
        "ft_col_ok": ft_col_ok, "ft_mono_ok": ft_mono_ok,
        "bleed_sup": len(bleed_pairs_final), "dup_sup": dup_col_final + dup_mono_sup,
        "cons_te": cons_te, "test_mask": test_mask, "nested_mask": nested_mask,
        "te_cause_final": te_cause_final, "out_json": str(out_json), "report_path": str(report_path),
        "eval_full": eval_full,
    }
    with (ART10 / "v10_fusion_results.pkl").open("wb") as f:
        pickle.dump(fus_out, f, protocol=pickle.HIGHEST_PROTOCOL)

    if not ok_official or invalid_shapely > 0 or oob_cnt > 0 or len(sub_cnt) < 6 or eo_cracks != 48:
        raise RuntimeError("V10 export failed strict audit checks!")
    gc.log(f"V10 Step 2 finished cleanly in {time.time()-t0:.1f}s")
    return fus_out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--t-col", type=float, default=None)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    main(t_col_override=args.t_col, audit_only=args.audit_only)
