"""V8 Step 3: Clean 6-Stream Fusion, Gated Ring, Clean MONO, 3x3 Context Visual Audit & Official Export."""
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
for _p in (str(CODE_DIR), str(V4_DIR), str(V5_DIR), str(V6_DIR), str(V7_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

import gemini_common as gc
import gemini_models as gm
import gemini_run as gr
import v4_train_fusion as v4tf
import v5_train_fusion as v5tf

ART4 = CODE_DIR / "artifacts_v4"
ART5 = CODE_DIR / "artifacts_v5"
ART6 = CODE_DIR / "artifacts_v6"
ART7 = CODE_DIR / "artifacts_v7"
ART8 = CODE_DIR / "artifacts_v8"
ART8.mkdir(parents=True, exist_ok=True)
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


def _f_beta(rec: float, prec: float, beta: float = 0.80) -> float:
    if rec <= 0.0 or prec <= 0.0:
        return 0.0
    b2 = beta * beta
    return float((1.0 + b2) * prec * rec / (b2 * prec + rec))


def _calibrate_val_per_fold_q92(val_z: np.ndarray, y_val: np.ndarray, val_fold_logo: np.ndarray) -> np.ndarray:
    """Calibrate raw SynVal logits per LOGO fold using that fold's negative (q50, q92)."""
    out = np.zeros_like(val_z, dtype=np.float32)
    for fold in sorted(set(int(f) for f in val_fold_logo)):
        vm = val_fold_logo == fold
        neg = vm & (y_val == 0)
        q50 = float(np.percentile(val_z[neg], 50.0))
        q92 = float(np.percentile(val_z[neg], 92.0))
        sc = max(q92 - q50, 0.50)
        out[vm] = (val_z[vm] - q50) / sc
    return out


def main(t_col_override: float | None = None) -> None:
    t0 = time.time()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)

    ds = gc.load_dataset_index()
    with (gc.ART_DIR / "oof_polygons_v1.pkl").open("rb") as f:
        oof_polys = pickle.load(f)
    with (gc.ART_DIR / "test_polygons_v1.pkl").open("rb") as f:
        te_polys = pickle.load(f)
    with (gc.ART_DIR / "features_IR_v1.pkl").open("rb") as f:
        pack_ir = pickle.load(f)
    with (gc.ART_DIR / "features_EO_v1.pkl").open("rb") as f:
        pack_eo = pickle.load(f)
    with (gc.ART_DIR / "flight_graphs_v1.pkl").open("rb") as f:
        graphs = pickle.load(f)
    with (gc.ART_DIR / "models_results_v1.pkl").open("rb") as f:
        mres_v1 = pickle.load(f)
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
    with (ART6 / "v6_rpure_meta.pkl").open("rb") as f:
        meta6 = pickle.load(f)
    with (ART6 / "v6_model_preds.pkl").open("rb") as f:
        v6p = pickle.load(f)
    with (ART7 / "v7_tarc_meta.pkl").open("rb") as f:
        meta7 = pickle.load(f)
    with (ART7 / "v7_model_preds.pkl").open("rb") as f:
        v7p = pickle.load(f)
    with (ART8 / "v8_ctx135_meta.pkl").open("rb") as f:
        meta8 = pickle.load(f)
    with (ART8 / "v8_model_preds.pkl").open("rb") as f:
        v8p = pickle.load(f)

    v1_files = sorted(gc.OUT_DIR.glob("summit_v1_*_v1.json"))
    v7_files = sorted(gc.OUT_DIR.glob("summit_v7_*_v7.json"))
    assert v1_files and v7_files and BASE_V3_FIX.exists()
    s1_sub = json.loads(v1_files[-1].read_text(encoding="utf-8"))
    s7_sub = json.loads(v7_files[-1].read_text(encoding="utf-8"))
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

    assert np.array_equal(meta8["val_tr_indices"], meta6["val_tr_indices"])
    assert np.array_equal(meta8["val_tr_indices"], meta7["val_tr_indices"])
    assert np.array_equal(meta8["col_idx"], meta6["col_idx"])

    def _sub_mask(sub: dict[str, list[dict[str, Any]]]) -> np.ndarray:
        m = np.zeros(N_te, dtype=bool)
        for k in te_keys:
            a, b = te_slices[k]
            for j, o in enumerate(sub[k]):
                if o["label"] == "hotspot":
                    m[a + j] = True
        return m

    m1_te, m7_te = _sub_mask(s1_sub), _sub_mask(s7_sub)
    by_key_tr = {m["key"]: m for m in ds["train_frames"] if m["mod"] == "IR"}
    pos_frames, empty_frames = v4tf.precompute_exact_ir_tiou(pack_ir["tr_keys"], pack_ir["tr_slices"], by_key_tr, oof_polys)
    g_ir = graphs["IR"]

    # =========================================================================
    # 1. REGIME A: COLOR (200 frames, 16,390 panels) — Clean 6-Stream Ensemble
    # =========================================================================
    col_idx = meta8["col_idx"]
    y_val = meta8["y_val"].astype(np.int32)
    val_tr_indices = meta8["val_tr_indices"]
    val_fold_logo = np.array([LOGO_FOLD[str(g)] for g in meta8["groups_val"]], dtype=np.int32)
    g_med_col = meta8["te_diag"]["g_med"][col_idx]
    ring_any_col = meta8["te_diag"]["ring_any"][col_idx].astype(bool)
    n_ring = int(ring_any_col.sum())

    # Raw val_z & col_z across our 5 clean, non-distorted streams (NO EffB2, NO v4_cn1/cn2/r34!)
    streams_spec = [
        ("v8_ctx135_cnx", 0.40, v8p["v8_ctx135_cnx"]["val_z"], v8p["v8_ctx135_cnx"]["col_z"]),
        ("v6_clean_cnx_t", 0.22, v7p["existing"]["v6_clean_cnx"]["val_z"], v7p["existing"]["v6_clean_cnx"]["col_z"]),
        ("v7_tarc_cnx", 0.14, v7p["v7_tarc_cnx"]["val_z"], v7p["v7_tarc_cnx"]["col_z"]),
        ("v5_maxvit_t", 0.12, v7p["existing"]["v5_maxvit"]["val_z"], v7p["existing"]["v5_maxvit"]["col_z"]),
        ("v6_rpure_cnx", 0.12, v6p["v6_clean_cnx"]["val_z"], v6p["v6_clean_cnx"]["col_z"]),
    ]

    has_t = np.zeros(N_te, dtype=bool)
    for gl in g_ir["te_tracks_strict"]:
        if len(gl) > 1:
            has_t[gl] = True
    hc_col = has_t[col_idx]
    g_bins = [(0, 110), (110, 145), (145, 175), (175, 200), (200, 220), (220, 260)]
    g_masks = [(g_med_col >= lo) & (g_med_col < hi) for lo, hi in g_bins]

    def _color_metrics(sc_sub: np.ndarray) -> tuple[float, float, list[float]]:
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

    gc.log("\n=== Regime A (COLOR): Clean 5-Stream (p50, p92) + Gated Ring Repair ===")
    base_col_val = np.zeros(len(y_val), dtype=np.float32)
    base_col_sub = np.zeros(len(col_idx), dtype=np.float32)
    for sname, wt, vz_raw, cz_raw in streams_spec:
        vz_n = _calibrate_val_per_fold_q92(vz_raw, y_val, val_fold_logo)
        q50_c = float(np.percentile(cz_raw, 50.0))
        q92_c = float(np.percentile(cz_raw, 92.0))
        sc_c = max(q92_c - q50_c, 0.50)
        zc_n = (cz_raw - q50_c) / sc_c
        pv = _sigmoid((vz_n - 1.55) * 1.15)
        pc = _sigmoid((zc_n - 1.55) * 1.15)
        base_col_val += wt * pv
        base_col_sub += wt * pc
        ap_s = float(average_precision_score(y_val, pv))
        tc_s, ag_s, gd_s = _color_metrics(pc)
        gc.log(
            f"  {sname:16s} (w={wt:.2f}): COL q50={q50_c:+5.2f} q92={q92_c:+5.2f} sc={sc_c:4.2f} | "
            f"SynVal_AP={ap_s:.4f} | trk_corr={tc_s:.4f} | Top1200_agree={ag_s:.4f} | g_bins={gd_s}"
        )

    # Gated ring boost (+0.08 ONLY when base >= 0.28 and genuine strong ring!)
    val_ring_strong = (meta8["val_diag"]["dip_max"] >= 32.0) & (meta8["val_diag"]["dip_cnt"] >= 30) & meta8["val_diag"]["ring_any"]
    col_ring_strong = (meta8["te_diag"]["dip_max"][col_idx] >= 32.0) & (meta8["te_diag"]["dip_cnt"][col_idx] >= 30) & ring_any_col
    val_gate = val_ring_strong & (base_col_val >= 0.28)
    col_gate = col_ring_strong & (base_col_sub >= 0.28)
    base_col_val = np.clip(base_col_val + 0.08 * val_gate.astype(np.float32), 0.0, 1.0)
    base_col_sub = np.clip(base_col_sub + 0.08 * col_gate.astype(np.float32), 0.0, 1.0)
    gc.log(
        f"  [Gated Ring +0.08] Val={int(val_gate.sum())}/{int(val_ring_strong.sum())} | "
        f"Test_COL={int(col_gate.sum())}/{int(col_ring_strong.sum())} (suppressed {int((col_ring_strong & ~col_gate).sum())} smooth <0.28 candidates)"
    )

    ts_iv, tw_iv = gm._compute_loo_track_means(base_col_val, meta8["val_trks_strict"], meta8["val_trks_wide"])
    cons_col_val = (0.72 * base_col_val + 0.28 * (0.65 * ts_iv + 0.35 * tw_iv)).astype(np.float32)

    base_col_te_full = np.zeros(N_te, dtype=np.float32)
    base_col_te_full[col_idx] = base_col_sub
    ts_ct, tw_ct = gm._compute_loo_track_means(base_col_te_full, g_ir["te_tracks_strict"], g_ir["te_tracks_wide"])
    cons_col_te_full = (0.72 * base_col_te_full + 0.28 * (0.65 * ts_ct + 0.35 * tw_ct)).astype(np.float32)
    cons_col_sub = cons_col_te_full[col_idx]

    wide_val_groups = {"G02", "G06", "G09", "G12"}
    tc_ens, ag_ens, gd_ens = _color_metrics(cons_col_sub)
    gc.log(
        f"  ENSEMBLE COLOR: Base SynVal AP={average_precision_score(y_val, base_col_val):.4f} -> "
        f"Tracked AP={average_precision_score(y_val, cons_col_val):.4f} | trk_corr={tc_ens:.4f} | Top1200_agree={ag_ens:.4f} | g_bins={gd_ens}"
    )
    gc.log("  --- COLOR Calibration Operating Table ---")

    t_grid = np.linspace(0.30, 0.56, 53)
    val_tbl = []
    raw_best_cf1, raw_best_t_col = -1.0, 0.40
    for tc in t_grid:
        m_full = np.zeros(N_tr, dtype=bool)
        m_full[val_tr_indices] = cons_col_val >= float(tc)
        f1, rec, prec, _, npr = v4tf.eval_exact_tiou(m_full, pos_frames, empty_frames, subset_groups=wide_val_groups)
        sel = cons_col_sub >= float(tc)
        te_cnt = int(sel.sum())
        v1_r = int((sel & m1_te[col_idx]).sum()) / 353.0
        ring_r = int((sel & ring_any_col).sum()) / max(n_ring, 1)

        in_sel = np.zeros(N_te, dtype=bool)
        in_sel[col_idx[sel]] = True
        ts_sel, _ = gm._compute_loo_track_means(in_sel.astype(np.float32), g_ir["te_tracks_strict"], g_ir["te_tracks_wide"])
        sel_hc = sel & hc_col
        agree_t = float(ts_sel[col_idx][sel_hc].mean()) if int(sel_hc.sum()) > 0 else 0.0

        val_tbl.append((float(tc), f1, rec, prec, npr, te_cnt, v1_r, ring_r, agree_t))
        if f1 > raw_best_cf1:
            raw_best_cf1, raw_best_t_col = f1, float(tc)

    if t_col_override is not None:
        best_t_col = float(t_col_override)
        best_cf1 = min(val_tbl, key=lambda r: abs(r[0] - best_t_col))[1]
        gc.log(f"  [Override] t_color={best_t_col:.3f} (SynVal TIoU={best_cf1:.4f} | raw opt={raw_best_t_col:.3f}, TIoU={raw_best_cf1:.4f})")
    else:
        elig = [r for r in val_tbl if 1050 <= r[5] <= 1380 and r[6] >= 0.90 and r[7] >= 0.72]
        if not elig:
            elig = [r for r in val_tbl if 1000 <= r[5] <= 1450 and r[6] >= 0.88]
        if elig:
            chosen = max(elig, key=lambda r: r[1])
            best_t_col, best_cf1 = chosen[0], chosen[1]
        else:
            best_t_col, best_cf1 = raw_best_t_col, raw_best_cf1
        gc.log(f"  [Auto-Selected] t_color={best_t_col:.3f} (SynVal TIoU={best_cf1:.4f} | raw opt={raw_best_t_col:.3f}, TIoU={raw_best_cf1:.4f})")

    show_ts = {0.32, 0.34, 0.36, 0.38, 0.40, 0.42, 0.44, 0.46, 0.48, 0.50, round(raw_best_t_col, 3), round(best_t_col, 3)}
    for tc, f1, rec, prec, npr, te_cnt, v1_r, ring_r, agree_t in val_tbl:
        if round(tc, 3) in show_ts:
            sel = cons_col_sub >= tc
            sel_full = np.zeros(N_te, dtype=bool)
            sel_full[col_idx] = sel
            v7_k = int((sel_full & m7_te).sum())
            new_h = int((sel_full & ~m7_te).sum())
            drp_h = int((col_te & m7_te & ~sel_full).sum())
            bstr = " ".join(f"{100*(sel&gm_k).sum()/max(int(gm_k.sum()),1):4.1f}%" for gm_k in g_masks)
            mark = " <-- CHOSEN" if abs(tc - best_t_col) < 1e-4 else (" (raw_opt)" if abs(tc - raw_best_t_col) < 1e-4 else "")
            gc.log(
                f"    t={tc:.3f} | SynVal={f1:.4f}(R={rec:.2f} P={prec:.2f} {npr:3d}/190) | COL={te_cnt:4d} "
                f"V1={v1_r:.0%} V7k={v7_k:4d} NEW={new_h:3d} DRP={drp_h:3d} ring={ring_r:.0%} agr={agree_t:.3f} | g_bins[{bstr}]{mark}"
            )

    # =========================================================================
    # 2. REGIME B: MONO_WIDE (is_col == False & n >= 28)
    # =========================================================================
    v4_cnx_oof = 0.60 * v4c["convnext_tiny"]["oof_z_cal"] + 0.40 * v4c["convnext_tiny_s2"]["oof_z_cal"]
    v4_cnx_te = 0.60 * v4c["convnext_tiny"]["te_z_cal"] + 0.40 * v4c["convnext_tiny_s2"]["te_z_cal"]
    v8_cnx_oof, v8_cnx_te = v8p["v8_ctx135_cnx"]["oof_z_cal"], v8p["v8_ctx135_cnx"]["te_z_cal"]
    v8_eff_oof, v8_eff_te = v8p["v8_ctx135_effb2"]["oof_z_cal"], v8p["v8_ctx135_effb2"]["te_z_cal"]
    v6_cnx_oof, v6_cnx_te = v6p["v6_clean_cnx"]["oof_z_cal"], v6p["v6_clean_cnx"]["te_z_cal"]
    v7_cnx_oof, v7_cnx_te = v7p["v7_tarc_cnx"]["oof_z_cal"], v7p["v7_tarc_cnx"]["te_z_cal"]
    mv_oof, mv_te = v5m["oof_z_cal"], v5m["te_z_cal"]
    rn_oof, rn_te = pack_ir["rnet_tr"][:, 0], pack_ir["rnet_te"][:, 0]

    w_tr_neg = (n_p_tr >= 28.0) & (y == 0)

    def _norm_w(o: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q50 = float(np.median(o[w_tr_neg]))
        q99 = float(np.percentile(o[w_tr_neg], 99.0))
        sc = max(q99 - q50, 0.2)
        return (o - q50) / sc, (t - q50) / sc

    w_v8c_o, w_v8c_t = _norm_w(v8_cnx_oof, v8_cnx_te)
    w_c6_o, w_c6_t = _norm_w(v6_cnx_oof, v6_cnx_te)
    w_c7_o, w_c7_t = _norm_w(v7_cnx_oof, v7_cnx_te)
    w_c4_o, w_c4_t = _norm_w(v4_cnx_oof, v4_cnx_te)
    w_mv_o, w_mv_t = _norm_w(mv_oof, mv_te)
    w_rn_o, w_rn_t = _norm_w(rn_oof, rn_te)

    base_mw_oof = (
        0.30 * _sigmoid((w_v8c_o - 1.0) * 1.8)
        + 0.22 * _sigmoid((w_c6_o - 1.0) * 1.8)
        + 0.16 * _sigmoid((w_c7_o - 1.0) * 1.8)
        + 0.12 * _sigmoid((w_c4_o - 1.0) * 1.8)
        + 0.12 * _sigmoid((w_mv_o - 1.0) * 1.8)
        + 0.08 * _sigmoid((w_rn_o - 1.0) * 1.8)
    ).astype(np.float32)
    base_mw_te = (
        0.30 * _sigmoid((w_v8c_t - 1.0) * 1.8)
        + 0.22 * _sigmoid((w_c6_t - 1.0) * 1.8)
        + 0.16 * _sigmoid((w_c7_t - 1.0) * 1.8)
        + 0.12 * _sigmoid((w_c4_t - 1.0) * 1.8)
        + 0.12 * _sigmoid((w_mv_t - 1.0) * 1.8)
        + 0.08 * _sigmoid((w_rn_t - 1.0) * 1.8)
    ).astype(np.float32)

    ts_mwo, tw_mwo = gm._compute_loo_track_means(base_mw_oof, g_ir["tr_tracks_strict"], g_ir["tr_tracks_wide"])
    ts_mwt, tw_mwt = gm._compute_loo_track_means(base_mw_te, g_ir["te_tracks_strict"], g_ir["te_tracks_wide"])
    cons_mw_oof = (0.72 * base_mw_oof + 0.28 * (0.65 * ts_mwo + 0.35 * tw_mwo)).astype(np.float32)
    cons_mw_te = (0.72 * base_mw_te + 0.28 * (0.65 * ts_mwt + 0.35 * tw_mwt)).astype(np.float32)

    row_to_frame = np.empty(N_te, dtype=object)
    for k, (s, e) in te_slices.items():
        row_to_frame[s:e] = k
    parent = {k: k for k in te_keys}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for grp_l in g_ir["te_tracks_wide"]:
        if len(grp_l) > 1:
            fs = list({row_to_frame[i] for i in grp_l})
            for jj in range(1, len(fs)):
                ra, rb = find(fs[0]), find(fs[jj])
                if ra != rb:
                    parent[ra] = rb
    comps = collections.defaultdict(list)
    for k in te_keys:
        comps[find(k)].append(k)
    comp00_keys = comps[find("test/IR/image/test_009.jpg")]
    comp00_max = max(float(cons_mw_te[te_slices[k][0] : te_slices[k][1]].max()) for k in comp00_keys)

    best_mw_f1, raw_tw_mono = -1.0, 0.56
    for tw_t in np.linspace(0.42, 0.72, 61):
        m_sub = (n_p_tr >= 28.0) & (cons_mw_oof >= float(tw_t))
        f1, _, _, _, _ = v4tf.eval_exact_tiou(m_sub, pos_frames, empty_frames, subset_groups=wide_val_groups)
        if f1 > best_mw_f1:
            best_mw_f1, raw_tw_mono = f1, float(tw_t)
    min_safe_tw = float(np.ceil((comp00_max + 0.005) * 200.0) / 200.0)
    tw_mono = max(raw_tw_mono, min_safe_tw)
    f1_tw, _, _, _, _ = v4tf.eval_exact_tiou((n_p_tr >= 28.0) & (cons_mw_oof >= tw_mono), pos_frames, empty_frames, subset_groups=wide_val_groups)
    gc.log(
        f"\n=== Regime B (MONO_WIDE): Clean LOGO Wide AP={average_precision_score(y[n_p_tr>=28.0], cons_mw_oof[n_p_tr>=28.0]):.4f} | "
        f"raw_opt={raw_tw_mono:.3f} (TIoU={best_mw_f1:.4f}) | comp00_max={comp00_max:.3f} -> tw_mono={tw_mono:.3f} (TIoU={f1_tw:.4f}) ==="
    )

    # =========================================================================
    # 3. REGIME C: MONO_CLOSE / MONO_MED (is_col == False & n < 28)
    # =========================================================================
    base_cm_oof = (
        0.15 * _sigmoid((v8_cnx_oof - 1.0) * 2.0)
        + 0.25 * _sigmoid((v4_cnx_oof - 1.0) * 2.0)
        + 0.22 * _sigmoid((v6_cnx_oof - 1.0) * 2.0)
        + 0.16 * _sigmoid((v7_cnx_oof - 1.0) * 2.0)
        + 0.12 * _sigmoid((mv_oof - 1.0) * 2.0)
        + 0.10 * _sigmoid(v4f["tab_oof_z"])
    ).astype(np.float32)
    base_cm_te = (
        0.15 * _sigmoid((v8_cnx_te - 1.0) * 2.0)
        + 0.25 * _sigmoid((v4_cnx_te - 1.0) * 2.0)
        + 0.22 * _sigmoid((v6_cnx_te - 1.0) * 2.0)
        + 0.16 * _sigmoid((v7_cnx_te - 1.0) * 2.0)
        + 0.12 * _sigmoid((mv_te - 1.0) * 2.0)
        + 0.10 * _sigmoid(v4f["tab_te_z"])
    ).astype(np.float32)

    ts_cmo, tw_cmo = gm._compute_loo_track_means(base_cm_oof, g_ir["tr_tracks_strict"], g_ir["tr_tracks_wide"])
    ts_cmt, tw_cmt = gm._compute_loo_track_means(base_cm_te, g_ir["te_tracks_strict"], g_ir["te_tracks_wide"])
    cons_cm0_oof = (0.72 * base_cm_oof + 0.28 * (0.65 * ts_cmo + 0.35 * tw_cmo)).astype(np.float32)
    cons_cm0_te = (0.72 * base_cm_te + 0.28 * (0.65 * ts_cmt + 0.35 * tw_cmt)).astype(np.float32)

    # Check Bad-Polygon Geometry Guard strictly on Train OOF (enable ONLY if 0 Train GT lost!)
    pg_tr = meta8["poly_geom_tr"]  # [area, area_rel, aspect, solidity, min_dim]
    pg_te = meta8["poly_geom_te"]
    bad_tr = (pg_tr[:, 3] < 0.72) | (pg_tr[:, 2] > 4.2) | (pg_tr[:, 1] < 0.22)
    bad_te = (pg_te[:, 3] < 0.72) | (pg_te[:, 2] > 4.2) | (pg_te[:, 1] < 0.22)
    gt_lost_guard = int(((y == 1) & (n_p_tr < 28.0) & bad_tr).sum())
    te_cm_guard_hits = int(((~col_te) & (n_p_te < 28.0) & m7_te & bad_te).sum())
    use_geom_guard = gt_lost_guard == 0
    gc.log(
        f"\n[Bad-Poly Geometry Guard] Train GT lost (n<28) = {gt_lost_guard}, negs caught = {int(((y==0)&(n_p_tr<28.0)&bad_tr).sum())}, "
        f"V7 Test MONO_CM hits = {te_cm_guard_hits} -> enabled={use_geom_guard}"
    )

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
        gc.log(f"  Close Holdout F{hold_fold} (beta=0.80, precision-guarded): score={bf_b:.4f}, alpha={bpair[0]:.2f}, tc={bpair[1]:.3f}")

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
    gc.log(f"V8 CLEAN LOGO NESTED TIoU_hotspot : F1={nf1:.5f} (R={nr:.4f}, P={np_:.4f}, {npr}/{ngt})")
    gc.log(f"V8 CLEAN CONSENSUS TIoU_hotspot   : F1={cf1:.5f} (R={cr:.4f}, P={cp_:.4f}, {cpr}/{ngt})")
    neg_fp_tot = 0
    for g in sorted({f["group"] for f in by_key_tr.values()}):
        gf1_n, _, _, gg, gp_n = v4tf.eval_exact_tiou(nested_mask, pos_frames, empty_frames, subset_groups={g})
        if gg > 0:
            gc.log(f"  {g} (GT={gg:3d}): Nested F1={gf1_n:.4f} ({gp_n:3d})")
        else:
            neg_fp_tot += gp_n
            gc.log(f"  {g} (Neg   ): Nested FP={gp_n:3d}")
    gc.log(f"  TOTAL Neg-group FP (G05..G12) = {neg_fp_tot}")

    # Combine Test Predictions across Regimes A, B, C
    cons_te = np.where(col_te, cons_col_te_full, np.where(n_p_te >= 28.0, cons_mw_te, cons_cm_te)).astype(np.float32)
    test_mask = np.where(
        col_te,
        cons_col_te_full >= best_t_col,
        np.where(n_p_te >= 28.0, cons_mw_te >= tw_mono, cons_cm_te >= tc_cons),
    )

    # =========================================================================
    # 4. Root-Cause Prediction (6/6 locked, 100% internal in COLOR)
    # =========================================================================
    eo_crack_ir_keys = {k.replace("/EO/", "/IR/") for k, objs in base_data.items() if "/EO/" in k and any(o["label"] == "crack" for o in objs)}

    v8_c_te_ir = v8p["v8_ctx135_cnx"]["te_cause"]
    v7_te_c_ir = v7p["v7_tarc_cnx"]["te_cause"].copy(); v7_te_c_ir[col_idx] = v7p["v7_tarc_cnx"]["col_c"]
    v6_te_c_ir = v6p["v6_clean_cnx"]["te_cause"].copy(); v6_te_c_ir[col_idx] = v7p["existing"]["v6_clean_cnx"]["col_c"]
    v4_te_c_ir = 0.60 * v4c["convnext_tiny"]["te_cause"] + 0.40 * v4c["convnext_tiny_s2"]["te_cause"]
    v4_te_c_ir[col_idx] = 0.60 * v7p["existing"]["v4_cnx_s1"]["col_c"] + 0.40 * v7p["existing"]["v4_cnx_s2"]["col_c"]
    mv_te_c_ir = v5m["te_cause"].copy(); mv_te_c_ir[col_idx] = v7p["existing"]["v5_maxvit"]["col_c"]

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
        f"\nFULL 2,092-FRAME OFFICIAL OOF (V8 IR + V3 EO): F1_TIoU={mf['F1_TIoU']:.5f} | ProjScore={proj:.5f} | "
        f"CauseCov={eval_full['cause_coverage']:.2f} | panel={mf['solar_panel']['F1']:.5f} crack={mf['crack']['F1']:.5f} hotspot={mf['hotspot']['F1']:.5f}"
    )

    # =========================================================================
    # 5. Test Breakdown & Component Checks
    # =========================================================================
    gc.log("\n--- V8 Test Hotspot Distribution by Regime ---")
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
    gc.log(f"  TOTAL Test hotspots = {int(test_mask.sum())} | Test Root-Cause dist = {dict(collections.Counter(te_cause_final[int(i)] for i in np.flatnonzero(test_mask)))}")

    gc.log("--- Key MONO Wide Flight Components ---")
    comp_counts = {}
    for cname, anc in [
        ("Comp00(clean)", "test/IR/image/test_009.jpg"),
        ("Comp01(MH)", "test/IR/image/test_027.jpg"),
        ("Comp02(wide)", "test/IR/image/test_111.jpg"),
        ("Comp07(wide)", "test/IR/image/test_021.jpg"),
    ]:
        cks = comps[find(anc)]
        npf = sum(1 for k in cks if test_mask[te_slices[k][0] : te_slices[k][1]].any())
        npt = sum(int(test_mask[te_slices[k][0] : te_slices[k][1]].sum()) for k in cks)
        comp_counts[cname] = (len(cks), npf, npt)
        gc.log(f"  {cname:16s}: frames={len(cks):2d}, pos_frames={npf:2d}, total_hotspots={npt:3d}")

    gc.log("--- Key Specific IR Frames ---")
    for stem in ("test_301", "test_459", "test_418", "test_364", "test_469", "test_223", "test_034", "test_009", "test_054", "test_028", "test_046"):
        k_ir = f"test/IR/image/{stem}.jpg"
        s, e = te_slices[k_ir]
        mx = float(cons_te[s:e].max()) if e > s else 0.0
        cnt = int(test_mask[s:e].sum())
        cnt_v7 = int(m7_te[s:e].sum())
        gc.log(f"  {stem}: n={e-s:3d} V8_det={cnt:2d} (V7={cnt_v7:2d}) max_score={mx:.4f}")

    # =========================================================================
    # 6. Export Submission JSON + Official Format Check + 3x3 Context Visual Audit
    # =========================================================================
    v8_sub: dict[str, list[dict[str, Any]]] = {}
    eo_cracks = 0
    for k in ds["test_keys"]:
        objs = base_data[k]
        if "/EO/" in k:
            v8_sub[k] = [dict(o) for o in objs]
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
            v8_sub[k] = new_objs

    ts = gc.stamp()
    out_json = gc.OUT_DIR / f"summit_v8_ctx135_{ts}_v8.json"
    with out_json.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(v8_sub, ensure_ascii=False, indent=2, allow_nan=False))

    ok_official, official_msg = gc.check_submission_official(out_json, ds["kit_dir"])

    by_key_te = {m["key"]: m for m in ds["test_frames"]}
    invalid_shapely = 0
    oob_cnt = 0
    lbl_cnt = collections.Counter()
    sub_cnt = collections.Counter()
    for k in ds["test_keys"]:
        im = gc.read_im(by_key_te[k]["image"])
        h, w = im.shape[:2]
        for o in v8_sub[k]:
            lbl_cnt[o["label"]] += 1
            if o["label"] in ("crack", "hotspot"):
                sub_cnt[gc.subtype(o["label"], o.get("reason"))] += 1
            for x, y_v in o["points"]:
                if not (0.0 <= float(x) < float(w) and 0.0 <= float(y_v) < float(h)):
                    oob_cnt += 1
            if not Polygon(o["points"]).is_valid:
                invalid_shapely += 1

    # Visual Audit Montage A (pad=40 3x3 neighbor context!): 6 bands x 10 tiles = 12 rows x 5 cols
    p2k = [""] * N_te
    p2j = np.zeros(N_te, dtype=np.int32)
    for k in te_keys:
        a, b = te_slices[k]
        for j in range(b - a):
            p2k[a + j] = k
            p2j[a + j] = j

    g_med_full = meta8["te_diag"]["g_med"]
    img_cache: dict[str, np.ndarray] = {}

    def _crop_ctx(p: int, pad: int = 40, sz: int = 128) -> np.ndarray:
        k = p2k[p]
        j = int(p2j[p])
        if k not in img_cache:
            img_cache[k] = gc.read_im(by_key_te[k]["image"])
        im = img_cache[k]
        H, W = im.shape[:2]
        pts = np.round(np.asarray(te_polys[k][j], dtype=np.float32)).astype(np.int32)
        x0, y0 = max(0, int(pts[:, 0].min()) - pad), max(0, int(pts[:, 1].min()) - pad)
        x1, y1 = min(W, int(pts[:, 0].max()) + pad + 1), min(H, int(pts[:, 1].max()) + pad + 1)
        vis = im.copy()
        cv2.polylines(vis, [pts], True, (0, 255, 0), 1)
        return cv2.resize(vis[y0:y1, x0:x1], (sz, sz), interpolation=cv2.INTER_LINEAR)

    rng = np.random.RandomState(42)
    col_pos_idxs = np.flatnonzero(col_te & test_mask)
    col_pos_sorted = col_pos_idxs[np.argsort(cons_te[col_pos_idxs])]
    btm10_cut = max(int(0.10 * len(col_pos_sorted)), 10)
    col_btm10 = col_pos_sorted[:btm10_cut]

    bands = [
        ("V8_DARK", np.flatnonzero(col_te & test_mask & (g_med_full < 145)), (255, 100, 0)),
        ("V8_BRIGHT", np.flatnonzero(col_te & test_mask & (g_med_full >= 145)), (0, 255, 0)),
        ("V8_BTM10", col_btm10, (0, 255, 255)),
        ("V8_NEW", np.flatnonzero(col_te & test_mask & ~m7_te), (0, 0, 255)),
        ("V7_DROPPED", np.flatnonzero(col_te & m7_te & ~test_mask), (255, 0, 255)),
        ("V8_MONO_CM", np.flatnonzero((~col_te) & (n_p_te < 28) & test_mask), (255, 255, 0)),
    ]
    rows_a = []
    for btag, idxs, bcol in bands:
        pick = rng.choice(idxs, size=min(10, len(idxs)), replace=False) if len(idxs) > 0 else np.array([], dtype=np.int64)
        for r in range(2):
            tiles = []
            for c in range(5):
                ii = r * 5 + c
                if ii < len(pick):
                    p = int(pick[ii])
                    t = _crop_ctx(p, pad=40, sz=128)
                    cv2.rectangle(t, (0, 0), (127, 127), bcol, 2)
                    cv2.putText(t, f"{Path(p2k[p]).stem[5:]} sc={cons_te[p]:.2f}", (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 255, 255), 1)
                    cv2.putText(t, f"{btag[:10]} g={g_med_full[p]:.0f}", (3, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 255, 255), 1)
                else:
                    t = np.zeros((128, 128, 3), dtype=np.uint8)
                tiles.append(t)
            rows_a.append(np.hstack(tiles))
    p_ma = SCRATCH_DIR / "v8_final_audit_montage_ctx.jpg"
    cv2.imencode(".jpg", np.vstack(rows_a), [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(str(p_ma))

    # Visual Audit Montage B: 10 full IR frames RAW vs V8 detections (G=kept V7, R=V8 NEW, C=V7 dropped)
    rows_b = []
    for stem in ("test_140", "test_261", "test_083", "test_298", "test_046", "test_054", "test_028", "test_280", "test_469", "test_223"):
        k_ir = f"test/IR/image/{stem}.jpg"
        im_ir = gc.read_im(by_key_te[k_ir]["image"])
        raw_ir = cv2.resize(im_ir, (640, 512))
        vis_ir = raw_ir.copy()
        sx_i, sy_i = 640.0 / im_ir.shape[1], 512.0 / im_ir.shape[0]
        s, e = te_slices[k_ir]
        ng = nr = nc = 0
        for j, pts_l in enumerate(te_polys[k_ir]):
            p = s + j
            pts = (np.asarray(pts_l, dtype=np.float32) * [sx_i, sy_i]).astype(np.int32)
            if test_mask[p]:
                if m7_te[p]:
                    cv2.polylines(vis_ir, [pts], True, (0, 255, 0), 2)
                    ng += 1
                else:
                    cv2.polylines(vis_ir, [pts], True, (0, 0, 255), 2)
                    nr += 1
                cx, cy = int(pts[:, 0].mean()), int(pts[:, 1].mean())
                cv2.putText(vis_ir, f"{cons_te[p]:.2f}", (cx - 12, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 255, 255), 1)
            elif m7_te[p]:
                cv2.polylines(vis_ir, [pts], True, (255, 255, 0), 1)
                nc += 1
        cv2.putText(raw_ir, f"{stem} RAW", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
        cv2.putText(vis_ir, f"{stem} V8={ng+nr} (G_keep={ng} R_new={nr} C_v7drop={nc})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2)
        rows_b.append(np.hstack([raw_ir, vis_ir]))
    p_mb = SCRATCH_DIR / "v8_final_audit_fullframes.jpg"
    cv2.imencode(".jpg", np.vstack(rows_b), [int(cv2.IMWRITE_JPEG_QUALITY), 88])[1].tofile(str(p_mb))

    raw_bytes = out_json.read_bytes()
    has_bom = raw_bytes.startswith(b"\xef\xbb\xbf")
    crlf_cnt = raw_bytes.count(b"\r\n")
    report_path = REPORT_DIR / f"validation_report_v8_{ts}.txt"
    rep = "\n".join([
        "========================================================================================",
        "AI CUP 2026 SOLAR V8 SUBMISSION EXPORT & AUDIT REPORT",
        "========================================================================================",
        f"Submission Path   : {out_json}",
        f"File Size         : {len(raw_bytes):,} bytes ({len(raw_bytes)/(1024*1024):.2f} MiB)",
        f"SHA-256           : {_sha256(out_json)}",
        f"BOM={has_bom} | CRLF={crlf_cnt} | InvalidShapely={invalid_shapely} | OOB={oob_cnt}",
        f"EO Cracks         : {eo_cracks}",
        f"Label Counts      : {dict(lbl_cnt)}",
        f"Root-Cause Counts : {dict(sub_cnt)} ({len(sub_cnt)}/6 covered)",
        f"Thresholds        : t_col={best_t_col:.3f} (SynVal TIoU={best_cf1:.4f}) | tw_mono={tw_mono:.3f} | tc_close={tc_cons:.3f} (alpha={alpha_cons:.2f}, geom_guard={use_geom_guard})",
        f"Full LOGO OOF     : F1_TIoU={mf['F1_TIoU']:.5f} | ProjScore={proj:.5f} | hotspot={mf['hotspot']['F1']:.5f} | Consensus={cf1:.5f} | neg_FP={neg_fp_tot}",
        f"COLOR Ens Metrics : trk_corr={tc_ens:.4f} | Top1200_agree={ag_ens:.4f} | g_bins={gd_ens}",
        f"MONO Components   : {comp_counts}",
        f"Official Checker  : ok={ok_official}",
        official_msg.strip(),
        f"Montage A (3x3)   : {p_ma}",
        f"Montage B (Frames): {p_mb}",
        "========================================================================================",
    ]) + "\n"
    report_path.write_text(rep, encoding="utf-8")
    print(rep)

    fus_out = {
        "best_t_col": best_t_col, "tw_mono": tw_mono, "tc_cons": tc_cons, "alpha_cons": alpha_cons,
        "use_geom_guard": use_geom_guard,
        "cons_te": cons_te, "test_mask": test_mask, "nested_mask": nested_mask,
        "te_cause_final": te_cause_final, "out_json": str(out_json), "report_path": str(report_path),
        "eval_full": eval_full, "comp_counts": comp_counts,
    }
    with (ART8 / "v8_fusion_results.pkl").open("wb") as f:
        pickle.dump(fus_out, f, protocol=pickle.HIGHEST_PROTOCOL)

    if not ok_official or invalid_shapely > 0 or oob_cnt > 0 or len(sub_cnt) < 6 or eo_cracks != 48:
        raise RuntimeError("V8 export failed strict audit checks!")
    gc.log(f"V8 Step 3 completed cleanly in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--t-col", type=float, default=None)
    args = parser.parse_args()
    main(t_col_override=args.t_col)
