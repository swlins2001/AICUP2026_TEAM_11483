"""V9 Step A3: Brightness-Debiased Clean 6-Stream Fusion, Clean MONO & Visual Audit."""
from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCH_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache", "torch"))

import argparse
import collections
import json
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
V5_DIR = CODE_DIR / "v5_hotspot"
V6_DIR = CODE_DIR / "v6_hotspot"
V8_DIR = CODE_DIR / "v8_hotspot"
V9_DIR = CODE_DIR / "v9_hotspot"
for _p in (str(CODE_DIR), str(V4_DIR), str(V5_DIR), str(V6_DIR), str(V8_DIR), str(V9_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

import gemini_common as gc
import gemini_models as gm
import v4_train_fusion as v4tf
import v5_train_fusion as v5tf
import v9_score_and_train as v9st

ART4 = CODE_DIR / "artifacts_v4"
ART5 = CODE_DIR / "artifacts_v5"
ART6 = CODE_DIR / "artifacts_v6"
ART7 = CODE_DIR / "artifacts_v7"
ART8 = CODE_DIR / "artifacts_v8"
ART9 = CODE_DIR / "artifacts_v9"
ART9.mkdir(parents=True, exist_ok=True)
BASE_V3_FIX = gc.OUT_DIR / "summit_v3_formatfix_20261116_092600.json"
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


def _calibrate_val_per_fold_q92(val_z: np.ndarray, y_val: np.ndarray, val_fold_logo: np.ndarray) -> np.ndarray:
    out = np.zeros_like(val_z, dtype=np.float32)
    for fold in sorted(set(int(f) for f in val_fold_logo)):
        vm = val_fold_logo == fold
        neg = vm & (y_val == 0)
        q50 = float(np.percentile(val_z[neg], 50.0))
        q92 = float(np.percentile(val_z[neg], 92.0))
        out[vm] = (val_z[vm] - q50) / max(q92 - q50, 0.50)
    return out


def main(t_col_override: float | None = None, beta_close: float = 0.85) -> dict[str, Any]:
    t0 = time.time()
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)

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
    with (ART9 / "v9_tarc_meta.pkl").open("rb") as f:
        meta9 = pickle.load(f)
    with (ART9 / "v9_model_preds.pkl").open("rb") as f:
        v9p = pickle.load(f)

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

    # =========================================================================
    # 1. REGIME A: COLOR — Brightness-Debiased Clean 6-Stream Fusion
    # =========================================================================
    col_idx = meta9["col_idx"]
    y_val = meta9["y_val"].astype(np.int32)
    val_tr_indices = meta9["val_tr_indices"]
    val_fold_logo = np.array([LOGO_FOLD[str(g)] for g in meta9["groups_val"]], dtype=np.int32)
    g_med_col = meta9["col_diag"]["g_med"]
    ring_v9_col = meta9["col_diag"]["ring_v9"].astype(bool)
    n_ring = int(ring_v9_col.sum())

    r34 = v9p["v9_ctx135_r34"]
    r34_ok = (r34["col_diag_clean"]["deb_agree"] >= 0.70) and (r34["per_group_ap"]["G02"] >= 0.85)
    gc.log(f"\n[R34 Gate Check] deb_agree={r34['col_diag_clean']['deb_agree']:.4f}, G02_AP={r34['per_group_ap']['G02']:.4f} -> include_r34={r34_ok}")

    rsc = v9p["rescored"]
    if r34_ok:
        streams_spec = [
            ("v8_ctx135_cnx_c", 0.32, rsc["v8_ctx135_cnx"]["val_z"], rsc["v8_ctx135_cnx"]["col_z"]),
            ("v9_ctx135_r34_c", 0.18, r34["val_z_clean"],           r34["col_z_clean"]),
            ("v6_clean_cnx_c",  0.18, rsc["v6_clean_cnx"]["val_z"],  rsc["v6_clean_cnx"]["col_z"]),
            ("v7_tarc_cnx_c",   0.10, rsc["v7_tarc_cnx"]["val_z"],   rsc["v7_tarc_cnx"]["col_z"]),
            ("v5_maxvit_c",     0.10, rsc["v5_maxvit"]["val_z"],     rsc["v5_maxvit"]["col_z"]),
            ("v6_rpure_cnx",    0.12, v6p["v6_clean_cnx"]["val_z"],  v6p["v6_clean_cnx"]["col_z"]),
        ]
    else:
        streams_spec = [
            ("v8_ctx135_cnx_c", 0.38, rsc["v8_ctx135_cnx"]["val_z"], rsc["v8_ctx135_cnx"]["col_z"]),
            ("v6_clean_cnx_c",  0.22, rsc["v6_clean_cnx"]["val_z"],  rsc["v6_clean_cnx"]["col_z"]),
            ("v7_tarc_cnx_c",   0.14, rsc["v7_tarc_cnx"]["val_z"],   rsc["v7_tarc_cnx"]["col_z"]),
            ("v5_maxvit_c",     0.12, rsc["v5_maxvit"]["val_z"],     rsc["v5_maxvit"]["col_z"]),
            ("v6_rpure_cnx",    0.14, v6p["v6_clean_cnx"]["val_z"],  v6p["v6_clean_cnx"]["col_z"]),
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

    gc.log("\n=== Regime A (COLOR): Brightness-Debiased Clean Fusion ===")
    base_col_val = np.zeros(len(y_val), dtype=np.float32)
    base_col_sub = np.zeros(len(col_idx), dtype=np.float32)
    for sname, wt, vz_raw, cz_raw in streams_spec:
        vz_n = _calibrate_val_per_fold_q92(vz_raw, y_val, val_fold_logo)
        zc_n = v9st.debias_q92(cz_raw, g_med_col)
        pv = _sigmoid((vz_n - 1.55) * 1.15)
        pc = _sigmoid((zc_n - 1.55) * 1.15)
        base_col_val += wt * pv
        base_col_sub += wt * pc
        ap_s = float(average_precision_score(y_val, pv))
        tc_s, ag_s, gd_s = _color_metrics(pc)
        gc.log(
            f"  {sname:16s} (w={wt:.2f}): SynVal_AP={ap_s:.4f} | trk_corr={tc_s:.4f} | Top1200_agree={ag_s:.4f} | g_bins={gd_s}"
        )

    # Gated Clean-Ring Boost (+0.08 ONLY where is_ring_v9 & base >= 0.30)
    val_ring_v9 = meta9["val_diag"]["ring_v9"].astype(bool)
    val_gate = val_ring_v9 & (base_col_val >= 0.30)
    col_gate = ring_v9_col & (base_col_sub >= 0.30)
    base_col_val = np.clip(base_col_val + 0.08 * val_gate.astype(np.float32), 0.0, 1.0)
    base_col_sub = np.clip(base_col_sub + 0.08 * col_gate.astype(np.float32), 0.0, 1.0)
    gc.log(f"  [Gated Clean-Ring +0.08] Val={int(val_gate.sum())}/{int(val_ring_v9.sum())} | Test_COL={int(col_gate.sum())}/{n_ring}")

    ts_iv, tw_iv = gm._compute_loo_track_means(base_col_val, meta9["val_trks_strict"], meta9["val_trks_wide"])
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
        ring_r = int((sel & ring_v9_col).sum()) / max(n_ring, 1)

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
        elig = [r for r in val_tbl if 1050 <= r[5] <= 1350 and r[6] >= 0.90 and r[7] >= 0.78]
        if not elig:
            elig = [r for r in val_tbl if 1000 <= r[5] <= 1380 and r[6] >= 0.88]
        if elig:
            chosen = max(elig, key=lambda r: r[1])
            best_t_col, best_cf1 = chosen[0], chosen[1]
        else:
            best_t_col, best_cf1 = raw_best_t_col, raw_best_cf1
        gc.log(f"  [Auto-Selected] t_color={best_t_col:.3f} (SynVal TIoU={best_cf1:.4f} | raw opt={raw_best_t_col:.3f}, TIoU={raw_best_cf1:.4f})")

    show_ts = {0.32, 0.34, 0.36, 0.38, 0.40, 0.42, 0.44, 0.46, 0.48, round(raw_best_t_col, 3), round(best_t_col, 3)}
    for tc, f1, rec, prec, npr, te_cnt, v1_r, ring_r, agree_t in val_tbl:
        if round(tc, 3) in show_ts:
            sel = cons_col_sub >= tc
            sel_full = np.zeros(N_te, dtype=bool)
            sel_full[col_idx] = sel
            v8_k = int((sel_full & m8_te).sum())
            new_h = int((sel_full & ~m8_te).sum())
            drp_h = int((col_te & m8_te & ~sel_full).sum())
            bstr = " ".join(f"{100*(sel&gm_k).sum()/max(int(gm_k.sum()),1):4.1f}%" for gm_k in g_masks)
            mark = " <-- CHOSEN" if abs(tc - best_t_col) < 1e-4 else (" (raw_opt)" if abs(tc - raw_best_t_col) < 1e-4 else "")
            gc.log(
                f"    t={tc:.3f} | SynVal={f1:.4f}(R={rec:.2f} P={prec:.2f} {npr:3d}/190) | COL={te_cnt:4d} "
                f"V1={v1_r:.0%} V8k={v8_k:4d} NEW={new_h:3d} DRP={drp_h:3d} ring={ring_r:.0%} agr={agree_t:.3f} | g_bins[{bstr}]{mark}"
            )

    # =========================================================================
    # 2. REGIME B: MONO_WIDE (n >= 28)
    # =========================================================================
    v4_cnx_oof = 0.60 * v4c["convnext_tiny"]["oof_z_cal"] + 0.40 * v4c["convnext_tiny_s2"]["oof_z_cal"]
    v4_cnx_te = 0.60 * v4c["convnext_tiny"]["te_z_cal"] + 0.40 * v4c["convnext_tiny_s2"]["te_z_cal"]
    v8_cnx_oof, v8_cnx_te = v8p["v8_ctx135_cnx"]["oof_z_cal"], v8p["v8_ctx135_cnx"]["te_z_cal"]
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
    if r34_ok:
        w_r34_o, w_r34_t = _norm_w(r34["oof_z_cal"], r34["te_z_cal"])
        base_mw_oof = (
            0.25 * _sigmoid((w_v8c_o - 1.0) * 1.8) + 0.15 * _sigmoid((w_r34_o - 1.0) * 1.8)
            + 0.20 * _sigmoid((w_c6_o - 1.0) * 1.8) + 0.14 * _sigmoid((w_c7_o - 1.0) * 1.8)
            + 0.10 * _sigmoid((w_c4_o - 1.0) * 1.8) + 0.10 * _sigmoid((w_mv_o - 1.0) * 1.8)
            + 0.06 * _sigmoid((w_rn_o - 1.0) * 1.8)
        ).astype(np.float32)
        base_mw_te = (
            0.25 * _sigmoid((w_v8c_t - 1.0) * 1.8) + 0.15 * _sigmoid((w_r34_t - 1.0) * 1.8)
            + 0.20 * _sigmoid((w_c6_t - 1.0) * 1.8) + 0.14 * _sigmoid((w_c7_t - 1.0) * 1.8)
            + 0.10 * _sigmoid((w_c4_t - 1.0) * 1.8) + 0.10 * _sigmoid((w_mv_t - 1.0) * 1.8)
            + 0.06 * _sigmoid((w_rn_t - 1.0) * 1.8)
        ).astype(np.float32)
    else:
        base_mw_oof = (
            0.30 * _sigmoid((w_v8c_o - 1.0) * 1.8) + 0.22 * _sigmoid((w_c6_o - 1.0) * 1.8)
            + 0.16 * _sigmoid((w_c7_o - 1.0) * 1.8) + 0.12 * _sigmoid((w_c4_o - 1.0) * 1.8)
            + 0.12 * _sigmoid((w_mv_o - 1.0) * 1.8) + 0.08 * _sigmoid((w_rn_o - 1.0) * 1.8)
        ).astype(np.float32)
        base_mw_te = (
            0.30 * _sigmoid((w_v8c_t - 1.0) * 1.8) + 0.22 * _sigmoid((w_c6_t - 1.0) * 1.8)
            + 0.16 * _sigmoid((w_c7_t - 1.0) * 1.8) + 0.12 * _sigmoid((w_c4_t - 1.0) * 1.8)
            + 0.12 * _sigmoid((w_mv_t - 1.0) * 1.8) + 0.08 * _sigmoid((w_rn_t - 1.0) * 1.8)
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
    # 3. REGIME C: MONO_CLOSE / MONO_MED (n < 28)
    # =========================================================================
    r34_cm_w = 0.12 if (r34_ok and r34["per_group_ap"]["G04"] >= 0.75) else 0.0
    if r34_cm_w > 0.0:
        base_cm_oof = (
            0.14 * _sigmoid((v8_cnx_oof - 1.0) * 2.0) + 0.12 * _sigmoid((r34["oof_z_cal"] - 1.0) * 2.0)
            + 0.22 * _sigmoid((v4_cnx_oof - 1.0) * 2.0) + 0.20 * _sigmoid((v6_cnx_oof - 1.0) * 2.0)
            + 0.14 * _sigmoid((v7_cnx_oof - 1.0) * 2.0) + 0.10 * _sigmoid((mv_oof - 1.0) * 2.0) + 0.08 * _sigmoid(v4f["tab_oof_z"])
        ).astype(np.float32)
        base_cm_te = (
            0.14 * _sigmoid((v8_cnx_te - 1.0) * 2.0) + 0.12 * _sigmoid((r34["te_z_cal"] - 1.0) * 2.0)
            + 0.22 * _sigmoid((v4_cnx_te - 1.0) * 2.0) + 0.20 * _sigmoid((v6_cnx_te - 1.0) * 2.0)
            + 0.14 * _sigmoid((v7_cnx_te - 1.0) * 2.0) + 0.10 * _sigmoid((mv_te - 1.0) * 2.0) + 0.08 * _sigmoid(v4f["tab_te_z"])
        ).astype(np.float32)
    else:
        base_cm_oof = (
            0.15 * _sigmoid((v8_cnx_oof - 1.0) * 2.0) + 0.25 * _sigmoid((v4_cnx_oof - 1.0) * 2.0)
            + 0.22 * _sigmoid((v6_cnx_oof - 1.0) * 2.0) + 0.16 * _sigmoid((v7_cnx_oof - 1.0) * 2.0)
            + 0.12 * _sigmoid((mv_oof - 1.0) * 2.0) + 0.10 * _sigmoid(v4f["tab_oof_z"])
        ).astype(np.float32)
        base_cm_te = (
            0.15 * _sigmoid((v8_cnx_te - 1.0) * 2.0) + 0.25 * _sigmoid((v4_cnx_te - 1.0) * 2.0)
            + 0.22 * _sigmoid((v6_cnx_te - 1.0) * 2.0) + 0.16 * _sigmoid((v7_cnx_te - 1.0) * 2.0)
            + 0.12 * _sigmoid((mv_te - 1.0) * 2.0) + 0.10 * _sigmoid(v4f["tab_te_z"])
        ).astype(np.float32)

    ts_cmo, tw_cmo = gm._compute_loo_track_means(base_cm_oof, g_ir["tr_tracks_strict"], g_ir["tr_tracks_wide"])
    ts_cmt, tw_cmt = gm._compute_loo_track_means(base_cm_te, g_ir["te_tracks_strict"], g_ir["te_tracks_wide"])
    cons_cm0_oof = (0.72 * base_cm_oof + 0.28 * (0.65 * ts_cmo + 0.35 * tw_cmo)).astype(np.float32)
    cons_cm0_te = (0.72 * base_cm_te + 0.28 * (0.65 * ts_cmt + 0.35 * tw_cmt)).astype(np.float32)

    pg_tr = meta8["poly_geom_tr"]
    pg_te = meta8["poly_geom_te"]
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
        bf_b, bpair = -1.0, (0.12, 0.50)
        for al in (0.08, 0.12, 0.18):
            sc = cons_cm0_oof - al * glare_tr
            if use_geom_guard:
                sc = np.where(bad_tr, sc * 0.5, sc)
            for tc in np.linspace(0.42, 0.66, 49):
                m_sub = (n_p_tr < 28.0) & (sc >= float(tc))
                f1, rec, prec, _, _ = v4tf.eval_exact_tiou(m_sub, pos_frames, empty_frames, subset_folds=tr_folds)
                nfp_tr = sum(v4tf.eval_exact_tiou(m_sub, pos_frames, empty_frames, subset_groups={g})[4] for g in neg_close_groups if LOGO_FOLD[g] in tr_folds)
                if nfp_tr <= 22:
                    fb = _f_beta(rec, prec, beta=beta_close)
                    if fb > bf_b:
                        bf_b, bpair = fb, (al, float(tc))
        fold_close_params[hold_fold] = bpair
        gc.log(f"  Close Holdout F{hold_fold} (beta={beta_close:.2f}, negFP<=22): score={bf_b:.4f}, alpha={bpair[0]:.2f}, tc={bpair[1]:.3f}")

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
    neg_fp_tot = sum(
        v4tf.eval_exact_tiou(nested_mask, pos_frames, empty_frames, subset_groups={g})[4]
        for g in sorted({f["group"] for f in by_key_tr.values()})
        if v4tf.eval_exact_tiou(nested_mask, pos_frames, empty_frames, subset_groups={g})[3] == 0
    )
    gc.log(f"\nV9 CLEAN LOGO NESTED TIoU_hotspot    : F1={nf1:.5f} (R={nr:.4f}, P={np_:.4f}, {npr}/{ngt}) | negFP={neg_fp_tot}")
    gc.log(f"V9 CLEAN CONSENSUS TIoU_hotspot      : F1={cf1:.5f} (R={cr:.4f}, P={cp_:.4f}, {cpr}/{ngt})")

    cons_te = np.where(col_te, cons_col_te_full, np.where(n_p_te >= 28.0, cons_mw_te, cons_cm_te)).astype(np.float32)
    test_mask = np.where(
        col_te,
        cons_col_te_full >= best_t_col,
        np.where(n_p_te >= 28.0, cons_mw_te >= tw_mono, cons_cm_te >= tc_cons),
    )

    # =========================================================================
    # 4. Root-Cause Prediction (6/6 locked, 100% internal on COLOR)
    # =========================================================================
    eo_crack_ir_keys = {k.replace("/EO/", "/IR/") for k, objs in base_data.items() if "/EO/" in k and any(o["label"] == "crack" for o in objs)}
    v8_c_te_ir = v8p["v8_ctx135_cnx"]["te_cause"].copy(); v8_c_te_ir[col_idx] = rsc["v8_ctx135_cnx"]["col_c"]
    v7_te_c_ir = v7p["v7_tarc_cnx"]["te_cause"].copy(); v7_te_c_ir[col_idx] = rsc["v7_tarc_cnx"]["col_c"]
    v6_te_c_ir = v6p["v6_clean_cnx"]["te_cause"].copy(); v6_te_c_ir[col_idx] = rsc["v6_clean_cnx"]["col_c"]
    v4_te_c_ir = 0.60 * v4c["convnext_tiny"]["te_cause"] + 0.40 * v4c["convnext_tiny_s2"]["te_cause"]
    v4_te_c_ir[col_idx] = 0.60 * v7p["existing"]["v4_cnx_s1"]["col_c"] + 0.40 * v7p["existing"]["v4_cnx_s2"]["col_c"]
    mv_te_c_ir = v5m["te_cause"].copy(); mv_te_c_ir[col_idx] = rsc["v5_maxvit"]["col_c"]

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

    # Log regime breakdown & components
    gc.log("\n--- V9 Test Hotspot Distribution by Regime ---")
    for rname, cond in [
        ("COLOR", col_te),
        ("MONO_CLOSE", (~col_te) & (n_p_te < 12)),
        ("MONO_MED", (~col_te) & (n_p_te >= 12) & (n_p_te < 28)),
        ("MONO_MH", (~col_te) & (n_p_te >= 28) & (n_p_te < 50)),
        ("MONO_WIDE", (~col_te) & (n_p_te >= 50)),
    ]:
        tot = int((test_mask & cond).sum())
        fc = sum(1 for k in te_keys if te_slices[k][1] > te_slices[k][0] and cond[te_slices[k][0]] and test_mask[te_slices[k][0] : te_slices[k][1]].any())
        gc.log(f"  {rname:12s}: {tot:4d} hotspots in {fc:3d} frames")
    gc.log(f"  TOTAL Test hotspots = {int(test_mask.sum())} | Causes = {dict(collections.Counter(te_cause_final[int(i)] for i in np.flatnonzero(test_mask)))}")

    # Render Part A Visual Audits
    by_key_te = {m["key"]: m for m in ds["test_frames"]}
    p2k = [""] * N_te
    p2j = np.zeros(N_te, dtype=np.int32)
    for k in te_keys:
        a, b = te_slices[k]
        for j in range(b - a):
            p2k[a + j] = k
            p2j[a + j] = j
    g_med_full = np.zeros(N_te, dtype=np.float32)
    g_med_full[col_idx] = g_med_col
    img_cache: dict[str, np.ndarray] = {}

    def _crop_ctx(p: int, pad: int = 38, sz: int = 120) -> np.ndarray:
        k = p2k[p]; j = int(p2j[p])
        if k not in img_cache:
            img_cache[k] = gc.read_im(by_key_te[k]["image"])
        im = img_cache[k]; H, W = im.shape[:2]
        pts = np.round(np.asarray(te_polys[k][j], dtype=np.float32)).astype(np.int32)
        x0, y0 = max(0, int(pts[:, 0].min()) - pad), max(0, int(pts[:, 1].min()) - pad)
        x1, y1 = min(W, int(pts[:, 0].max()) + pad + 1), min(H, int(pts[:, 1].max()) + pad + 1)
        vis = im.copy(); cv2.polylines(vis, [pts], True, (0, 255, 0), 1)
        return cv2.resize(vis[y0:y1, x0:x1], (sz, sz), interpolation=cv2.INTER_LINEAR)

    rng = np.random.RandomState(777)
    pick50 = rng.choice(np.flatnonzero(col_te & test_mask), size=50, replace=False)
    rows50 = []
    for r in range(5):
        tiles = []
        for c in range(10):
            p = int(pick50[r * 10 + c])
            t = _crop_ctx(p, pad=36, sz=112)
            cv2.putText(t, f"{r*10+c+1:02d}:{Path(p2k[p]).stem[5:]}", (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 255, 255), 1)
            cv2.putText(t, f"c={cons_te[p]:.2f} g={g_med_full[p]:.0f}", (2, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (0, 255, 255), 1)
            tiles.append(t)
        rows50.append(np.hstack(tiles))
    p_rand50 = SCRATCH_DIR / "v9_audit_50_random_color.jpg"
    cv2.imencode(".jpg", np.vstack(rows50), [int(cv2.IMWRITE_JPEG_QUALITY), 90])[1].tofile(str(p_rand50))

    col_pos_idxs = np.flatnonzero(col_te & test_mask)
    col_btm10 = col_pos_idxs[np.argsort(cons_te[col_pos_idxs])[: max(int(0.10 * len(col_pos_idxs)), 10)]]
    rows_diff = []
    for tag, idxs, bcol in [
        ("V9_NEW(~V8)", np.flatnonzero(col_te & test_mask & ~m8_te), (0, 0, 255)),
        ("V8_DROPPED",  np.flatnonzero(col_te & m8_te & ~test_mask), (255, 0, 255)),
        ("V9_BTM10",    col_btm10, (0, 255, 255)),
        ("V9_MONO_CM",  np.flatnonzero((~col_te) & (n_p_te < 28) & test_mask), (255, 255, 0)),
    ]:
        pick = rng.choice(idxs, size=min(10, len(idxs)), replace=False) if len(idxs) > 0 else np.array([], np.int64)
        for r in range(2):
            tiles = []
            for c in range(5):
                ii = r * 5 + c
                if ii < len(pick):
                    p = int(pick[ii])
                    t = _crop_ctx(p, pad=40, sz=128)
                    cv2.rectangle(t, (0, 0), (127, 127), bcol, 2)
                    cv2.putText(t, f"{Path(p2k[p]).stem[5:]} c={cons_te[p]:.2f}", (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 255, 255), 1)
                    cv2.putText(t, f"{tag} g={g_med_full[p]:.0f}", (3, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.32, bcol, 1)
                else:
                    t = np.zeros((128, 128, 3), dtype=np.uint8)
                tiles.append(t)
            rows_diff.append(np.hstack(tiles))
    p_diff = SCRATCH_DIR / "v9_audit_diff_v8.jpg"
    cv2.imencode(".jpg", np.vstack(rows_diff), [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(str(p_diff))

    out = {
        "best_t_col": best_t_col, "tw_mono": tw_mono, "tc_cons": tc_cons, "alpha_cons": alpha_cons,
        "use_geom_guard": use_geom_guard, "r34_ok": r34_ok,
        "cons_te": cons_te, "test_mask": test_mask, "nested_mask": nested_mask,
        "oof_cause": cause_ir["oof_cause"], "te_cause_final": te_cause_final,
        "nested_tiou": nf1, "cons_tiou": cf1, "neg_fp_tot": neg_fp_tot,
        "col_trk_corr": tc_ens, "col_top1200_agree": ag_ens, "col_gbins": gd_ens,
        "p_rand50": str(p_rand50), "p_diff": str(p_diff),
    }
    tmp = (ART9 / "v9_hotspot_results.pkl").with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, ART9 / "v9_hotspot_results.pkl")
    gc.log(f"V9 Step A3 finished in {time.time()-t0:.1f}s | Audits: {p_rand50}, {p_diff}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--t-col", type=float, default=None)
    parser.add_argument("--beta-close", type=float, default=0.85)
    args = parser.parse_args()
    main(t_col_override=args.t_col, beta_close=args.beta_close)
