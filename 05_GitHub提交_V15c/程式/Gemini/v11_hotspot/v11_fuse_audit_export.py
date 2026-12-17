"""V11 Step D: Multi-Paradigm Fusion (WideCtx + Zoom150 + FF2D + V8/V7/V6/V5), Multi-View Track Stitching, Core-Ownership Bleed & Shadow Pruning, Audits & Official Export."""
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
import zipfile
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
V10_DIR = CODE_DIR / "v10_hotspot"
for _p in (str(CODE_DIR), str(V4_DIR), str(V5_DIR), str(V6_DIR), str(V7_DIR), str(V8_DIR), str(V10_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

import gemini_common as gc
import gemini_models as gm
import gemini_run as gr
import v4_train_fusion as v4tf
import v5_train_fusion as v5tf
import v8_build_ctx135 as v8b
import v10_fuse_audit_export as v10f

ART4 = CODE_DIR / "artifacts_v4"
ART5 = CODE_DIR / "artifacts_v5"
ART6 = CODE_DIR / "artifacts_v6"
ART7 = CODE_DIR / "artifacts_v7"
ART8 = CODE_DIR / "artifacts_v8"
ART11 = CODE_DIR / "artifacts_v11"
ART11.mkdir(parents=True, exist_ok=True)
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


def _calibrate_per_fold_q92(raw_z: np.ndarray, y: np.ndarray, fold_arr: np.ndarray) -> np.ndarray:
    out = np.zeros_like(raw_z, dtype=np.float32)
    for fold in sorted(set(int(f) for f in fold_arr)):
        fm = fold_arr == fold
        neg = fm & (y == 0)
        q50 = float(np.percentile(raw_z[neg], 50.0))
        q92 = float(np.percentile(raw_z[neg], 92.0))
        out[fm] = (raw_z[fm] - q50) / max(q92 - q50, 0.50)
    return out


def _calibrate_per_fold_q99(raw_z: np.ndarray, y: np.ndarray, fold_arr: np.ndarray) -> np.ndarray:
    out = np.zeros_like(raw_z, dtype=np.float32)
    for fold in sorted(set(int(f) for f in fold_arr)):
        fm = fold_arr == fold
        neg = fm & (y == 0)
        q50 = float(np.percentile(raw_z[neg], 50.0))
        q99 = float(np.percentile(raw_z[neg], 99.0))
        out[fm] = (raw_z[fm] - q50) / max(q99 - q50, 0.50)
    return out


def _norm_col_q92(cz_raw: np.ndarray) -> np.ndarray:
    q50 = float(np.percentile(cz_raw, 50.0))
    q92 = float(np.percentile(cz_raw, 92.0))
    sc = max(q92 - q50, 0.50)
    return _sigmoid(((cz_raw - q50) / sc - 1.55) * 1.15)


def _norm_val_q92(vz_raw: np.ndarray, y_val: np.ndarray, val_fold_logo: np.ndarray) -> np.ndarray:
    zn = _calibrate_per_fold_q92(vz_raw, y_val, val_fold_logo)
    return _sigmoid((zn - 1.55) * 1.15)


def _verify_bleed_safety_on_train(
    tr_keys: list[str],
    tr_slices: dict[str, tuple[int, int]],
    oof_polys: dict[str, Any],
    y: np.ndarray,
) -> int:
    """Count touching GT positive pairs on Train to confirm Core-Ownership Arbiter respects adjacent double hotspots."""
    n_pairs = 0
    for k in tr_keys:
        s, e = tr_slices[k]
        if int(y[s:e].sum()) < 2:
            continue
        pos_j = [j for j in range(e - s) if y[s + j] == 1]
        for ia in range(len(pos_j)):
            pa = gc.as_polygon(oof_polys[k][pos_j[ia]])
            for ib in range(ia + 1, len(pos_j)):
                pb = gc.as_polygon(oof_polys[k][pos_j[ib]])
                if pa.distance(pb) <= 8.0:
                    n_pairs += 1
    return n_pairs


def main(t_col_override: float | None = None) -> dict[str, Any]:
    t0 = time.time()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)

    ds = gc.load_dataset_index()
    with (gc.ART_DIR / "oof_polygons_v1.pkl").open("rb") as f: oof_polys = pickle.load(f)
    with (gc.ART_DIR / "test_polygons_v1.pkl").open("rb") as f: te_polys = pickle.load(f)
    with (gc.ART_DIR / "features_EO_v1.pkl").open("rb") as f: pack_eo = pickle.load(f)
    with (gc.ART_DIR / "features_IR_v1.pkl").open("rb") as f: pack_ir = pickle.load(f)
    with (gc.ART_DIR / "models_results_v1.pkl").open("rb") as f: mres_v1 = pickle.load(f)
    with (gc.ART_DIR / "flight_graphs_v1.pkl").open("rb") as f: graphs = pickle.load(f)
    with (ART4 / "v4_ir_data.pkl").open("rb") as f: v4d = pickle.load(f)
    with (ART4 / "v4_cnn_preds.pkl").open("rb") as f: v4c = pickle.load(f)
    with (ART4 / "v4_fusion_results.pkl").open("rb") as f: v4f = pickle.load(f)
    with (ART5 / "v5_maxvit_preds.pkl").open("rb") as f: v5m = pickle.load(f)
    with (ART5 / "v5_swin_preds.pkl").open("rb") as f: v5s = pickle.load(f)
    with (ART6 / "v6_model_preds.pkl").open("rb") as f: v6p = pickle.load(f)
    with (ART7 / "v7_model_preds.pkl").open("rb") as f: v7p = pickle.load(f)
    with (ART8 / "v8_ctx135_meta.pkl").open("rb") as f: meta8 = pickle.load(f)
    with (ART8 / "v8_model_preds.pkl").open("rb") as f: v8p = pickle.load(f)
    te_tens = np.load(ART8 / "v8_ctx135_te.npy", mmap_mode="r")

    # Load all V11 artifacts
    with (ART11 / "v11_wctx_preds.pkl").open("rb") as f: v11w = pickle.load(f)
    with (ART11 / "v11_ff2d_preds.pkl").open("rb") as f: ff2dp = pickle.load(f)
    with (ART11 / "v11_phys_diag.pkl").open("rb") as f: pdiag = pickle.load(f)
    with (ART11 / "v11_color_tracks.pkl").open("rb") as f: ctrk = pickle.load(f)

    v1_files = sorted(gc.OUT_DIR.glob("summit_v1_*_v1.json"))
    v8_files = sorted(gc.OUT_DIR.glob("summit_v8_*_v8.json"))
    v10_files = sorted(gc.OUT_DIR.glob("summit_v10_*_v10.json"))
    assert v1_files and v8_files and v10_files and BASE_V3_FIX.exists()
    s1_sub = json.loads(v1_files[-1].read_text(encoding="utf-8"))
    s8_sub = json.loads(v8_files[-1].read_text(encoding="utf-8"))
    s10_sub = json.loads(v10_files[-1].read_text(encoding="utf-8"))
    base_data = json.loads(BASE_V3_FIX.read_text(encoding="utf-8"))

    te_keys, te_slices = pack_ir["te_keys"], pack_ir["te_slices"]
    tr_keys, tr_slices = pack_ir["tr_keys"], pack_ir["tr_slices"]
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

    m1_te, m8_te, m10_te = _sub_mask(s1_sub), _sub_mask(s8_sub), _sub_mask(s10_sub)
    by_key_tr = {m["key"]: m for m in ds["train_frames"] if m["mod"] == "IR"}
    pos_frames, empty_frames = v4tf.precompute_exact_ir_tiou(tr_keys, tr_slices, by_key_tr, oof_polys)
    g_ir = graphs["IR"]

    col_idx = meta8["col_idx"]
    col_pos = {int(gi): p for p, gi in enumerate(col_idx)}
    y_val = meta8["y_val"].astype(np.int32)
    val_tr_indices = meta8["val_tr_indices"]
    val_fold_logo = np.array([LOGO_FOLD[str(g)] for g in meta8["groups_val"]], dtype=np.int32)
    pg_tr, pg_te = meta8["poly_geom_tr"], meta8["poly_geom_te"]
    te_pd, tr_pd = pdiag["te_diag"], pdiag["tr_diag"]

    g_med_col = meta8["te_diag"]["g_med"][col_idx]
    ring_any_col = meta8["te_diag"]["ring_any"][col_idx].astype(bool)
    col_ring_strong = (
        (meta8["te_diag"]["dip_max"][col_idx] >= 32.0)
        & (meta8["te_diag"]["dip_cnt"][col_idx] >= 28)
        & ring_any_col
        & (pg_te[col_idx, 1] >= 0.35)
    )
    val_ring_strong = (meta8["val_diag"]["dip_max"] >= 32.0) & (meta8["val_diag"]["dip_cnt"] >= 28) & meta8["val_diag"]["ring_any"]
    n_ring = int(ring_any_col.sum())

    # Precompute duplicate & touching COLOR pairs
    dup_pairs_all, touch_pairs_col, in_core_max, out_max = v10f._precompute_col_geometry_and_bleed(
        te_keys, te_slices, te_polys, col_te, col_idx, te_tens,
    )
    dup_pairs_col_local = [(col_pos[a], col_pos[b]) for a, b in dup_pairs_all if col_te[a] and col_te[b]]
    n_tr_adj_pos_pairs = _verify_bleed_safety_on_train(tr_keys, tr_slices, oof_polys, y)
    gc.log(f"[Precompute] dup_pairs={len(dup_pairs_all)} (COLOR={len(dup_pairs_col_local)}), touch_COLOR={len(touch_pairs_col)}, Train adjacent GT pairs={n_tr_adj_pos_pairs}")

    # Combine V11 COLOR tracks (10,269 polys) + legacy MONO/COLOR strict tracks cleanly
    tracks_strict_v11 = ctrk["tracks_color_v11"] + [t for t in g_ir["te_tracks_strict"] if len(t) > 1 and not col_te[t[0]]]
    has_t_v11 = np.zeros(N_te, dtype=bool)
    for gl in tracks_strict_v11:
        if len(gl) > 1:
            has_t_v11[gl] = True
    hc_col = has_t_v11[col_idx]

    def _col_metrics(sc_sub: np.ndarray) -> tuple[float, float]:
        full = np.zeros(N_te, dtype=np.float32)
        full[col_idx] = sc_sub
        ts_tmp, _ = gm._compute_loo_track_means(full, tracks_strict_v11, g_ir["te_tracks_wide"])
        tcorr = float(np.corrcoef(sc_sub[hc_col], ts_tmp[col_idx][hc_col])[0, 1]) if int(hc_col.sum()) > 20 else 0.0
        top1200 = np.argsort(sc_sub)[-1200:]
        in_top = np.zeros(N_te, dtype=bool)
        in_top[col_idx[top1200]] = True
        ts_t, _ = gm._compute_loo_track_means(in_top.astype(np.float32), tracks_strict_v11, g_ir["te_tracks_wide"])
        top_hc = in_top[col_idx] & hc_col
        agree = float(ts_t[col_idx][top_hc].mean()) if int(top_hc.sum()) > 0 else 0.0
        return tcorr, agree

    # =========================================================================
    # 1. REGIME A (COLOR, 200 frames, 16,390 panels)
    # =========================================================================
    ff_r34 = ff2dp["resnet34"]
    ff_oof_z = (0.45 * ff_r34["oof"]["p_logit_mean"] + 0.55 * ff_r34["oof"]["c_logit_p95"]).astype(np.float32)
    ff_sv_z = (0.45 * ff_r34["synval"]["p_logit_mean"] + 0.55 * ff_r34["synval"]["c_logit_p95"]).astype(np.float32)
    ff_te_z = (0.45 * ff_r34["test"]["p_logit_mean"] + 0.55 * ff_r34["test"]["c_logit_p95"]).astype(np.float32)

    # Calibrate candidate streams
    s_defs = {
        "v8_ctx135": (_norm_val_q92(v8p["v8_ctx135_cnx"]["val_z"], y_val, val_fold_logo), _norm_col_q92(v8p["v8_ctx135_cnx"]["col_z"])),
        "v6_clean":  (_norm_val_q92(v7p["existing"]["v6_clean_cnx"]["val_z"], y_val, val_fold_logo), _norm_col_q92(v7p["existing"]["v6_clean_cnx"]["col_z"])),
        "v7_tarc":   (_norm_val_q92(v7p["v7_tarc_cnx"]["val_z"], y_val, val_fold_logo), _norm_col_q92(v7p["v7_tarc_cnx"]["col_z"])),
        "v5_maxvit": (_norm_val_q92(v7p["existing"]["v5_maxvit"]["val_z"], y_val, val_fold_logo), _norm_col_q92(v7p["existing"]["v5_maxvit"]["col_z"])),
        "v11_zoom":  (_norm_val_q92(v11w["v11_zoom150_cnx"]["val_z"], y_val, val_fold_logo), _norm_col_q92(v11w["v11_zoom150_cnx"]["col_z"])),
        "v11_macnx": (_norm_val_q92(v11w["v11_ma240_cnx"]["val_z"], y_val, val_fold_logo), _norm_col_q92(v11w["v11_ma240_cnx"]["col_z"])),
        "v11_mar34": (_norm_val_q92(v11w["v11_ma240_r34"]["val_z"], y_val, val_fold_logo), _norm_col_q92(v11w["v11_ma240_r34"]["col_z"])),
        "v11_ff2d":  (_norm_val_q92(ff_sv_z, y_val, val_fold_logo), _norm_col_q92(ff_te_z[col_idx])),
    }

    gc.log("\n=== Regime A (COLOR): Stream Diagnostics (SynVal AP + V11 10,269-poly Track + Rosetta Stone) ===")
    for sname, (pv, pc) in s_defs.items():
        ap_sv = float(average_precision_score(y_val, pv))
        tc_s, ag_s = _col_metrics(pc)
        r_ha4 = float(np.corrcoef(pc, te_pd["hot_a4"][col_idx])[0, 1])
        r_cp95 = float(np.corrcoef(pc, te_pd["ch0_p95"][col_idx])[0, 1])
        gc.log(f"  {sname:10s}: SynVal_AP={ap_sv:.4f} | V11_trk={tc_s:.4f} agr={ag_s:.4f} | hot_a4={r_ha4:+.3f} ch0_p95={r_cp95:+.3f}")

    # Legacy anchor V8 base on SynVal & COLOR
    anch_sv = 0.45 * s_defs["v8_ctx135"][0] + 0.25 * s_defs["v6_clean"][0] + 0.16 * s_defs["v7_tarc"][0] + 0.14 * s_defs["v5_maxvit"][0]
    anch_col = 0.45 * s_defs["v8_ctx135"][1] + 0.25 * s_defs["v6_clean"][1] + 0.16 * s_defs["v7_tarc"][1] + 0.14 * s_defs["v5_maxvit"][1]
    anch_sv_ap = float(average_precision_score(y_val, anch_sv))
    anch_tc, anch_ag = _col_metrics(anch_col)
    gc.log(f"  [Legacy V8 Anchor]: SynVal_AP={anch_sv_ap:.4f} | V11_trk={anch_tc:.4f} agr={anch_ag:.4f}")

    # Structured weight optimization on SynVal AP & V11 Track Agreement
    # Test adding V11 signals (zoom150, ma_r34, ma_cnx, ff2d) over anchor!
    cand_weights = []
    for w_leg in (0.45, 0.55, 0.65, 0.75):
        rem = 1.0 - w_leg
        for f_z in (0.25, 0.40, 0.55):
            for f_mr in (0.15, 0.30, 0.45):
                for f_mc in (0.0, 0.15, 0.25):
                    f_ff = 1.0 - f_z - f_mr - f_mc
                    if f_ff < -1e-6 or f_ff > 0.35:
                        continue
                    f_ff = max(0.0, f_ff)
                    wz = rem * f_z
                    wmr = rem * f_mr
                    wmc = rem * f_mc
                    wff = rem * f_ff
                    bv = w_leg * anch_sv + wz * s_defs["v11_zoom"][0] + wmr * s_defs["v11_mar34"][0] + wmc * s_defs["v11_macnx"][0] + wff * s_defs["v11_ff2d"][0]
                    bc = w_leg * anch_col + wz * s_defs["v11_zoom"][1] + wmr * s_defs["v11_mar34"][1] + wmc * s_defs["v11_macnx"][1] + wff * s_defs["v11_ff2d"][1]
                    ap_b = float(average_precision_score(y_val, bv))
                    tc_b, ag_b = _col_metrics(bc)
                    r_ha4 = float(np.corrcoef(bc, te_pd["hot_a4"][col_idx])[0, 1])
                    # Require non-regression on SynVal AP or clear track gain while maintaining strong Rosetta correlation
                    score_obj = 0.55 * ap_b + 0.30 * tc_b + 0.15 * ag_b
                    cand_weights.append((score_obj, ap_b, tc_b, ag_b, r_ha4, (w_leg, wz, wmr, wmc, wff), bv, bc))

    cand_weights.sort(reverse=True, key=lambda x: x[0])
    # Select best candidate that beats legacy anchor on BOTH SynVal_AP and V11_trk (or highest obj with ap_b >= anch_sv_ap)
    elig_w = [c for c in cand_weights if c[1] >= anch_sv_ap - 0.005 and c[2] >= anch_tc and (c[5][1] + c[5][2] + c[5][3] + c[5][4]) >= 0.25]
    best_w = elig_w[0] if elig_w else cand_weights[0]
    _, best_sv_ap, best_tc_raw, best_ag_raw, best_rha4, w_tuple, base_col_val, base_col_sub = best_w
    gc.log(
        f"  [Selected V11 COLOR Blend] w(leg={w_tuple[0]:.2f}, zoom={w_tuple[1]:.2f}, ma_r34={w_tuple[2]:.2f}, ma_cnx={w_tuple[3]:.2f}, ff2d={w_tuple[4]:.2f}): "
        f"SynVal_AP={best_sv_ap:.4f} (anch={anch_sv_ap:.4f}) | V11_trk={best_tc_raw:.4f} agr={best_ag_raw:.4f} | hot_a4={best_rha4:+.3f}"
    )

    # Gated R8 Ring Rescue (+0.10 for genuine strong rings with base >= 0.22)
    val_gate = val_ring_strong & (base_col_val >= 0.22)
    col_gate = col_ring_strong & (base_col_sub >= 0.22)
    base_col_val = np.clip(base_col_val + 0.10 * val_gate.astype(np.float32), 0.0, 1.0)
    base_col_sub = np.clip(base_col_sub + 0.10 * col_gate.astype(np.float32), 0.0, 1.0)
    gc.log(f"  [Gated R8 Ring Rescue +0.10] SynVal={int(val_gate.sum())}/{int(val_ring_strong.sum())} | Test_COL={int(col_gate.sum())}/{int(col_ring_strong.sum())}")

    # Shadow Hard-Guard: suppress cold shadow artifacts cleanly without touching corner R8 rings!
    sh_val = (
        (tr_pd["rp10"][val_tr_indices] < -35.0)
        & (tr_pd["rmax"][val_tr_indices] < 35.0)
        & (~meta8["val_diag"]["ring_any"])
        & (s_defs["v11_macnx"][0] < 0.60)
        & (s_defs["v11_mar34"][0] < 0.60)
        & (ff_r34["synval"]["c_max"] < 0.40)
    )
    sh_val_gt_hit = int((sh_val & (y_val == 1)).sum())
    sh_col = (
        (te_pd["rp10"][col_idx] < -35.0)
        & (te_pd["rmax"][col_idx] < 35.0)
        & (~ring_any_col)
        & (s_defs["v11_macnx"][1] < 0.60)
        & (s_defs["v11_mar34"][1] < 0.60)
        & (ff_r34["test"]["c_max"][col_idx] < 0.40)
    )
    if sh_val_gt_hit == 0:
        base_col_val = np.where(sh_val, base_col_val * 0.55, base_col_val).astype(np.float32)
        base_col_sub = np.where(sh_col, base_col_sub * 0.55, base_col_sub).astype(np.float32)
    gc.log(f"  [Shadow Hard-Guard] SynVal GT hit={sh_val_gt_hit} | SynVal neg damped={int(sh_val.sum())} | Test COLOR damped={int(sh_col.sum())}")

    # Multi-view LOO Track Consensus using V11's 10,269-poly COLOR tracks!
    ts_iv, tw_iv = gm._compute_loo_track_means(base_col_val, meta8["val_trks_strict"], meta8["val_trks_wide"])
    base_col_te_full = np.zeros(N_te, dtype=np.float32)
    base_col_te_full[col_idx] = base_col_sub
    ts_ct, tw_ct = gm._compute_loo_track_means(base_col_te_full, tracks_strict_v11, g_ir["te_tracks_wide"])

    best_w_trk, best_sv_trk_f1 = 0.22, -1.0
    wide_val_groups = {"G02", "G06", "G09", "G12"}
    for w_t in (0.14, 0.18, 0.22, 0.26):
        cv_t = ((1.0 - w_t) * base_col_val + w_t * (0.70 * ts_iv + 0.30 * tw_iv)).astype(np.float32)
        for tc_test in (0.36, 0.39, 0.42, 0.45):
            mf_ = np.zeros(N_tr, dtype=bool)
            mf_[val_tr_indices] = cv_t >= tc_test
            f1_, _, _, _, _ = v4tf.eval_exact_tiou(mf_, pos_frames, empty_frames, subset_groups=wide_val_groups)
            if f1_ > best_sv_trk_f1:
                best_sv_trk_f1, best_w_trk = f1_, w_t

    cons_col_val = ((1.0 - best_w_trk) * base_col_val + best_w_trk * (0.70 * ts_iv + 0.30 * tw_iv)).astype(np.float32)
    cons_col_te_full = ((1.0 - best_w_trk) * base_col_te_full + best_w_trk * (0.70 * ts_ct + 0.30 * tw_ct)).astype(np.float32)
    cons_col_sub = cons_col_te_full[col_idx]
    tc_ens, ag_ens = _col_metrics(cons_col_sub)
    gc.log(
        f"  ENSEMBLE COLOR (w_trk={best_w_trk:.2f}): SynVal_AP={average_precision_score(y_val, cons_col_val):.4f} "
        f"| V11_trk={tc_ens:.4f} Top1200_agr={ag_ens:.4f}"
    )

    # Core-Ownership Bleed & Duplicate Polygon Arbiter
    ma_prob_col = 0.50 * s_defs["v11_macnx"][1] + 0.50 * s_defs["v11_mar34"][1]
    ff_cin_col = ff_r34["test"]["c_in_core"][col_idx]
    ff_cout_col = ff_r34["test"]["c_out_ring"][col_idx]
    sp_int_col = te_pd["sp_int"][col_idx]

    def _apply_v11_bleed_and_dup(sel_col: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int, str]], int]:
        out = sel_col.copy()
        dup_sup = 0
        for pa, pb in dup_pairs_col_local:
            if out[pa] and out[pb]:
                if cons_col_sub[pa] >= cons_col_sub[pb]:
                    out[pb] = False
                else:
                    out[pa] = False
                dup_sup += 1
        active = []
        for pa, pb in touch_pairs_col:
            if out[pa] and out[pb]:
                a, b = (pa, pb) if cons_col_sub[pa] >= cons_col_sub[pb] else (pb, pa)
                active.append((float(cons_col_sub[a]), a, b))
        active.sort(reverse=True)
        bleeds = []
        for _, a, b in active:
            if not (out[a] and out[b]) or col_ring_strong[b]:
                continue
            cond_ma = (ma_prob_col[a] - ma_prob_col[b] >= 0.18) and (ma_prob_col[b] < 0.58) and (out_max[b] > in_core_max[b] + 0.5)
            cond_ff = (ff_cin_col[a] >= 0.40) and (ff_cin_col[b] < 0.25) and (ff_cout_col[b] > ff_cin_col[b] + 0.18) and (sp_int_col[b] < 30.0)
            if cond_ma or cond_ff:
                out[b] = False
                bleeds.append((a, b, "ff2d" if cond_ff else "ma"))
        return out, bleeds, dup_sup

    gc.log("  --- V11 COLOR Calibration Operating Table ---")
    t_grid = np.linspace(0.30, 0.56, 53)
    op_rows = []
    for tc in t_grid:
        sel_raw = cons_col_sub >= float(tc)
        sel_arb, b_pairs, d_sup = _apply_v11_bleed_and_dup(sel_raw)
        cnt_raw, cnt_arb = int(sel_raw.sum()), int(sel_arb.sum())
        v1_r = int((sel_arb & m1_te[col_idx]).sum()) / 353.0
        ring_r = int((sel_arb & col_ring_strong).sum()) / max(int(col_ring_strong.sum()), 1)

        in_sel = np.zeros(N_te, dtype=bool)
        in_sel[col_idx[sel_arb]] = True
        ts_sel, _ = gm._compute_loo_track_means(in_sel.astype(np.float32), tracks_strict_v11, g_ir["te_tracks_wide"])
        sel_hc = sel_arb & hc_col
        agree_t = float(ts_sel[col_idx][sel_hc].mean()) if int(sel_hc.sum()) > 0 else 0.0

        m_av = np.zeros(N_tr, dtype=bool)
        m_av[val_tr_indices] = cons_col_val >= float(tc)
        f1_av, rec_av, prec_av, _, _ = v4tf.eval_exact_tiou(m_av, pos_frames, empty_frames, subset_groups=wide_val_groups)
        op_rows.append((float(tc), cnt_raw, cnt_arb, len(b_pairs), d_sup, v1_r, ring_r, agree_t, f1_av, rec_av, prec_av, sel_arb))

    if t_col_override is not None:
        chosen = min(op_rows, key=lambda r: abs(r[0] - float(t_col_override)))
    else:
        elig = [r for r in op_rows if 1120 <= r[2] <= 1340 and r[5] >= 0.90 and r[6] >= 0.80]
        if not elig:
            elig = [r for r in op_rows if 1050 <= r[2] <= 1380 and r[5] >= 0.88]
        chosen = max(elig, key=lambda r: (round(r[8], 4), round(r[7], 4), -abs(r[2] - 1220)))

    best_t_col = chosen[0]
    sel_col_final, bleed_pairs_final, dup_col_final = _apply_v11_bleed_and_dup(cons_col_sub >= best_t_col)
    best_cf1 = chosen[8]

    for r in op_rows:
        tc, cr, ca, nb, nd, v1r, rgr, agr, f1av, rcav, prav, s_arb = r
        if round(tc, 3) in {0.34, 0.36, 0.38, 0.40, 0.42, 0.44, 0.46} or abs(tc - best_t_col) <= 0.012:
            sf = np.zeros(N_te, dtype=bool); sf[col_idx] = s_arb
            v8k = int((sf & m8_te).sum())
            newh = int((sf & ~m8_te).sum())
            drph = int((col_te & m8_te & ~sf).sum())
            mk = " <-- CHOSEN" if abs(tc - best_t_col) < 1e-4 else ""
            gc.log(
                f"    t={tc:.3f} | COL {cr:4d}->{ca:4d} (bld=-{nb:2d}) | V1={v1r:.0%} R8={rgr:.0%} V11_agr={agr:.3f} "
                f"| V8k={v8k:4d} NEW={newh:3d} DRP={drph:3d} | SynVal={f1av:.4f}(R={rcav:.2f} P={prav:.2f}){mk}"
            )

    # =========================================================================
    # 2. REGIME B (MONO_WIDE & MONO_MED_HIGH, n>=28, 122 frames)
    # =========================================================================
    v4_cnx_oof = 0.60 * v4c["convnext_tiny"]["oof_z_cal"] + 0.40 * v4c["convnext_tiny_s2"]["oof_z_cal"]
    v4_cnx_te = 0.60 * v4c["convnext_tiny"]["te_z_cal"] + 0.40 * v4c["convnext_tiny_s2"]["te_z_cal"]
    v8_cnx_oof, v8_cnx_te = v8p["v8_ctx135_cnx"]["oof_z_cal"], v8p["v8_ctx135_cnx"]["te_z_cal"]
    v6_cnx_oof, v6_cnx_te = v6p["v6_clean_cnx"]["oof_z_cal"], v6p["v6_clean_cnx"]["te_z_cal"]
    v7_cnx_oof, v7_cnx_te = v7p["v7_tarc_cnx"]["oof_z_cal"], v7p["v7_tarc_cnx"]["te_z_cal"]
    mv_oof, mv_te = v5m["oof_z_cal"], v5m["te_z_cal"]
    rn_oof, rn_te = pack_ir["rnet_tr"][:, 0], pack_ir["rnet_te"][:, 0]

    zm_oof, zm_te = v11w["v11_zoom150_cnx"]["oof_z_cal"], v11w["v11_zoom150_cnx"]["te_z_cal"]
    mr_oof, mr_te = v11w["v11_ma240_r34"]["oof_z_cal"], v11w["v11_ma240_r34"]["te_z_cal"]
    mc_oof, mc_te = v11w["v11_ma240_cnx"]["oof_z_cal"], v11w["v11_ma240_cnx"]["te_z_cal"]
    ff_oof_cal = _calibrate_per_fold_q99(ff_oof_z, y, fold_logo)
    ff_te_cal = np.zeros(N_te, dtype=np.float32)
    for f_id in range(4):
        fm = fold_logo == f_id
        neg = fm & (y == 0)
        q50 = float(np.median(ff_oof_z[neg]))
        q99 = float(np.percentile(ff_oof_z[neg], 99.0))
        ff_te_cal += ((ff_te_z - q50) / max(q99 - q50, 0.5)) / 4.0

    w_tr_neg = (n_p_tr >= 28.0) & (y == 0)

    def _norm_w(o: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q50 = float(np.median(o[w_tr_neg]))
        q99 = float(np.percentile(o[w_tr_neg], 99.0))
        sc = max(q99 - q50, 0.2)
        return (o - q50) / sc, (t - q50) / sc

    w_pairs = {
        "v8": _norm_w(v8_cnx_oof, v8_cnx_te),
        "c6": _norm_w(v6_cnx_oof, v6_cnx_te),
        "c7": _norm_w(v7_cnx_oof, v7_cnx_te),
        "c4": _norm_w(v4_cnx_oof, v4_cnx_te),
        "mv": _norm_w(mv_oof, mv_te),
        "rn": _norm_w(rn_oof, rn_te),
        "zm": _norm_w(zm_oof, zm_te),
        "mr": _norm_w(mr_oof, mr_te),
        "ff": _norm_w(ff_oof_cal, ff_te_cal),
    }

    leg_mw_o = (
        0.30 * _sigmoid((w_pairs["v8"][0] - 1.0) * 1.8)
        + 0.22 * _sigmoid((w_pairs["c6"][0] - 1.0) * 1.8)
        + 0.16 * _sigmoid((w_pairs["c7"][0] - 1.0) * 1.8)
        + 0.12 * _sigmoid((w_pairs["c4"][0] - 1.0) * 1.8)
        + 0.12 * _sigmoid((w_pairs["mv"][0] - 1.0) * 1.8)
        + 0.08 * _sigmoid((w_pairs["rn"][0] - 1.0) * 1.8)
    ).astype(np.float32)
    leg_mw_t = (
        0.30 * _sigmoid((w_pairs["v8"][1] - 1.0) * 1.8)
        + 0.22 * _sigmoid((w_pairs["c6"][1] - 1.0) * 1.8)
        + 0.16 * _sigmoid((w_pairs["c7"][1] - 1.0) * 1.8)
        + 0.12 * _sigmoid((w_pairs["c4"][1] - 1.0) * 1.8)
        + 0.12 * _sigmoid((w_pairs["mv"][1] - 1.0) * 1.8)
        + 0.08 * _sigmoid((w_pairs["rn"][1] - 1.0) * 1.8)
    ).astype(np.float32)

    v11_mw_o = (0.45 * _sigmoid((w_pairs["zm"][0] - 1.0) * 1.8) + 0.40 * _sigmoid((w_pairs["mr"][0] - 1.0) * 1.8) + 0.15 * _sigmoid((w_pairs["ff"][0] - 1.0) * 1.8)).astype(np.float32)
    v11_mw_t = (0.45 * _sigmoid((w_pairs["zm"][1] - 1.0) * 1.8) + 0.40 * _sigmoid((w_pairs["mr"][1] - 1.0) * 1.8) + 0.15 * _sigmoid((w_pairs["ff"][1] - 1.0) * 1.8)).astype(np.float32)

    best_mw_w, best_mw_ap = 0.0, -1.0
    for w_n in (0.0, 0.15, 0.25, 0.35):
        cand_o = (1.0 - w_n) * leg_mw_o + w_n * v11_mw_o
        ap_w = float(average_precision_score(y[n_p_tr >= 28.0], cand_o[n_p_tr >= 28.0]))
        if ap_w > best_mw_ap:
            best_mw_ap, best_mw_w = ap_w, w_n
    base_mw_oof = ((1.0 - best_mw_w) * leg_mw_o + best_mw_w * v11_mw_o).astype(np.float32)
    base_mw_te = ((1.0 - best_mw_w) * leg_mw_t + best_mw_w * v11_mw_t).astype(np.float32)

    ts_mwo, tw_mwo = gm._compute_loo_track_means(base_mw_oof, g_ir["tr_tracks_strict"], g_ir["tr_tracks_wide"])
    ts_mwt, tw_mwt = gm._compute_loo_track_means(base_mw_te, g_ir["te_tracks_strict"], g_ir["te_tracks_wide"])
    cons_mw_oof = (0.72 * base_mw_oof + 0.28 * (0.65 * ts_mwo + 0.35 * tw_mwo)).astype(np.float32)
    cons_mw_te = (0.72 * base_mw_te + 0.28 * (0.65 * ts_mwt + 0.35 * tw_mwt)).astype(np.float32)

    # Strict MONO_WIDE sliver geometry guard (enabled only if it removes 0 train GT wide hotspots)
    bad_w_tr = (pg_tr[:, 1] < 0.25) | (pg_tr[:, 2] > 3.2) | (pg_tr[:, 3] < 0.70)
    bad_w_te = (pg_te[:, 1] < 0.25) | (pg_te[:, 2] > 3.2) | (pg_te[:, 3] < 0.70)
    gt_lost_w = int(((y == 1) & (n_p_tr >= 28.0) & bad_w_tr).sum())
    if gt_lost_w == 0:
        cons_mw_oof = np.where(bad_w_tr, cons_mw_oof * 0.40, cons_mw_oof).astype(np.float32)
        cons_mw_te = np.where(bad_w_te, cons_mw_te * 0.40, cons_mw_te).astype(np.float32)
    gc.log(f"\n[MONO_WIDE Geometry Guard] Train GT lost={gt_lost_w}, enabled={gt_lost_w==0}, w_v11={best_mw_w:.2f}, AP={best_mw_ap:.4f}")

    # [V13c clean] MONO_WIDE threshold is chosen ONLY by train-set LOGO TIoU (no test-set prior).
    best_mw_f1, raw_tw_mono = -1.0, 0.56
    for tw_t in np.linspace(0.40, 0.72, 65):
        m_sub = (n_p_tr >= 28.0) & (cons_mw_oof >= float(tw_t))
        f1, _, _, _, _ = v4tf.eval_exact_tiou(m_sub, pos_frames, empty_frames, subset_groups=wide_val_groups)
        if f1 > best_mw_f1:
            best_mw_f1, raw_tw_mono = f1, float(tw_t)
    tw_mono = raw_tw_mono
    f1_tw, _, _, _, _ = v4tf.eval_exact_tiou((n_p_tr >= 28.0) & (cons_mw_oof >= tw_mono), pos_frames, empty_frames, subset_groups=wide_val_groups)
    gc.log(f"  Regime B (MONO_WIDE): tw_mono={tw_mono:.3f} (train LOGO TIoU={f1_tw:.4f})")

    # =========================================================================
    # 3. REGIME C (MONO_CLOSE / MONO_MED_LOW, n<28, 374 frames)
    # =========================================================================
    leg_cm_o = (
        0.15 * _sigmoid((v8_cnx_oof - 1.0) * 2.0)
        + 0.25 * _sigmoid((v4_cnx_oof - 1.0) * 2.0)
        + 0.22 * _sigmoid((v6_cnx_oof - 1.0) * 2.0)
        + 0.16 * _sigmoid((v7_cnx_oof - 1.0) * 2.0)
        + 0.12 * _sigmoid((mv_oof - 1.0) * 2.0)
        + 0.10 * _sigmoid(v4f["tab_oof_z"])
    ).astype(np.float32)
    leg_cm_t = (
        0.15 * _sigmoid((v8_cnx_te - 1.0) * 2.0)
        + 0.25 * _sigmoid((v4_cnx_te - 1.0) * 2.0)
        + 0.22 * _sigmoid((v6_cnx_te - 1.0) * 2.0)
        + 0.16 * _sigmoid((v7_cnx_te - 1.0) * 2.0)
        + 0.12 * _sigmoid((mv_te - 1.0) * 2.0)
        + 0.10 * _sigmoid(v4f["tab_te_z"])
    ).astype(np.float32)

    v11_close_o = (
        0.45 * _sigmoid((mc_oof - 1.0) * 2.0)
        + 0.40 * _sigmoid((mr_oof - 1.0) * 2.0)
        + 0.15 * _sigmoid((ff_oof_cal - 1.0) * 2.0)
    ).astype(np.float32)
    v11_close_t = (
        0.45 * _sigmoid((mc_te - 1.0) * 2.0)
        + 0.40 * _sigmoid((mr_te - 1.0) * 2.0)
        + 0.15 * _sigmoid((ff_te_cal - 1.0) * 2.0)
    ).astype(np.float32)

    bad_tr = (pg_tr[:, 3] < 0.72) | (pg_tr[:, 2] > 4.2) | (pg_tr[:, 1] < 0.22)
    bad_te = (pg_te[:, 3] < 0.72) | (pg_te[:, 2] > 4.2) | (pg_te[:, 1] < 0.22)
    use_geom_guard = int(((y == 1) & (n_p_tr < 28.0) & bad_tr).sum()) == 0
    fn4 = v4d["feat_names"]
    j_fcc, j_psat = fn4.index("eo_frame_max_sat_cc_frac"), fn4.index("eo_partner_sat_frac")
    glare_tr = (np.clip((v4d["F_tr"][:, j_fcc] - 0.02) / 0.06, 0.0, 1.0) * (0.5 + 0.5 * np.clip(v4d["F_tr"][:, j_psat] / 0.05, 0.0, 1.0))).astype(np.float32)
    glare_te = (np.clip((v4d["F_te"][:, j_fcc] - 0.02) / 0.06, 0.0, 1.0) * (0.5 + 0.5 * np.clip(v4d["F_te"][:, j_psat] / 0.05, 0.0, 1.0))).astype(np.float32)

    wc_close = 0.15
    base_cm_oof = np.where(n_p_tr < 12.0, (1.0 - wc_close) * leg_cm_o + wc_close * v11_close_o, leg_cm_o).astype(np.float32)
    base_cm_te = np.where(n_p_te < 12.0, (1.0 - wc_close) * leg_cm_t + wc_close * v11_close_t, leg_cm_t).astype(np.float32)
    ts_cmo, tw_cmo = gm._compute_loo_track_means(base_cm_oof, g_ir["tr_tracks_strict"], g_ir["tr_tracks_wide"])
    ts_cmt, tw_cmt = gm._compute_loo_track_means(base_cm_te, g_ir["te_tracks_strict"], g_ir["te_tracks_wide"])
    cons_cm0_oof = (0.72 * base_cm_oof + 0.28 * (0.65 * ts_cmo + 0.35 * tw_cmo)).astype(np.float32)
    cons_cm0_te = (0.72 * base_cm_te + 0.28 * (0.65 * ts_cmt + 0.35 * tw_cmt)).astype(np.float32)

    neg_close_groups = ("G05", "G07", "G08", "G10", "G11")
    fold_close_params = {}
    for hold_fold in (0, 1, 3):
        tr_folds = {0, 1, 3} - {hold_fold}
        bf_b, b_tup = -1.0, (0.12, 0.54)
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
                        bf_b, b_tup = fb, (al, float(tc))
        fold_close_params[hold_fold] = b_tup
        gc.log(f"  Close Holdout F{hold_fold}: score={bf_b:.4f}, wc={wc_close:.2f}, alpha={b_tup[0]:.2f}, tc={b_tup[1]:.3f}")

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
    gc.log(f"V11 GATE 1 - LOGO NESTED TIoU_hotspot : F1={nf1:.5f} (R={nr:.4f}, P={np_:.4f}, {npr}/{ngt})")
    gc.log(f"V11 GATE 1 - CONSENSUS TIoU_hotspot   : F1={cf1:.5f} (R={cr:.4f}, P={cp_:.4f}, {cpr}/{cgt})")
    neg_fp_tot = 0
    for g in sorted({f["group"] for f in by_key_tr.values()}):
        gf1_n, _, _, gg, gp_n = v4tf.eval_exact_tiou(nested_mask, pos_frames, empty_frames, subset_groups={g})
        if gg > 0:
            gc.log(f"  {g} (GT={gg:3d}): Nested F1={gf1_n:.4f} ({gp_n:3d})")
        else:
            neg_fp_tot += gp_n
            gc.log(f"  {g} (Neg   ): Nested FP={gp_n:3d}")
    gc.log(f"  TOTAL Neg-group FP (G05..G12) = {neg_fp_tot}")

    # Assemble final Test mask across Regimes A, B, C + All-IR duplicate polygon NMS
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
    # GATE 2: Public LB Rosetta-Stone Alignment (V11 vs V8 vs V10 & Deltas!)
    # =========================================================================
    gc.log("\n=== V11 GATE 2: PUBLIC LB ROSETTA-STONE DIAGNOSTICS ===")
    for tag_r, m_sub in [
        ("V8  ALL", m8_te),
        ("V10 ALL", m10_te),
        ("V11 ALL", test_mask),
        ("V11 \\ V8 (ADDED)", test_mask & (~m8_te)),
        ("V8 \\ V11 (DROPPED)", m8_te & (~test_mask)),
        ("V11 \\ V10 (ADD vs V10)", test_mask & (~m10_te)),
        ("V10 \\ V11 (DRP vs V10)", m10_te & (~test_mask)),
    ]:
        cnt = int(m_sub.sum())
        if cnt == 0:
            gc.log(f"  {tag_r:22s}: n=0")
            continue
        r_frac = 100.0 * float(meta8["te_diag"]["ring_any"][m_sub].mean())
        gc.log(
            f"  {tag_r:22s}: n={cnt:4d} (COL={int((m_sub&col_te).sum()):4d}, MONO={int((m_sub&~col_te).sum()):3d}) | "
            f"hot_a4={100*te_pd['hot_a4'][m_sub].mean():5.2f}% ch0_p95={te_pd['ch0_p95'][m_sub].mean():4.2f} "
            f"T_max={te_pd['T_max'][m_sub].mean():5.1f} sp_int={te_pd['sp_int'][m_sub].mean():4.1f} "
            f"rmax={te_pd['rmax'][m_sub].mean():4.1f} ring={r_frac:4.1f}%"
        )

    # =========================================================================
    # 4. Root-Cause Prediction (Exact V8/V10 Proven Predictor -> F1_TEXT=1.0)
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
        0.22 * _softmax4(v8_c_te_ir) + 0.23 * _softmax4(v4_te_c_ir)
        + 0.20 * _softmax4(v6_te_c_ir) + 0.15 * _softmax4(v7_te_c_ir)
        + 0.12 * _softmax4(mv_te_c_ir) + 0.08 * _softmax4(v5s["te_cause"])
    ).astype(np.float32)

    frame_ids = np.zeros(N_tr, dtype=np.int32)
    for fi, k in enumerate(tr_keys):
        s, e = tr_slices[k]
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
        f"\nFULL 2,092-FRAME OFFICIAL OOF (V11 IR + V3 EO): F1_TIoU={mf['F1_TIoU']:.5f} | ProjScore={proj:.5f} | "
        f"CauseCov={eval_full['cause_coverage']:.2f} | panel={mf['solar_panel']['F1']:.5f} crack={mf['crack']['F1']:.5f} hotspot={mf['hotspot']['F1']:.5f}"
    )

    # Breakdown by regime & MONO flight components
    gc.log("\n--- V11 Test Hotspot Distribution by Regime ---")
    for rname, cond in [
        ("COLOR", col_te),
        ("MONO_CLOSE", (~col_te) & (n_p_te < 12)),
        ("MONO_MED", (~col_te) & (n_p_te >= 12) & (n_p_te < 28)),
        ("MONO_MH", (~col_te) & (n_p_te >= 28) & (n_p_te < 50)),
        ("MONO_WIDE", (~col_te) & (n_p_te >= 50)),
    ]:
        tot = int((test_mask & cond).sum())
        fc = sum(1 for k in te_keys if te_slices[k][1] > te_slices[k][0] and cond[te_slices[k][0]] and test_mask[te_slices[k][0] : te_slices[k][1]].any())
        gc.log(f"  {rname:12s}: {tot:4d} hotspots in {fc:3d} frames (V8={int((m8_te&cond).sum()):4d}, V10={int((m10_te&cond).sum()):4d})")
    comp_counts = {}  # [V13c clean] per-test-flight diagnostics anchored on named test frames removed

    # =========================================================================
    # GATE 3: Render Mandatory 2.5x Visual Audit Montages
    # =========================================================================
    by_key_te = {m["key"]: m for m in ds["test_frames"]}
    p2k = [""] * N_te
    p2j = np.zeros(N_te, dtype=np.int32)
    for k in te_keys:
        a, b = te_slices[k]
        for j in range(b - a):
            p2k[a + j] = k
            p2j[a + j] = j

    img_cache: dict[str, np.ndarray] = {}
    def _crop_25x(p: int, bcol: tuple[int, int, int], tag_txt: str) -> np.ndarray:
        k = p2k[p]; j = int(p2j[p])
        if k not in img_cache:
            img_cache[k] = gc.read_im(by_key_te[k]["image"])
        im = img_cache[k]
        H, W = im.shape[:2]
        pts = np.asarray(te_polys[k][j], dtype=np.float32)
        x0, y0 = pts.min(axis=0); x1, y1 = pts.max(axis=0)
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        rad = max(x1 - x0, y1 - y0, 24.0) * 1.45
        xa, xb = max(0, int(cx - rad)), min(W, int(cx + rad))
        ya, yb = max(0, int(cy - rad)), min(H, int(cy + rad))
        crop = im[ya:yb, xa:xb].copy()
        pts_i = np.round(pts - np.array([xa, ya])).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(crop, [pts_i], True, bcol, 2)
        t = cv2.resize(crop, (180, 180), interpolation=cv2.INTER_LINEAR)
        cv2.putText(t, f"{Path(k).stem[5:]}:{j} {tag_txt}", (3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
        cv2.putText(t, f"s11={cons_te[p]:.2f} ha4={100*te_pd['hot_a4'][p]:.1f}%", (3, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 255, 255), 1)
        cv2.putText(t, f"Tm={te_pd['T_max'][p]:.0f} sp={te_pd['sp_int'][p]:.0f} r={int(meta8['te_diag']['ring_any'][p])}", (3, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 255, 0), 1)
        return t

    rng = np.random.RandomState(2026)
    def _build_delta_montage(idxs: np.ndarray, bcol: tuple[int, int, int], tag_p: str, out_name: str) -> Path:
        top24 = idxs[np.argsort(-cons_te[idxs])[:24]] if len(idxs) > 0 else np.array([], np.int64)
        rem = np.setdiff1d(idxs, top24)
        rnd24 = rng.choice(rem, size=min(24, len(rem)), replace=False) if len(rem) > 0 else np.array([], np.int64)
        all_p = np.concatenate([top24, rnd24])
        rows = []
        for r in range(8):
            tiles = [_crop_25x(int(all_p[r*6+c]), bcol, "TOP" if r < 4 else "RND") if (r*6+c) < len(all_p) else np.zeros((180, 180, 3), dtype=np.uint8) for c in range(6)]
            rows.append(np.hstack(tiles))
        out_p = SCRATCH_DIR / out_name
        cv2.imencode(".jpg", np.vstack(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 88])[1].tofile(str(out_p))
        return out_p

    added_idx = np.flatnonzero(test_mask & (~m8_te))
    dropped_idx = np.flatnonzero(m8_te & (~test_mask))
    p_added = _build_delta_montage(added_idx, (0, 255, 0), "ADD", "v11_audit_added_vs_V8.jpg")
    p_dropped = _build_delta_montage(dropped_idx, (0, 0, 255), "DRP", "v11_audit_dropped_vs_V8.jpg")

    # Full-frame V8 vs V11 compare on 7 key frames (G=both, Y=V11_add, M=V8_drop)
    ff_rows = []
    # [V13c clean] audit frames picked automatically: the 7 frames whose hotspot set changed most vs V8
    _chg = lambda kk: int((test_mask[te_slices[kk][0]:te_slices[kk][1]] != m8_te[te_slices[kk][0]:te_slices[kk][1]]).sum())
    _ff = sorted([kk for kk in te_keys if te_slices[kk][1] > te_slices[kk][0]], key=lambda kk: (-_chg(kk), kk))[:7]
    for stem in [Path(kk).stem for kk in _ff]:
        k_ir = f"test/IR/image/{stem}.jpg"
        im = gc.read_im(by_key_te[k_ir]["image"])
        raw = cv2.resize(im, (480, 384))
        vis = raw.copy()
        sx_i, sy_i = 480.0 / im.shape[1], 384.0 / im.shape[0]
        s, e = te_slices[k_ir]
        nb = na = nd = 0
        for j, pts_l in enumerate(te_polys[k_ir]):
            p = s + j
            pts = (np.asarray(pts_l, dtype=np.float32) * [sx_i, sy_i]).astype(np.int32)
            if test_mask[p] and m8_te[p]:
                cv2.polylines(vis, [pts], True, (0, 255, 0), 2); nb += 1
            elif test_mask[p] and not m8_te[p]:
                cv2.polylines(vis, [pts], True, (0, 255, 255), 2); na += 1
            elif m8_te[p] and not test_mask[p]:
                cv2.polylines(vis, [pts], True, (255, 0, 255), 2); nd += 1
        cv2.putText(raw, f"{stem} RAW", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.putText(vis, f"{stem} V11={nb+na} (keep={nb} +add={na} -drp={nd})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)
        ff_rows.append(np.hstack([raw, vis]))
    p_ffcmp = SCRATCH_DIR / "v11_audit_fullframe_compare.jpg"
    cv2.imencode(".jpg", np.vstack(ff_rows), [int(cv2.IMWRITE_JPEG_QUALITY), 88])[1].tofile(str(p_ffcmp))

    # =========================================================================
    # GATE 4: Official Export, Integrity Check, ZIP & Validation Report
    # =========================================================================
    v11_sub: dict[str, list[dict[str, Any]]] = {}
    eo_cracks = 0
    for k in ds["test_keys"]:
        objs = base_data[k]
        if "/EO/" in k:
            v11_sub[k] = [dict(o) for o in objs]
            eo_cracks += sum(1 for o in objs if o["label"] == "crack")
        else:
            s, e = te_slices[k]
            f_mask = test_mask[s:e]
            f_causes = te_cause_final[s:e]
            new_objs = []
            for o, is_hs, c_name in zip(objs, f_mask, f_causes):
                if bool(is_hs):
                    new_objs.append({"label": "hotspot", "points": o["points"], "reason": gc.REASONS[c_name]})
                else:
                    new_objs.append({"label": "solar_panel", "points": o["points"]})
            v11_sub[k] = new_objs

    ts = gc.stamp()
    out_json = gc.OUT_DIR / f"summit_v11_wctx_ff2d_{ts}_v11.json"
    with out_json.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(v11_sub, ensure_ascii=False, indent=2, allow_nan=False))
    out_zip = out_json.with_suffix(".zip")
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(out_json, arcname=out_json.name)

    ok_official, official_msg = gc.check_submission_official(out_json, ds["kit_dir"])

    invalid_shapely = oob_cnt = 0
    lbl_cnt = collections.Counter()
    sub_cnt = collections.Counter()
    for k in ds["test_keys"]:
        im = gc.read_im(by_key_te[k]["image"])
        h, w = im.shape[:2]
        for o in v11_sub[k]:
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
    sha256_hex = _sha256(out_json)

    val_rep = {
        "version": "v11",
        "json_path": str(out_json),
        "zip_path": str(out_zip),
        "size_bytes": len(raw_bytes),
        "sha256": sha256_hex,
        "bom": has_bom,
        "crlf_count": crlf_cnt,
        "invalid_shapely": invalid_shapely,
        "oob": oob_cnt,
        "eo_cracks": eo_cracks,
        "label_counts": dict(lbl_cnt),
        "root_cause_counts": dict(sub_cnt),
        "official_ok": ok_official,
        "official_msg": official_msg.strip(),
        "logo_nested_hotspot_f1": float(nf1),
        "logo_consensus_hotspot_f1": float(cf1),
        "neg_fp_total": int(neg_fp_tot),
        "full_oof_f1_tiou": float(mf["F1_TIoU"]),
        "proj_score": float(proj),
        "thresholds": {"t_col": float(best_t_col), "tw_mono": float(tw_mono), "tc_cons": float(tc_cons)},
        "audits": {"added": str(p_added), "dropped": str(p_dropped), "fullframe": str(p_ffcmp)},
    }
    rep_json = REPORT_DIR / f"{out_json.stem}_validation.json"
    gc.save_json(rep_json, val_rep)

    with (ART11 / "v11_fusion_results.pkl").open("wb") as f:
        pickle.dump({
            "val_rep": val_rep, "cons_te": cons_te, "test_mask": test_mask,
            "nested_mask": nested_mask, "cons_mask": cons_mask,
            "bleed_pairs_final": bleed_pairs_final, "comp_counts": comp_counts,
        }, f, protocol=pickle.HIGHEST_PROTOCOL)

    gc.log(
        f"\n[Step D DONE in {time.time()-t0:.1f}s] Export={out_json.name} ({len(raw_bytes)/(1024*1024):.2f} MiB) | "
        f"official_ok={ok_official} | SHA256={sha256_hex[:16]}... | report={rep_json.name}"
    )
    gc.log(f"  Visual Audits: {p_added} | {p_dropped} | {p_ffcmp}")

    if not ok_official or invalid_shapely > 0 or oob_cnt > 0 or len(sub_cnt) < 6 or eo_cracks != 48 or has_bom or crlf_cnt > 0:
        raise RuntimeError("V11 failed official submission integrity checks!")
    return val_rep


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--t-col", type=float, default=None)
    args = parser.parse_args()
    main(t_col_override=args.t_col)
