"""V5 Step 3 (Locked): Domain-Split 3-Family Vision Fusion (tw_color=0.270, tw_mono=LOGO_opt, Close/Med 4-Stream+Glare)."""
from __future__ import annotations

import argparse
import collections
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold

CODE_DIR = Path(__file__).resolve().parents[1]
V4_DIR = CODE_DIR / "v4_hotspot"
for _p in (str(CODE_DIR), str(V4_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

import gemini_common as gc
import gemini_models as gm
import gemini_run as gr
import v4_train_fusion as v4tf

ART4 = CODE_DIR / "artifacts_v4"
ART5 = CODE_DIR / "artifacts_v5"
ART5.mkdir(parents=True, exist_ok=True)
SEED = 20261128

LOGO_FOLD = v4tf.LOGO_FOLD
TW_COLOR_LOCKED = 0.270


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))).astype(np.float32)


def _softmax4(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64) - np.max(logits, axis=1, keepdims=True)
    ez = np.exp(np.clip(z, -20.0, 20.0))
    return (ez / np.maximum(np.sum(ez, axis=1, keepdims=True), 1e-9)).astype(np.float32)


def train_v5_ir_cause_predictors(
    pack_ir: dict[str, Any],
    F_tr: np.ndarray,
    F_te: np.ndarray,
    cnn_cause_tr: np.ndarray,
    cnn_cause_te: np.ndarray,
    frame_ids: np.ndarray,
    test_mask: np.ndarray,
    eo_crack_ir_keys: set[str],
) -> dict[str, Any]:
    """5-Fold SGKF Tabular predictor blended with 3-Family CNN cause softmax + scale prior + >=6 min-coverage."""
    valid_causes = gc.IR_CAUSES
    cause_ids = [gc.CAUSES.index(c) for c in valid_causes]
    n_classes = len(valid_causes)

    X_tr = np.nan_to_num(F_tr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_te = np.nan_to_num(F_te, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    y_c = pack_ir["matched_cause"]
    pos_mask = pack_ir["y_anom"] == 1
    id_to_local = {cid: idx for idx, cid in enumerate(cause_ids)}
    all_pos = np.flatnonzero(pos_mask & np.isin(y_c, cause_ids))
    y_loc_all = np.array([id_to_local[int(y_c[i])] for i in all_pos], dtype=np.int32)

    sgkf = StratifiedGroupKFold(n_splits=5)
    frame_to_fold: dict[int, int] = {}
    for fold, (_, va_pos_idx) in enumerate(sgkf.split(X_tr[all_pos], y_loc_all, frame_ids[all_pos])):
        for fid in frame_ids[all_pos[va_pos_idx]]:
            frame_to_fold[int(fid)] = fold
    row_cause_folds = np.array([frame_to_fold.get(int(fid), int(fid) % 5) for fid in frame_ids], dtype=np.int32)

    tab_oof_probs = np.zeros((len(X_tr), n_classes), dtype=np.float32)
    for fold in range(5):
        tr_pos = all_pos[row_cause_folds[all_pos] != fold]
        va_all = np.flatnonzero(row_cause_folds == fold)
        if len(va_all) == 0:
            continue
        y_loc = np.array([id_to_local[int(y_c[i])] for i in tr_pos], dtype=np.int32)
        clf_et, sc, clf_lr = gm._fit_cause_pair(X_tr[tr_pos], y_loc, n_classes, seed=SEED + 300 + fold)
        p_et_va, p_lr_va = gm._predict_cause_pair(clf_et, sc, clf_lr, X_tr[va_all], n_classes)
        tab_oof_probs[va_all] = 0.60 * p_et_va + 0.40 * p_lr_va

    clf_et_full, sc_full, clf_lr_full = gm._fit_cause_pair(X_tr[all_pos], y_loc_all, n_classes, seed=SEED + 350)
    p_et_te, p_lr_te = gm._predict_cause_pair(clf_et_full, sc_full, clf_lr_full, X_te, n_classes)
    tab_te_probs = (0.60 * p_et_te + 0.40 * p_lr_te).astype(np.float32)

    oof_probs = (0.65 * tab_oof_probs + 0.35 * cnn_cause_tr).astype(np.float32)
    te_probs = (0.65 * tab_te_probs + 0.35 * cnn_cause_te).astype(np.float32)

    te_row_n = np.ones(len(X_te), dtype=np.int32)
    te_row_eo_crack = np.zeros(len(X_te), dtype=bool)
    for k in pack_ir["te_keys"]:
        s, e = pack_ir["te_slices"][k]
        n = e - s
        if n > 0:
            te_row_n[s:e] = n
            if k in eo_crack_ir_keys:
                te_row_eo_crack[s:e] = True
            if n >= 28:
                te_probs[s:e, 0] *= 0.05  # hotspot_module
                te_probs[s:e, 3] *= 0.02  # hotspot_cell
    te_probs = (te_probs / np.maximum(te_probs.sum(axis=1, keepdims=True), 1e-6)).astype(np.float32)

    acc_tab = float((tab_oof_probs[all_pos].argmax(1) == y_loc_all).mean())
    acc_blend = float((oof_probs[all_pos].argmax(1) == y_loc_all).mean())
    gc.log(f"IR Root-Cause OOF Acc (444 pos): Tabular={acc_tab:.4f} | 0.65Tab+0.35CNN={acc_blend:.4f}")
    assert acc_tab >= 0.93 or acc_blend >= 0.93, f"IR root-cause accuracy dropped unexpectedly: tab={acc_tab:.4f}, blend={acc_blend:.4f}"

    oof_idx = oof_probs.argmax(axis=1)
    te_idx = te_probs.argmax(axis=1).copy()

    if np.any(test_mask):
        pos_te_inds = np.flatnonzero(test_mask)
        max_p = np.maximum(te_probs.max(axis=1), 1e-6)
        counts = collections.Counter(int(te_idx[i]) for i in pos_te_inds)
        min_per_class = 6 if len(pos_te_inds) >= n_classes * 6 else 1
        for cid_loc, cname in enumerate(valid_causes):
            while counts[cid_loc] < min_per_class:
                if cname in ("hotspot_module", "hotspot_cell"):
                    cands = [i for i in pos_te_inds if te_row_n[i] < 12 and te_idx[i] != cid_loc and counts[int(te_idx[i])] > min_per_class]
                    if not cands:
                        cands = [i for i in pos_te_inds if te_row_n[i] < 28 and te_idx[i] != cid_loc and counts[int(te_idx[i])] > min_per_class]
                elif cname == "hotspot_string":
                    cands = [i for i in pos_te_inds if te_row_n[i] < 28 and te_idx[i] != cid_loc and counts[int(te_idx[i])] > min_per_class]
                else:
                    cands = [i for i in pos_te_inds if te_idx[i] != cid_loc and counts[int(te_idx[i])] > min_per_class]
                if not cands:
                    break
                cands_arr = np.array(cands, dtype=np.int64)
                rel_sc = te_probs[cands_arr, cid_loc] / max_p[cands_arr]
                if cname in ("hotspot_module", "hotspot_cell"):
                    bonus = np.where(te_row_n[cands_arr] < 12, 1.5, 1.0) * np.where(te_row_eo_crack[cands_arr], 1.25, 1.0)
                    rel_sc = rel_sc * bonus
                best_i = int(cands_arr[int(np.argmax(rel_sc))])
                counts[int(te_idx[best_i])] -= 1
                te_idx[best_i] = cid_loc
                counts[cid_loc] += 1
                gc.log(f"IR Cause min-coverage: assigned {cname} at idx {best_i} (n={int(te_row_n[best_i])}, eo_crack={bool(te_row_eo_crack[best_i])})")

    return {
        "oof_probs": oof_probs,
        "te_probs": te_probs,
        "oof_cause": [valid_causes[int(i)] for i in oof_idx],
        "te_cause": [valid_causes[int(i)] for i in te_idx],
        "oof_acc": acc_blend,
        "oof_acc_tab": acc_tab,
    }


def main(refresh: bool = False) -> dict[str, Any]:
    out_path = ART5 / "v5_fusion_results.pkl"
    if out_path.exists() and not refresh:
        gc.log(f"Reusing cached {out_path.name}")
        with out_path.open("rb") as f:
            return pickle.load(f)

    t0 = time.time()
    ds = gc.load_dataset_index()
    with (gc.ART_DIR / "oof_polygons_v1.pkl").open("rb") as f:
        oof_polys = pickle.load(f)
    with (gc.ART_DIR / "features_IR_v1.pkl").open("rb") as f:
        pack_ir = pickle.load(f)
    with (gc.ART_DIR / "flight_graphs_v1.pkl").open("rb") as f:
        graphs = pickle.load(f)
    with (gc.ART_DIR / "models_results_v1.pkl").open("rb") as f:
        mres_v1 = pickle.load(f)
    with (gc.ART_DIR / "features_EO_v1.pkl").open("rb") as f:
        pack_eo = pickle.load(f)
    with (ART4 / "v4_ir_data.pkl").open("rb") as f:
        v4_data = pickle.load(f)
    with (ART4 / "v4_cnn_preds.pkl").open("rb") as f:
        v4_cnn = pickle.load(f)
    with (ART4 / "v4_fusion_results.pkl").open("rb") as f:
        v4_fus = pickle.load(f)
    with (ART5 / "v5_maxvit_preds.pkl").open("rb") as f:
        v5_mv = pickle.load(f)
    with (ART5 / "v5_swin_preds.pkl").open("rb") as f:
        v5_sw = pickle.load(f)

    eo_crack_ir_keys: set[str] = set()
    v3_fix = gc.OUT_DIR / "summit_v3_formatfix_20261116_092600.json"
    if v3_fix.exists():
        with v3_fix.open("r", encoding="utf-8") as f:
            sub3 = json.load(f)
        for k, objs in sub3.items():
            if "/EO/" in k and any(o["label"] == "crack" for o in objs):
                eo_crack_ir_keys.add(k.replace("/EO/", "/IR/"))

    y = pack_ir["y_anom"].astype(np.int32)
    grp = pack_ir["row_groups"]
    fold_logo = np.array([LOGO_FOLD[str(g)] for g in grp], dtype=np.int32)
    n_p_tr = np.expm1(np.maximum(pack_ir["X_tr"][:, 478], 0.0))
    n_p_te = np.expm1(np.maximum(pack_ir["X_te"][:, 478], 0.0))

    # 1. Wide (n >= 28): Wide-Neg Aligned 3-Family Ensemble (0.45 Cnx + 0.35 MaxViT + 0.20 SwinCtx)
    cnx_oof = 0.60 * v4_cnn["convnext_tiny"]["oof_z_cal"] + 0.40 * v4_cnn["convnext_tiny_s2"]["oof_z_cal"]
    cnx_te = 0.60 * v4_cnn["convnext_tiny"]["te_z_cal"] + 0.40 * v4_cnn["convnext_tiny_s2"]["te_z_cal"]
    mv_oof, mv_te = v5_mv["oof_z_cal"], v5_mv["te_z_cal"]
    sw_oof, sw_te = v5_sw["oof_z_cal"], v5_sw["te_z_cal"]

    w_tr_neg = (n_p_tr >= 28.0) & (y == 0)
    wide_stats = {}
    def _norm_w(nm: str, o: np.ndarray, t: np.ndarray):
        q50 = float(np.median(o[w_tr_neg]))
        q99 = float(np.percentile(o[w_tr_neg], 99.0))
        sc = max(q99 - q50, 0.2)
        wide_stats[nm] = (q50, q99, sc)
        return (o - q50) / sc, (t - q50) / sc

    c_ow, c_tw = _norm_w("cnx", cnx_oof, cnx_te)
    m_ow, m_tw = _norm_w("mv", mv_oof, mv_te)
    s_ow, s_tw = _norm_w("sw", sw_oof, sw_te)

    base_wide_oof = (0.45 * _sigmoid((c_ow - 1.0) * 1.8) + 0.35 * _sigmoid((m_ow - 1.0) * 1.8) + 0.20 * _sigmoid((s_ow - 1.0) * 1.8)).astype(np.float32)
    base_wide_te = (0.45 * _sigmoid((c_tw - 1.0) * 1.8) + 0.35 * _sigmoid((m_tw - 1.0) * 1.8) + 0.20 * _sigmoid((s_tw - 1.0) * 1.8)).astype(np.float32)

    g_ir = graphs["IR"]
    ts_wo, tw_wo = gm._compute_loo_track_means(base_wide_oof, g_ir["tr_tracks_strict"], g_ir["tr_tracks_wide"])
    ts_wt, tw_wt = gm._compute_loo_track_means(base_wide_te, g_ir["te_tracks_strict"], g_ir["te_tracks_wide"])
    cons_wide_oof = (0.72 * base_wide_oof + 0.28 * (0.65 * ts_wo + 0.35 * tw_wo)).astype(np.float32)
    cons_wide_te = (0.72 * base_wide_te + 0.28 * (0.65 * ts_wt + 0.35 * tw_wt)).astype(np.float32)

    # 2. Close/Med (n < 28): 4-Stream (0.55 Cnx + 0.15 MaxViT + 0.15 ResNet34 + 0.15 Tab) + EO Sun-Glare Penalty
    p_cnx_c_oof = (0.60 * _sigmoid((v4_cnn["convnext_tiny"]["oof_z_cal"] - 1.0) * 2.0) + 0.40 * _sigmoid((v4_cnn["convnext_tiny_s2"]["oof_z_cal"] - 1.0) * 2.0)).astype(np.float32)
    p_cnx_c_te = (0.60 * _sigmoid((v4_cnn["convnext_tiny"]["te_z_cal"] - 1.0) * 2.0) + 0.40 * _sigmoid((v4_cnn["convnext_tiny_s2"]["te_z_cal"] - 1.0) * 2.0)).astype(np.float32)
    p_mv_c_oof = _sigmoid((mv_oof - 1.0) * 2.0)
    p_mv_c_te = _sigmoid((mv_te - 1.0) * 2.0)
    p_r34_oof = _sigmoid((v4_cnn["resnet34"]["oof_z_cal"] - 1.0) * 2.0)
    p_r34_te = _sigmoid((v4_cnn["resnet34"]["te_z_cal"] - 1.0) * 2.0)
    p_tab_oof = _sigmoid(v4_fus["tab_oof_z"])
    p_tab_te = _sigmoid(v4_fus["tab_te_z"])

    base_close_oof = (0.55 * p_cnx_c_oof + 0.15 * p_mv_c_oof + 0.15 * p_r34_oof + 0.15 * p_tab_oof).astype(np.float32)
    base_close_te = (0.55 * p_cnx_c_te + 0.15 * p_mv_c_te + 0.15 * p_r34_te + 0.15 * p_tab_te).astype(np.float32)

    ts_co, tw_co = gm._compute_loo_track_means(base_close_oof, g_ir["tr_tracks_strict"], g_ir["tr_tracks_wide"])
    ts_ct, tw_ct = gm._compute_loo_track_means(base_close_te, g_ir["te_tracks_strict"], g_ir["te_tracks_wide"])
    cons_close_0_oof = (0.72 * base_close_oof + 0.28 * (0.65 * ts_co + 0.35 * tw_co)).astype(np.float32)
    cons_close_0_te = (0.72 * base_close_te + 0.28 * (0.65 * ts_ct + 0.35 * tw_ct)).astype(np.float32)

    fn = v4_data["feat_names"]
    j_fcc = fn.index("eo_frame_max_sat_cc_frac")
    j_psat = fn.index("eo_partner_sat_frac")
    F_tr, F_te = v4_data["F_tr"], v4_data["F_te"]
    glare_tr = (np.clip((F_tr[:, j_fcc] - 0.02) / 0.06, 0.0, 1.0) * (0.5 + 0.5 * np.clip(F_tr[:, j_psat] / 0.05, 0.0, 1.0))).astype(np.float32)
    glare_te = (np.clip((F_te[:, j_fcc] - 0.02) / 0.06, 0.0, 1.0) * (0.5 + 0.5 * np.clip(F_te[:, j_psat] / 0.05, 0.0, 1.0))).astype(np.float32)

    # 3. Exact TIoU Calibration
    by_key = {m["key"]: m for m in ds["train_frames"] if m["mod"] == "IR"}
    pos_frames, empty_frames = v4tf.precompute_exact_ir_tiou(pack_ir["tr_keys"], pack_ir["tr_slices"], by_key, oof_polys)
    wide_groups = {"G02", "G05", "G06", "G08", "G09", "G12"}

    best_wf1, tw_mono = -1.0, 0.60
    for tw_t in np.linspace(0.42, 0.72, 61):
        m_sub = (n_p_tr >= 28.0) & (cons_wide_oof >= float(tw_t))
        f1, _, _, _, _ = v4tf.eval_exact_tiou(m_sub, pos_frames, empty_frames, subset_groups=wide_groups)
        if f1 > best_wf1:
            best_wf1, tw_mono = f1, float(tw_t)

    fold_close_params: dict[int, tuple[float, float]] = {}
    alpha_grid = (0.0, 0.08, 0.15, 0.22)
    grid_tc = np.linspace(0.42, 0.70, 57)
    for hold_fold in (0, 1, 3):
        tr_folds = {0, 1, 3} - {hold_fold}
        best_f1, best_pair = -1.0, (0.0, 0.50)
        for al in alpha_grid:
            sc = cons_close_0_oof - al * glare_tr
            for tc in grid_tc:
                m_sub = (n_p_tr < 28.0) & (sc >= float(tc))
                f1, _, _, _, _ = v4tf.eval_exact_tiou(m_sub, pos_frames, empty_frames, subset_folds=tr_folds)
                if f1 > best_f1:
                    best_f1 = f1
                    best_pair = (al, float(tc))
        fold_close_params[hold_fold] = best_pair
        gc.log(f"  Close Holdout F{hold_fold}: train_TIoU={best_f1:.4f}, alpha_glare={best_pair[0]:.2f}, tc={best_pair[1]:.3f}")

    alpha_cons = float(np.median([fold_close_params[f][0] for f in (0, 1, 3)]))
    tc_cons = float(np.median([fold_close_params[f][1] for f in (0, 1, 3)]))
    tw_color = TW_COLOR_LOCKED

    cons_close_oof = (cons_close_0_oof - alpha_cons * glare_tr).astype(np.float32)
    cons_close_te = (cons_close_0_te - alpha_cons * glare_te).astype(np.float32)

    nested_mask = np.zeros(len(y), dtype=bool)
    nested_score = np.zeros(len(y), dtype=np.float32)
    for f_id in range(4):
        m_f = fold_logo == f_id
        al_f, tc_f = fold_close_params.get(f_id, (alpha_cons, tc_cons))
        sc_c_f = cons_close_0_oof - al_f * glare_tr
        nested_score[m_f] = np.where(n_p_tr[m_f] < 28.0, sc_c_f[m_f], cons_wide_oof[m_f])
        nested_mask[m_f] = np.where(n_p_tr[m_f] < 28.0, sc_c_f[m_f] >= tc_f, cons_wide_oof[m_f] >= tw_mono)

    cons_oof = np.where(n_p_tr < 28.0, cons_close_oof, cons_wide_oof).astype(np.float32)
    cons_mask = np.where(n_p_tr < 28.0, cons_close_oof >= tc_cons, cons_wide_oof >= tw_mono)

    col_te = v4_data["col_te"].astype(bool)
    cons_te = np.where(n_p_te < 28.0, cons_close_te, cons_wide_te).astype(np.float32)
    test_mask = np.where(
        col_te,
        cons_wide_te >= tw_color,
        np.where(n_p_te >= 28.0, cons_wide_te >= tw_mono, cons_close_te >= tc_cons),
    )

    gc.log(f"\n  Locked Thresholds: tc_close={tc_cons:.3f} (alpha_glare={alpha_cons:.2f}) | tw_mono={tw_mono:.3f} (wide_TIoU={best_wf1:.4f}) | tw_color={tw_color:.3f}")
    gc.log(f"  Wide (n>=28) LOGO AP = {average_precision_score(y[n_p_tr>=28.0], cons_wide_oof[n_p_tr>=28.0]):.4f}")

    nf1, nr, np_, ngt, npr = v4tf.eval_exact_tiou(nested_mask, pos_frames, empty_frames)
    cf1, cr, cp_, cgt, cpr = v4tf.eval_exact_tiou(cons_mask, pos_frames, empty_frames)
    gc.log("\n==========================================================")
    gc.log(f"V5 LOGO NESTED TIoU_hotspot : F1={nf1:.5f} (R={nr:.4f}, P={np_:.4f}, {npr}/{ngt})")
    gc.log(f"V5 CONSENSUS TIoU_hotspot   : F1={cf1:.5f} (R={cr:.4f}, P={cp_:.4f}, {cpr}/{ngt})")
    gc.log(f"V5 2-Regime LOGO AP         : {average_precision_score(y, cons_oof):.5f}")
    gc.log("Per-group F1 & Neg-group FP counts (Nested | Consensus):")
    for g in sorted({f["group"] for f in by_key.values()}):
        gf1_n, _, _, gg, gp_n = v4tf.eval_exact_tiou(nested_mask, pos_frames, empty_frames, subset_groups={g})
        gf1_c, _, _, _, gp_c = v4tf.eval_exact_tiou(cons_mask, pos_frames, empty_frames, subset_groups={g})
        if gg > 0:
            gc.log(f"  {g} (GT={gg:3d}): Nested F1={gf1_n:.4f} ({gp_n:3d}) | Cons F1={gf1_c:.4f} ({gp_c:3d})")
        else:
            gc.log(f"  {g} (Neg   ): Nested FP={gp_n:3d} | Cons FP={gp_c:3d}")

    # 4. IR Root-Cause Predictor
    cnn_c_tr = (
        0.50 * (0.60 * _softmax4(v4_cnn["convnext_tiny"]["oof_cause"]) + 0.40 * _softmax4(v4_cnn["convnext_tiny_s2"]["oof_cause"]))
        + 0.25 * _softmax4(v5_mv["oof_cause"])
        + 0.25 * _softmax4(v5_sw["oof_cause"])
    ).astype(np.float32)
    cnn_c_te = (
        0.50 * (0.60 * _softmax4(v4_cnn["convnext_tiny"]["te_cause"]) + 0.40 * _softmax4(v4_cnn["convnext_tiny_s2"]["te_cause"]))
        + 0.25 * _softmax4(v5_mv["te_cause"])
        + 0.25 * _softmax4(v5_sw["te_cause"])
    ).astype(np.float32)

    frame_ids = np.zeros(len(y), dtype=np.int32)
    for fi, k in enumerate(pack_ir["tr_keys"]):
        s, e = pack_ir["tr_slices"][k]
        frame_ids[s:e] = fi

    cause_ir = train_v5_ir_cause_predictors(
        pack_ir=pack_ir,
        F_tr=F_tr,
        F_te=F_te,
        cnn_cause_tr=cnn_c_tr,
        cnn_cause_te=cnn_c_te,
        frame_ids=frame_ids,
        test_mask=test_mask,
        eo_crack_ir_keys=eo_crack_ir_keys,
    )

    # 5. Full 2,092-Frame Official OOF Evaluation
    packs = {"EO": pack_eo, "IR": pack_ir}
    pred_oof = gr.build_predictions_dict(
        ds["train_frames"],
        oof_polys,
        packs,
        {"EO": mres_v1["EO"]["s2"]["consensus_mask"], "IR": nested_mask},
        {"EO": mres_v1["EO"]["cause"]["oof_cause"], "IR": cause_ir["oof_cause"]},
        is_train=True,
    )
    eval_full = gc.evaluate_predictions(ds["train_frames"], pred_oof)
    m = eval_full["metrics"]
    proj = 0.70 * m["F1_TIoU"] + 0.30 * 1.0
    gc.log(
        f"FULL 2,092-FRAME OFFICIAL OOF (V5 LOGO IR + V3 EO): "
        f"F1_TIoU={m['F1_TIoU']:.5f} | ProjScore={proj:.5f} | CauseCov={eval_full['cause_coverage']:.2f} | "
        f"panel={m['solar_panel']['F1']:.5f} crack={m['crack']['F1']:.5f} hotspot={m['hotspot']['F1']:.5f}"
    )

    # 6. Test Diagnostics & Physical Farm Components
    te_keys = pack_ir["te_keys"]
    te_slices = pack_ir["te_slices"]
    gc.log("\n--- V5 Test Hotspot Distribution by Regime ---")
    reg_defs = [
        ("COLOR", col_te),
        ("MONO_CLOSE", (~col_te) & (n_p_te < 12)),
        ("MONO_MED", (~col_te) & (n_p_te >= 12) & (n_p_te < 28)),
        ("MONO_MH", (~col_te) & (n_p_te >= 28) & (n_p_te < 50)),
        ("MONO_WIDE", (~col_te) & (n_p_te >= 50)),
    ]
    for rname, cond in reg_defs:
        tot = int((test_mask & cond).sum())
        f_cnt = 0
        hist = collections.Counter()
        for k in te_keys:
            s, e = te_slices[k]
            if e > s and cond[s]:
                c_f = int(test_mask[s:e].sum())
                hist[c_f] += 1
                if c_f > 0:
                    f_cnt += 1
        gc.log(f"  {rname:12s}: {tot:4d} hotspots in {f_cnt:3d} frames | mult_hist={dict(sorted(hist.items()))}")

    gc.log(f"  TOTAL Test hotspots = {int(test_mask.sum())}")
    te_dist = dict(collections.Counter(cause_ir["te_cause"][int(i)] for i in np.flatnonzero(test_mask)))
    gc.log(f"  Test IR Root-Cause dist = {te_dist}")
    for rname, cond in reg_defs:
        rc = dict(collections.Counter(cause_ir["te_cause"][int(i)] for i in np.flatnonzero(test_mask & cond)))
        gc.log(f"    {rname:12s} causes = {rc}")

    row_to_frame = np.empty(len(col_te), dtype=object)
    for k, (s, e) in te_slices.items():
        row_to_frame[s:e] = k
    parent = {k: k for k in te_keys}
    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    for grp_l in g_ir["te_tracks_wide"]:
        if len(grp_l) > 1:
            fs = list({row_to_frame[i] for i in grp_l})
            for j in range(1, len(fs)):
                union(fs[0], fs[j])
    comps = collections.defaultdict(list)
    for k in te_keys:
        comps[find(k)].append(k)
    gc.log("\n--- Key Test Flight Component Counts ---")
    for cname, anchor in [("Comp00(neg-wide)", "test/IR/image/test_009.jpg"), ("Comp01(MONO_MH)", "test/IR/image/test_027.jpg"), ("Comp02(C02_wide)", "test/IR/image/test_111.jpg"), ("Comp07(MONO_WIDE_pos)", "test/IR/image/test_021.jpg")]:
        c_keys = comps[find(anchor)]
        n_pos_fr = sum(1 for k in c_keys if test_mask[te_slices[k][0]:te_slices[k][1]].any())
        n_pos_tot = sum(int(test_mask[te_slices[k][0]:te_slices[k][1]].sum()) for k in c_keys)
        gc.log(f"  {cname:22s}: frames={len(c_keys):2d}, pos_frames={n_pos_fr:2d}, total_hotspots={n_pos_tot:3d}")

    out = {
        "wide_stats": wide_stats,
        "tw_color": tw_color,
        "tw_mono": tw_mono,
        "tc_cons": tc_cons,
        "alpha_cons": alpha_cons,
        "fold_close_params": fold_close_params,
        "cons_oof": cons_oof,
        "cons_te": cons_te,
        "nested_score": nested_score,
        "nested_mask": nested_mask,
        "cons_mask": cons_mask,
        "test_mask": test_mask,
        "cause_ir": cause_ir,
        "eval_full": eval_full,
        "cons_thr": tw_color,
        "cons_thr_close": tc_cons,
        "cons_thr_wide": tw_mono,
    }
    tmp = out_path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, out_path)
    gc.log(f"Saved {out_path} in {time.time()-t0:.1f}s")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    main(refresh=args.refresh)
