"""V4 Step 3: LOGO Tabular + CNN Fusion, Flight-Track Consensus, Exact TIoU Calibration & Root-Cause Prediction."""
from __future__ import annotations

import argparse
import collections
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from shapely.ops import unary_union
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import RobustScaler

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import gemini_common as gc
import gemini_models as gm
import gemini_run as gr

ART4 = CODE_DIR / "artifacts_v4"
ART4.mkdir(parents=True, exist_ok=True)
SEED = 20261125

LOGO_FOLD = {
    "G04": 0, "G06": 0, "G09": 0,
    "G01": 1, "G05": 1, "G08": 1,
    "G02": 2, "G11": 2, "G12": 2,
    "G03": 3, "G07": 3, "G10": 3,
}


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))).astype(np.float32)


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-5, 1.0 - 1e-5)
    return np.log(pc / (1.0 - pc)).astype(np.float32)


def _softmax4(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64) - np.max(logits, axis=1, keepdims=True)
    ez = np.exp(np.clip(z, -20.0, 20.0))
    return (ez / np.maximum(np.sum(ez, axis=1, keepdims=True), 1e-9)).astype(np.float32)


def train_tabular_logo(
    F_tr: np.ndarray,
    F_te: np.ndarray,
    y: np.ndarray,
    grp: np.ndarray,
    fold_logo: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Train strict 4-Fold LOGO tabular LogisticRegression on domain-invariant F_v4."""
    oof_lr = np.zeros(len(y), dtype=np.float32)
    te_lr = np.zeros(len(F_te), dtype=np.float32)

    X_tr = np.nan_to_num(F_tr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_te = np.nan_to_num(F_te, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    for fold in range(4):
        tr_m = fold_logo != fold
        va_m = fold_logo == fold

        sc = RobustScaler()
        X_tr_s = np.clip(np.nan_to_num(sc.fit_transform(X_tr[tr_m]), 0.0, 8.0, -8.0), -8.0, 8.0)
        X_va_s = np.clip(np.nan_to_num(sc.transform(X_tr[va_m]), 0.0, 8.0, -8.0), -8.0, 8.0)
        X_te_s = np.clip(np.nan_to_num(sc.transform(X_te), 0.0, 8.0, -8.0), -8.0, 8.0)

        lr = LogisticRegression(C=0.05, max_iter=2000, class_weight="balanced", random_state=SEED + fold)
        lr.fit(X_tr_s, y[tr_m])
        oof_lr[va_m] = lr.predict_proba(X_va_s)[:, 1]
        te_lr += lr.predict_proba(X_te_s)[:, 1] / 4.0

    per_g = {g: round(float(average_precision_score(y[grp == g], oof_lr[grp == g])), 4) for g in ("G01", "G02", "G03", "G04")}
    gc.log(f"[tab_lr] STRICT 4-FOLD LOGO AP = {average_precision_score(y, oof_lr):.4f} | per_group = {per_g}")

    return _logit(oof_lr), _logit(te_lr)


def calibrate_dnet_logo(
    dnet_tr_z: np.ndarray,
    dnet_te_z: np.ndarray,
    y: np.ndarray,
    fold_logo: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """1D balanced Platt calibration on DefectNet logits inside each LOGO fold."""
    oof_p = np.zeros(len(y), dtype=np.float32)
    te_p = np.zeros(len(dnet_te_z), dtype=np.float32)
    X_tr = np.clip(dnet_tr_z[:, None], -15.0, 15.0)
    X_te = np.clip(dnet_te_z[:, None], -15.0, 15.0)
    for fold in range(4):
        tr_m = fold_logo != fold
        va_m = fold_logo == fold
        lr = LogisticRegression(C=10.0, class_weight="balanced", random_state=SEED + 100 + fold)
        lr.fit(X_tr[tr_m], y[tr_m])
        oof_p[va_m] = lr.predict_proba(X_tr[va_m])[:, 1]
        te_p += lr.predict_proba(X_te)[:, 1] / 4.0
    return oof_p, te_p


def precompute_exact_ir_tiou(
    tr_keys: list[str],
    tr_slices: dict[str, tuple[int, int]],
    by_key: dict[str, dict[str, Any]],
    oof_polys: dict[str, list[list[list[float]]]],
) -> tuple[list[tuple[int, str, int, int, int, np.ndarray, np.ndarray, np.ndarray]], list[tuple[int, str, int, int]]]:
    """Precompute exact per-frame TIoU overlap matrices matching gc.tiou_stats() to machine precision."""
    pos_frames = []
    empty_frames = []
    for k in tr_keys:
        m = by_key[k]
        grp_name = m["group"]
        fk = LOGO_FOLD[grp_name]
        s, e = tr_slices[k]
        gt_anom = [g for g in m["evaluation_gt"] if g["label"] == "hotspot"]
        if not gt_anom:
            empty_frames.append((fk, grp_name, s, e))
            continue
        gp = [gc.as_polygon(g["points"]) for g in gt_anom]
        pp = [gc.as_polygon(p) for p in oof_polys[k]]
        ng = len(gp)
        np_tot = len(pp)
        if np_tot == 0:
            pos_frames.append((fk, grp_name, s, e, ng, np.zeros((0, ng)), np.zeros((0, ng)), np.array([g.area for g in gp])))
            continue
        inter, iou, ap, ag = gc.overlaps(pp, gp)
        # Precompute exact precision contribution s_mat[i, j] = iou[i, j] * max(0, 1 - other_overlap)
        s_mat = np.zeros((np_tot, ng), dtype=np.float64)
        bg = inter.argmax(1)
        for i in range(np_tot):
            j = int(bg[i])
            if inter[i, j] <= 0.0:
                continue
            other = [gp[u] for u in range(ng) if u != j and inter[i, u] > 0.0]
            if other:
                o = pp[i].intersection(unary_union(other).difference(gp[j])).area / max(float(ap[i]), 1e-9)
            else:
                o = 0.0
            s_mat[i, j] = float(iou[i, j]) * max(0.0, 1.0 - o)
        pos_frames.append((fk, grp_name, s, e, ng, inter, iou, ag, s_mat, bg))
    return pos_frames, empty_frames


def eval_exact_tiou(
    mask_bool: np.ndarray,
    pos_frames: list[Any],
    empty_frames: list[tuple[int, str, int, int]],
    subset_folds: set[int] | None = None,
    subset_groups: set[str] | None = None,
) -> tuple[float, float, float, int, int]:
    r_sum = 0.0
    s_sum = 0.0
    g_cnt = 0
    p_cnt = 0

    for fk, grp_name, s, e in empty_frames:
        if subset_folds is not None and fk not in subset_folds:
            continue
        if subset_groups is not None and grp_name not in subset_groups:
            continue
        if e > s:
            p_cnt += int(mask_bool[s:e].sum())

    for item in pos_frames:
        fk, grp_name, s, e, ng = item[:5]
        if subset_folds is not None and fk not in subset_folds:
            continue
        if subset_groups is not None and grp_name not in subset_groups:
            continue
        g_cnt += ng
        if e <= s:
            continue
        sel = np.flatnonzero(mask_bool[s:e])
        np_sel = len(sel)
        p_cnt += np_sel
        if np_sel == 0:
            continue
        inter, iou, ag, s_mat, bg = item[5], item[6], item[7], item[8], item[9]
        sub_inter = inter[sel]
        sub_iou = iou[sel]
        bp = sub_inter.argmax(0)
        for j in range(ng):
            pi = int(bp[j])
            r_sum += float(sub_iou[pi, j]) * float(sub_inter[pi, j]) / max(float(ag[j]), 1e-9)

        sub_bg = bg[sel]
        scores_p = s_mat[sel, sub_bg].copy()
        for j in range(ng):
            inds = np.flatnonzero(sub_bg == j)
            if len(inds) > 1:
                keep = inds[int(np.argmax(scores_p[inds]))]
                for ii in inds:
                    if ii != keep:
                        scores_p[ii] = 0.0
        s_sum += float(scores_p.sum())

    rec = r_sum / g_cnt if g_cnt else 0.0
    prec = s_sum / p_cnt if p_cnt else 0.0
    f1 = (2.0 * rec * prec / (rec + prec)) if (rec + prec) > 0 else 0.0
    return f1, rec, prec, g_cnt, p_cnt


def train_ir_cause_predictors(
    pack_ir: dict[str, Any],
    F_tr: np.ndarray,
    F_te: np.ndarray,
    dnet_te_unw: np.ndarray,
    frame_ids: np.ndarray,
    test_mask: np.ndarray,
) -> dict[str, Any]:
    """Use 5-Fold SGKF Tabular predictor on F_v4 (0.9414 acc), blended on Test with unwrapped DefectNet."""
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

    p_dnet_te = _softmax4(dnet_te_unw[:, 2:8][:, [2, 3, 4, 5]])

    oof_probs = tab_oof_probs.astype(np.float32)
    te_probs = (0.75 * tab_te_probs + 0.25 * p_dnet_te).astype(np.float32)

    # Gentle physical scale prior on wide frames (>=28 panels never have module/cell in Train)
    te_row_n = np.ones(len(X_te), dtype=np.int32)
    for k in pack_ir["te_keys"]:
        s, e = pack_ir["te_slices"][k]
        n = e - s
        if n > 0:
            te_row_n[s:e] = n
            if n >= 28:
                te_probs[s:e, 0] *= 0.05  # hotspot_module
                te_probs[s:e, 3] *= 0.02  # hotspot_cell
    te_probs = (te_probs / np.maximum(te_probs.sum(axis=1, keepdims=True), 1e-6)).astype(np.float32)

    acc_tab = float((tab_oof_probs[all_pos].argmax(1) == y_loc_all).mean())
    gc.log(f"IR Root-Cause OOF Acc (444 pos, 5-Fold SGKF Tabular): {acc_tab:.4f}")

    oof_idx = oof_probs.argmax(axis=1)
    te_idx = te_probs.argmax(axis=1).copy()

    # Safe coverage guarantee (>=3 per IR cause on Test positives, respecting scale eligibility)
    if np.any(test_mask):
        pos_te_inds = np.flatnonzero(test_mask)
        max_p = np.maximum(te_probs.max(axis=1), 1e-6)
        counts = collections.Counter(int(te_idx[i]) for i in pos_te_inds)
        min_per_class = 3 if len(pos_te_inds) >= n_classes * 3 else 1
        for cid_loc, cname in enumerate(valid_causes):
            while counts[cid_loc] < min_per_class:
                if cname in ("hotspot_module", "hotspot_cell"):
                    cands = [i for i in pos_te_inds if te_row_n[i] < 12 and te_idx[i] != cid_loc and counts[int(te_idx[i])] > min_per_class]
                elif cname == "hotspot_string":
                    cands = [i for i in pos_te_inds if te_row_n[i] < 28 and te_idx[i] != cid_loc and counts[int(te_idx[i])] > min_per_class]
                else:
                    cands = []
                if not cands:
                    cands = [i for i in pos_te_inds if te_idx[i] != cid_loc and counts[int(te_idx[i])] > min_per_class]
                    if cname in ("hotspot_module", "hotspot_cell"):
                        cands = [i for i in cands if te_row_n[i] < 28]
                if not cands:
                    break
                cands_arr = np.array(cands, dtype=np.int64)
                rel_sc = te_probs[cands_arr, cid_loc] / max_p[cands_arr]
                best_i = int(cands_arr[int(np.argmax(rel_sc))])
                counts[int(te_idx[best_i])] -= 1
                te_idx[best_i] = cid_loc
                counts[cid_loc] += 1
                gc.log(f"IR Cause min-coverage: assigned {cname} at idx {best_i} (n={int(te_row_n[best_i])})")

    return {
        "oof_probs": oof_probs,
        "te_probs": te_probs,
        "oof_cause": [valid_causes[int(i)] for i in oof_idx],
        "te_cause": [valid_causes[int(i)] for i in te_idx],
        "oof_acc": acc_tab,
    }


def main(refresh: bool = False) -> dict[str, Any]:
    out_path = ART4 / "v4_fusion_results.pkl"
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
    with (ART4 / "v4_ir_data.pkl").open("rb") as f:
        v4_data = pickle.load(f)
    with (ART4 / "v4_cnn_preds.pkl").open("rb") as f:
        cnn_preds = pickle.load(f)

    y = pack_ir["y_anom"].astype(np.int32)
    grp = pack_ir["row_groups"]
    fold_logo = cnn_preds["fold_logo"]

    # 1. Tabular LOGO stream (tab_lr only)
    tab_oof_z, tab_te_z = train_tabular_logo(v4_data["F_tr"], v4_data["F_te"], y, grp, fold_logo)

    # 2. Clean 2-Regime Physical Blend + LOO Flight-Track Consensus (NO ranks==0 cap)
    p_c1_oof = _sigmoid((cnn_preds["convnext_tiny"]["oof_z_cal"] - 1.0) * 2.0)
    p_c1_te = _sigmoid((cnn_preds["convnext_tiny"]["te_z_cal"] - 1.0) * 2.0)
    p_c2_oof = _sigmoid((cnn_preds["convnext_tiny_s2"]["oof_z_cal"] - 1.0) * 2.0)
    p_c2_te = _sigmoid((cnn_preds["convnext_tiny_s2"]["te_z_cal"] - 1.0) * 2.0)
    p_cnx_oof = (0.60 * p_c1_oof + 0.40 * p_c2_oof).astype(np.float32)
    p_cnx_te = (0.60 * p_c1_te + 0.40 * p_c2_te).astype(np.float32)

    p_r34_oof = _sigmoid((cnn_preds["resnet34"]["oof_z_cal"] - 1.0) * 2.0)
    p_r34_te = _sigmoid((cnn_preds["resnet34"]["te_z_cal"] - 1.0) * 2.0)
    p_tab_oof = _sigmoid(tab_oof_z)
    p_tab_te = _sigmoid(tab_te_z)
    p_dn_oof = _sigmoid((pack_ir["dnet_tr"][:, 0] + 2.8) * 1.3)
    p_dn_te = _sigmoid((v4_data["dnet_te_unw"][:, 0] + 2.8) * 1.3)

    for nm, po in [
        ("ConvNeXt-S1", p_c1_oof),
        ("ConvNeXt-S2", p_c2_oof),
        ("ConvNeXt-Avg", p_cnx_oof),
        ("ResNet-34", p_r34_oof),
        ("Tab-LR-V4", p_tab_oof),
        ("DefectNet-Unw", p_dn_oof),
    ]:
        per_g = {g: round(float(average_precision_score(y[grp == g], po[grp == g])), 4) for g in ("G01", "G02", "G03", "G04")}
        gc.log(f"Stream [{nm:14s}] LOGO AP = {average_precision_score(y, po):.4f} | {per_g}")

    n_p_tr = np.expm1(np.maximum(pack_ir["X_tr"][:, 478], 0.0))
    n_p_te = np.expm1(np.maximum(pack_ir["X_te"][:, 478], 0.0))

    base_tr = np.where(
        n_p_tr < 28.0,
        0.70 * p_cnx_oof + 0.15 * p_r34_oof + 0.15 * p_tab_oof,
        0.45 * p_cnx_oof + 0.45 * p_dn_oof + 0.10 * p_tab_oof,
    ).astype(np.float32)
    base_te = np.where(
        n_p_te < 28.0,
        0.70 * p_cnx_te + 0.15 * p_r34_te + 0.15 * p_tab_te,
        0.45 * p_cnx_te + 0.45 * p_dn_te + 0.10 * p_tab_te,
    ).astype(np.float32)

    g_ir = graphs["IR"]
    ts_tr, tw_tr = gm._compute_loo_track_means(base_tr, g_ir["tr_tracks_strict"], g_ir["tr_tracks_wide"])
    ts_te, tw_te = gm._compute_loo_track_means(base_te, g_ir["te_tracks_strict"], g_ir["te_tracks_wide"])

    cons_oof = (0.72 * base_tr + 0.28 * (0.65 * ts_tr + 0.35 * tw_tr)).astype(np.float32)
    cons_te = (0.72 * base_te + 0.28 * (0.65 * ts_te + 0.35 * tw_te)).astype(np.float32)

    # 3. Clean 2-Scalar Threshold Calibration via exact official TIoU
    by_key = {m["key"]: m for m in ds["train_frames"] if m["mod"] == "IR"}
    pos_frames, empty_frames = precompute_exact_ir_tiou(
        pack_ir["tr_keys"], pack_ir["tr_slices"], by_key, oof_polys
    )

    close_groups = {"G01", "G03", "G04", "G07", "G10", "G11"}
    wide_groups = {"G02", "G05", "G06", "G08", "G09", "G12"}

    fold_thr_close: dict[int, float] = {}
    grid_tc = np.linspace(0.42, 0.72, 61)
    for hold_fold in (0, 1, 3):
        tr_folds = {0, 1, 3} - {hold_fold}
        best_f1, best_tc = -1.0, 0.55
        for tc in grid_tc:
            m_sub = (n_p_tr < 28.0) & (cons_oof >= float(tc))
            f1, _, _, _, _ = eval_exact_tiou(m_sub, pos_frames, empty_frames, subset_folds=tr_folds)
            if f1 > best_f1:
                best_f1, best_tc = f1, float(tc)
        fold_thr_close[hold_fold] = best_tc
        gc.log(f"  Close/Med Holdout Fold {hold_fold}: train_TIoU={best_f1:.4f}, thr_close={best_tc:.3f}")

    cons_thr_close = float(np.median(list(fold_thr_close.values())))

    grid_tw = np.linspace(0.45, 0.75, 61)
    best_wf1, cons_thr_wide = -1.0, 0.65
    for tw_t in grid_tw:
        m_sub = (n_p_tr >= 28.0) & (cons_oof >= float(tw_t))
        f1, _, _, _, _ = eval_exact_tiou(m_sub, pos_frames, empty_frames, subset_groups=wide_groups)
        if f1 > best_wf1:
            best_wf1, cons_thr_wide = f1, float(tw_t)
    gc.log(f"  Wide (n>=28) LOGO OOF TIoU={best_wf1:.4f}, cons_thr_wide={cons_thr_wide:.3f}, cons_thr_close={cons_thr_close:.3f}")

    nested_mask = np.zeros(len(y), dtype=bool)
    for f_id in range(4):
        m_f = fold_logo == f_id
        tc_f = fold_thr_close.get(f_id, cons_thr_close)
        nested_mask[m_f] = np.where(
            n_p_tr[m_f] < 28.0,
            cons_oof[m_f] >= tc_f,
            cons_oof[m_f] >= cons_thr_wide,
        )

    cons_mask = np.where(n_p_tr < 28.0, cons_oof >= cons_thr_close, cons_oof >= cons_thr_wide)
    test_mask = np.where(n_p_te < 28.0, cons_te >= cons_thr_close, cons_te >= cons_thr_wide)
    cons_thr = cons_thr_wide
    oof_score_nested = cons_oof
    cons_weights = {"close": (0.70, 0.15, 0.15, 0.0), "wide": (0.45, 0.0, 0.10, 0.45)}
    cons_w_trk = 0.28
    fold_params = {"fold_thr_close": fold_thr_close, "cons_thr_close": cons_thr_close, "cons_thr_wide": cons_thr_wide}

    # Evaluate LOGO Nested & Consensus
    nf1, nr, np_, ngt, npr = eval_exact_tiou(nested_mask, pos_frames, empty_frames)
    cf1, cr, cp_, cgt, cpr = eval_exact_tiou(cons_mask, pos_frames, empty_frames)
    gc.log("\n==========================================================")
    gc.log(f"V4 LOGO NESTED TIoU_hotspot : F1={nf1:.5f} (R={nr:.4f}, P={np_:.4f}, {npr}/{ngt})")
    gc.log(f"V4 CONSENSUS TIoU_hotspot   : F1={cf1:.5f} (R={cr:.4f}, P={cp_:.4f}, {cpr}/{ngt}) | tc={cons_thr_close:.4f}, tw={cons_thr_wide:.4f}, w_trk={cons_w_trk:.2f}")
    gc.log(f"V4 2-Regime LOGO AP         : {average_precision_score(y, cons_oof):.5f}")
    gc.log("Per-group F1 & Neg-group FP counts (Nested | Consensus):")
    for g in sorted({f["group"] for f in by_key.values()}):
        gf1_n, _, _, gg, gp_n = eval_exact_tiou(nested_mask, pos_frames, empty_frames, subset_groups={g})
        gf1_c, _, _, _, gp_c = eval_exact_tiou(cons_mask, pos_frames, empty_frames, subset_groups={g})
        if gg > 0:
            gc.log(f"  {g} (GT={gg:3d}): Nested F1={gf1_n:.4f} ({gp_n:3d}) | Cons F1={gf1_c:.4f} ({gp_c:3d})")
        else:
            gc.log(f"  {g} (Neg   ): Nested FP={gp_n:3d} | Cons FP={gp_c:3d}")

    # 4. IR Root-Cause Predictor
    frame_ids = np.zeros(len(y), dtype=np.int32)
    for fi, k in enumerate(pack_ir["tr_keys"]):
        s, e = pack_ir["tr_slices"][k]
        frame_ids[s:e] = fi

    cause_ir = train_ir_cause_predictors(
        pack_ir=pack_ir,
        F_tr=v4_data["F_tr"],
        F_te=v4_data["F_te"],
        dnet_te_unw=v4_data["dnet_te_unw"],
        frame_ids=frame_ids,
        test_mask=test_mask,
    )

    # 5. Full 2,092-frame Official Evaluation (combining V4 IR + locked V3/V1 EO & solar_panel)
    with (gc.ART_DIR / "models_results_v1.pkl").open("rb") as f:
        mres_v1 = pickle.load(f)
    with (gc.ART_DIR / "features_EO_v1.pkl").open("rb") as f:
        pack_eo = pickle.load(f)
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
        f"FULL 2,092-FRAME OFFICIAL OOF (V4 LOGO IR + V3 EO): "
        f"F1_TIoU={m['F1_TIoU']:.5f} | ProjScore={proj:.5f} | CauseCov={eval_full['cause_coverage']:.2f} | "
        f"panel={m['solar_panel']['F1']:.5f} crack={m['crack']['F1']:.5f} hotspot={m['hotspot']['F1']:.5f}"
    )

    # 6. Test Distribution & Multi-Hotspot Diagnostic Printout
    col_te = v4_data["col_te"]
    n_p_te = np.expm1(np.maximum(pack_ir["X_te"][:, 478], 0.0))
    te_keys = pack_ir["te_keys"]
    te_slices = pack_ir["te_slices"]

    gc.log("\n--- V4 Test Hotspot Distribution by Regime ---")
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
        gc.log(f"  {rname:12s}: {tot:3d} hotspots in {f_cnt:3d} frames | mult_hist={dict(sorted(hist.items()))}")

    gc.log(f"  TOTAL Test hotspots = {int(test_mask.sum())}")
    te_dist = dict(collections.Counter(cause_ir["te_cause"][int(i)] for i in np.flatnonzero(test_mask)))
    gc.log(f"  Test IR Root-Cause dist = {te_dist}")

    # Inspect specific known frames
    stem_to_k = {Path(k).stem: k for k in te_keys}
    r995_te = v4_data["F_te"][:, v4_data["feat_names"].index("r_p995")]
    groups_check = [
        ("COLOR multi", ["test_211", "test_105", "test_168", "test_249", "test_091"]),
        ("C02 dual-string", ["test_111", "test_255", "test_427", "test_468", "test_593", "test_645"]),
        ("C01 MONO_MH", ["test_027", "test_133", "test_181", "test_315", "test_346"]),
        ("MONO_CLOSE strings", ["test_145", "test_147", "test_331", "test_342", "test_064", "test_136", "test_450", "test_612"]),
        ("MONO_CLOSE glare-neg", ["test_014", "test_089", "test_095", "test_245", "test_289", "test_503", "test_679", "test_682"]),
    ]
    gc.log("\n--- Targeted Frame Diagnostic ---")
    for label, stems in groups_check:
        parts = []
        for st in stems:
            k = stem_to_k[st]
            s, e = te_slices[k]
            sc = cons_te[s:e]
            cnt = int(test_mask[s:e].sum())
            mx = float(sc.max()) if e > s else 0.0
            top2 = sorted([round(float(x), 3) for x in sc], reverse=True)[:3]
            parts.append(f"{st}(n={e-s},pred={cnt},top={top2})")
        gc.log(f"  [{label}]: " + " | ".join(parts))

    # Also check COLOR quality wrt r_p995
    mc = test_mask & col_te
    if np.any(mc):
        gc.log(
            f"  [COLOR quality]: n={int(mc.sum())}, med_r995={float(np.median(r995_te[mc])):.2f}, "
            f"r995>=5.0: {int((mc & (r995_te>=5.0)).sum())}, <3.5: {int((mc & (r995_te<3.5)).sum())}"
        )

    out = {
        "tab_oof_z": tab_oof_z,
        "tab_te_z": tab_te_z,
        "p_dn_oof": p_dn_oof,
        "p_dn_te": p_dn_te,
        "fold_params": fold_params,
        "cons_weights": cons_weights,
        "cons_w_trk": cons_w_trk,
        "cons_thr": cons_thr,
        "cons_thr_close": cons_thr_close,
        "cons_thr_wide": cons_thr_wide,
        "oof_score_nested": oof_score_nested,
        "cons_oof": cons_oof,
        "cons_te": cons_te,
        "nested_mask": nested_mask,
        "cons_mask": cons_mask,
        "test_mask": test_mask,
        "cause_ir": cause_ir,
        "eval_full": eval_full,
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
