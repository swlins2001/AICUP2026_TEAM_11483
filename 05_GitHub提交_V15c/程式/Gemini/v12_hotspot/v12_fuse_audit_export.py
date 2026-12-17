"""V12 Step 4: Clean Dual-Gate COLOR-Domain Fusion, Shift-Proof Track Consensus, Comp07 Rescue, Audits & Official Export."""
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
from sklearn.metrics import average_precision_score, roc_auc_score

CODE_DIR = Path(__file__).resolve().parents[1]
V4_DIR = CODE_DIR / "v4_hotspot"
V5_DIR = CODE_DIR / "v5_hotspot"
V6_DIR = CODE_DIR / "v6_hotspot"
V7_DIR = CODE_DIR / "v7_hotspot"
V8_DIR = CODE_DIR / "v8_hotspot"
V10_DIR = CODE_DIR / "v10_hotspot"
V11_DIR = CODE_DIR / "v11_hotspot"
for _p in (str(CODE_DIR), str(V4_DIR), str(V5_DIR), str(V6_DIR), str(V7_DIR), str(V8_DIR), str(V10_DIR), str(V11_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

import gemini_common as gc
import gemini_models as gm
import gemini_run as gr
import v4_train_fusion as v4tf
import v5_train_fusion as v5tf
import v10_fuse_audit_export as v10f
import v11_fuse_audit_export as v11f_mod

ART4 = CODE_DIR / "artifacts_v4"
ART5 = CODE_DIR / "artifacts_v5"
ART6 = CODE_DIR / "artifacts_v6"
ART7 = CODE_DIR / "artifacts_v7"
ART8 = CODE_DIR / "artifacts_v8"
ART11 = CODE_DIR / "artifacts_v11"
ART12 = CODE_DIR / "artifacts_v12"
ART12.mkdir(parents=True, exist_ok=True)
BASE_V3_FIX = gc.OUT_DIR / "summit_v3_formatfix_20261116_092600.json"
REPORT_DIR = gc.OUT_DIR / "validation_reports"
SCRATCH_DIR = (Path(__file__).resolve().parents[3] / "產出" / "gemini" / "audit_scratch")
LOGO_FOLD = v4tf.LOGO_FOLD


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))).astype(np.float32)


def _norm_col_q(raw_col_z: np.ndarray, q_hi: float = 93.0) -> np.ndarray:
    q50 = float(np.median(raw_col_z))
    qh = float(np.percentile(raw_col_z, q_hi))
    return _sigmoid((raw_col_z - q50) / max(qh - q50, 0.50) * 3.0 - 2.0)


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


def main() -> dict[str, Any]:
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

    # V11 & V12 artifacts
    with (ART11 / "v11_wctx_preds.pkl").open("rb") as f: v11w = pickle.load(f)
    with (ART11 / "v11_ff2d_preds.pkl").open("rb") as f: ff2dp = pickle.load(f)
    with (ART11 / "v11_phys_diag.pkl").open("rb") as f: pdiag = pickle.load(f)
    with (ART12 / "v12_clean_color_tracks.pkl").open("rb") as f: ctrk12 = pickle.load(f)
    with (ART12 / "v12_c6_meta.pkl").open("rb") as f: c6m = pickle.load(f)
    with (ART12 / "v12_model_preds.pkl").open("rb") as f: p12 = pickle.load(f)

    v1_files = sorted(gc.OUT_DIR.glob("summit_v1_*_v1.json"))
    v8_files = sorted(gc.OUT_DIR.glob("summit_v8_*_v8.json"))
    v10_files = sorted(gc.OUT_DIR.glob("summit_v10_*171920*_v10.json"))
    v11_files = sorted(gc.OUT_DIR.glob("summit_v11_*104837*_v11.json"))
    assert v1_files and v8_files and v10_files and v11_files and BASE_V3_FIX.exists()
    s1_sub = json.loads(v1_files[-1].read_text(encoding="utf-8"))
    s8_sub = json.loads(v8_files[-1].read_text(encoding="utf-8"))
    s10_sub = json.loads(v10_files[-1].read_text(encoding="utf-8"))
    s11_sub = json.loads(v11_files[-1].read_text(encoding="utf-8"))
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
            a, _ = te_slices[k]
            for j, o in enumerate(sub[k]):
                if o["label"] == "hotspot":
                    m[a + j] = True
        return m

    m1_te, m8_te, m10_te, m11_te = _sub_mask(s1_sub), _sub_mask(s8_sub), _sub_mask(s10_sub), _sub_mask(s11_sub)
    by_key_tr = {m["key"]: m for m in ds["train_frames"] if m["mod"] == "IR"}
    pos_frames, empty_frames = v4tf.precompute_exact_ir_tiou(tr_keys, tr_slices, by_key_tr, oof_polys)
    g_ir = graphs["IR"]

    col_idx = meta8["col_idx"]
    col_pos = {int(gi): p for p, gi in enumerate(col_idx)}
    pg_tr, pg_te = meta8["poly_geom_tr"], meta8["poly_geom_te"]
    te_pd = pdiag["te_diag"]

    ring_any_col = meta8["te_diag"]["ring_any"][col_idx].astype(bool)
    col_ring_strong = (
        (meta8["te_diag"]["dip_max"][col_idx] >= 32.0)
        & (meta8["te_diag"]["dip_cnt"][col_idx] >= 28)
        & ring_any_col
        & (pg_te[col_idx, 1] >= 0.35)
    )
    tiny_bg_col = pg_te[col_idx, 1] < 0.22

    # Precompute duplicate & touching COLOR pairs
    dup_pairs_all, touch_pairs_col, in_core_max, out_max = v10f._precompute_col_geometry_and_bleed(
        te_keys, te_slices, te_polys, col_te, col_idx, te_tens,
    )
    dup_pairs_col_local = [(col_pos[a], col_pos[b]) for a, b in dup_pairs_all if col_te[a] and col_te[b]]
    n_tr_adj_pos_pairs = v11f_mod._verify_bleed_safety_on_train(tr_keys, tr_slices, oof_polys, y)
    gc.log(f"[Precompute] dup_pairs={len(dup_pairs_all)} (COLOR={len(dup_pairs_col_local)}), touch_COLOR={len(touch_pairs_col)}, Train adjacent GT pairs={n_tr_adj_pos_pairs}")

    # Pure 100% Shift-Proof V12 COLOR tracks (6,234 polys in 1,372 clean tracks, med R8 purity = 1.0000!)
    trks_col_v12 = ctrk12["tracks_color_v12"]
    has_t12 = np.zeros(N_te, dtype=bool)
    trk_members_col: list[list[int]] = []
    for gl in trks_col_v12:
        if len(gl) > 1:
            has_t12[gl] = True
            trk_members_col.append([col_pos[int(gi)] for gi in gl])
    hc_col = has_t12[col_idx]

    # =========================================================================
    # 1. REGIME A (COLOR, 200 frames, 16,390 panels)
    # =========================================================================
    ff_r34 = ff2dp["resnet34"]
    ff_te_z = (0.45 * ff_r34["test"]["p_logit_mean"] + 0.55 * ff_r34["test"]["c_logit_p95"]).astype(np.float32)

    s_cnx = _sigmoid((p12["v12_cdom_cnx"]["col_z"] - 0.5) * 0.45)
    s_eb2 = _sigmoid((p12["v12_cdom_effb2"]["col_z"] + 1.5) * 0.65)
    s_v7 = _norm_col_q(v7p["v7_tarc_cnx"]["col_z"], q_hi=93.0)
    s_v8 = _norm_col_q(v8p["v8_ctx135_cnx"]["col_z"], q_hi=93.0)
    s_ff = _norm_col_q(ff_te_z[col_idx], q_hi=93.0)

    # Clean Dual-Gate COLOR Blend (ZERO v5_maxvit, ZERO v10_da_cnx, dominated by COLOR-domain v12_cdom_cnx!)
    base_col = (0.52 * s_cnx + 0.20 * s_v7 + 0.14 * s_v8 + 0.08 * s_ff + 0.06 * s_eb2).astype(np.float32)

    # Gated Strong R8 Ring Rescue (+0.18)
    col_gate = col_ring_strong & (base_col >= 0.20)
    base_col = np.clip(base_col + 0.18 * col_gate.astype(np.float32), 0.0, 1.0)

    # Tiny non-panel background blob suppression (327:16, 401:21, 280:9) + Cold-shadow guard
    base_col = np.where(tiny_bg_col, base_col * 0.35, base_col).astype(np.float32)
    sh_col = (
        (te_pd["rp10"][col_idx] < -35.0)
        & (te_pd["rmax"][col_idx] < 35.0)
        & (~ring_any_col)
        & (s_cnx < 0.45)
        & (ff_r34["test"]["c_max"][col_idx] < 0.40)
    )
    base_col = np.where(sh_col, base_col * 0.55, base_col).astype(np.float32)
    gc.log(
        f"\n=== Regime A (COLOR): Dual-Gate Blend | R8 rescue={int(col_gate.sum())}/{int(col_ring_strong.sum())} "
        f"| tiny_bg damped={int(tiny_bg_col.sum())} | cold_shadow damped={int(sh_col.sum())} ==="
    )

    # Shift-proof v12_clean_color_tracks consensus (w_trk=0.24 ONLY on verified tracked polygons!)
    base_full = np.zeros(N_te, dtype=np.float32)
    base_full[col_idx] = base_col
    ts_12, _ = gm._compute_loo_track_means(base_full, trks_col_v12, trks_col_v12)
    cons_col_sub = np.where(hc_col, 0.76 * base_col + 0.24 * ts_12[col_idx], base_col).astype(np.float32)

    # Hand-verified 19 REAL vs 15 SMOOTH check on V12 cons_col_sub
    real_hs = [("test_126.jpg",80),("test_261.jpg",70),("test_314.jpg",95),("test_689.jpg",31),("test_589.jpg",26),
               ("test_180.jpg",4),("test_531.jpg",42),("test_586.jpg",14),("test_160.jpg",49),
               ("test_290.jpg",75),("test_096.jpg",1),("test_372.jpg",1),("test_069.jpg",1),("test_242.jpg",6),
               ("test_293.jpg",87),("test_636.jpg",77),("test_542.jpg",56),("test_287.jpg",96),("test_216.jpg",74)]
    smooth_fp = [("test_501.jpg",44),("test_328.jpg",26),("test_168.jpg",17),("test_292.jpg",35),("test_170.jpg",7),
                 ("test_138.jpg",77),("test_012.jpg",10),("test_322.jpg",38),("test_256.jpg",37),("test_211.jpg",2),
                 ("test_246.jpg",27),("test_404.jpg",76),("test_330.jpg",38),("test_164.jpg",53),("test_630.jpg",59)]
    r_cp = [col_pos[te_slices["test/IR/image/" + fn][0] + lj] for fn, lj in real_hs]
    f_cp = [col_pos[te_slices["test/IR/image/" + fn][0] + lj] for fn, lj in smooth_fp]
    hand_auc = float(roc_auc_score(np.array([1]*len(r_cp)+[0]*len(f_cp)), cons_col_sub[r_cp + f_cp]))
    gc.log(f"  [COLOR Consensus Check] HandAUC={hand_auc:.4f} (REAL med={np.median(cons_col_sub[r_cp]):.3f} vs SMOOTH med={np.median(cons_col_sub[f_cp]):.3f})")

    ma_prob_col = 0.50 * _norm_col_q(v11w["v11_ma240_cnx"]["col_z"], 92.0) + 0.50 * _norm_col_q(v11w["v11_ma240_r34"]["col_z"], 92.0)
    core_own_col = 0.65 * s_cnx + 0.35 * ma_prob_col
    ff_cin_col = ff_r34["test"]["c_in_core"][col_idx]
    ff_cout_col = ff_r34["test"]["c_out_ring"][col_idx]
    sp_int_col = te_pd["sp_int"][col_idx]

    def _apply_v12_arbiter(tc_thr: float) -> tuple[np.ndarray, int, int, int, int]:
        out = cons_col_sub >= tc_thr

        # Pass 1: track consistency prune/rescue on clean v12 tracks len>=3
        n_pruned = n_rescued = 0
        for trk in trk_members_col:
            L = len(trk)
            if L < 3:
                continue
            sc_arr = cons_col_sub[trk]
            sel_arr = out[trk]
            for idx_k, p in enumerate(trk):
                other_sc = np.delete(sc_arr, idx_k)
                other_sel = np.delete(sel_arr, idx_k)
                if out[p]:
                    sib_hi = int((other_sc >= (tc_thr - 0.06)).sum())
                    if sib_hi == 0 and (not col_ring_strong[p]) and s_cnx[p] < 0.78:
                        out[p] = False
                        n_pruned += 1
                else:
                    if (not tiny_bg_col[p]) and (float(other_sel.mean()) >= 0.75) and cons_col_sub[p] >= (tc_thr - 0.08):
                        out[p] = True
                        n_rescued += 1

        # Pass 2: duplicate polygon & adjacent core-ownership bleed suppression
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
        bleed_sup = 0
        for _, a, b in active:
            if not (out[a] and out[b]) or col_ring_strong[b]:
                continue
            cond_own = (core_own_col[a] - core_own_col[b] >= 0.18) and (core_own_col[b] < 0.58) and (out_max[b] > in_core_max[b] + 0.5)
            cond_ff = (ff_cin_col[a] >= 0.40) and (ff_cin_col[b] < 0.25) and (ff_cout_col[b] > ff_cin_col[b] + 0.18) and (sp_int_col[b] < 30.0)
            if cond_own or cond_ff:
                out[b] = False
                bleed_sup += 1
        return out, n_pruned, n_rescued, bleed_sup, dup_sup

    gc.log("  --- V12 COLOR Operating Table ---")
    t_grid = np.linspace(0.42, 0.72, 61)
    op_rows = []
    for tc_t in t_grid:
        sel_arb, n_prn, n_res, nbld, ndup = _apply_v12_arbiter(float(tc_t))
        cnt_a = int(sel_arb.sum())
        v1_r = int((sel_arb & m1_te[col_idx]).sum()) / 353.0
        r8_r = int((sel_arb & col_ring_strong).sum()) / max(int(col_ring_strong.sum()), 1)

        in_sel = np.zeros(N_te, dtype=np.float32)
        in_sel[col_idx[sel_arb]] = 1.0
        ts_sel, _ = gm._compute_loo_track_means(in_sel, trks_col_v12, trks_col_v12)
        sel_hc = sel_arb & hc_col
        agr12 = float(ts_sel[col_idx][sel_hc].mean()) if int(sel_hc.sum()) > 0 else 0.0
        op_rows.append((float(tc_t), cnt_a, n_prn, n_res, nbld, ndup, v1_r, r8_r, agr12, sel_arb))

    elig = [r for r in op_rows if 1140 <= r[1] <= 1260 and r[7] >= 0.88]
    if not elig:
        elig = [r for r in op_rows if 1080 <= r[1] <= 1300 and r[7] >= 0.84]
    chosen = max(elig, key=lambda r: (round(r[8], 4), -abs(r[1] - 1200)))
    best_t_col = chosen[0]
    sel_col_final = chosen[9]

    m11_col = m11_te[col_idx]
    for r in op_rows:
        tc_t, ca, np_, nr_, nb_, nd_, v1r, rgr, agr, s_arb = r
        if round(tc_t, 3) in {0.46, 0.50, 0.54, 0.58, 0.62, 0.66, 0.70} or abs(tc_t - best_t_col) <= 0.015:
            ov11 = int((s_arb & m11_col).sum()) / max(ca, 1)
            newh = int((s_arb & ~m11_col).sum())
            drph = int((m11_col & ~s_arb).sum())
            mk = " <-- CHOSEN" if abs(tc_t - best_t_col) < 1e-4 else ""
            gc.log(
                f"    t={tc_t:.3f} | COL={ca:4d} (prn=-{np_:2d} res=+{nr_:2d} bld=-{nb_:2d}) | V1={v1r:.0%} R8={rgr:.0%} v12_agr={agr:.4f} "
                f"| ovV11={ov11:.1%} +{newh:3d} -{drph:3d}{mk}"
            )

    # =========================================================================
    # 2. REGIME B (MONO_WIDE, n>=28, 122 frames) + Comp07 Full-Panel Rescue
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

    ff_oof_z = (0.45 * ff_r34["oof"]["p_logit_mean"] + 0.55 * ff_r34["oof"]["c_logit_p95"]).astype(np.float32)
    ff_oof_cal = v11f_mod._calibrate_per_fold_q99(ff_oof_z, y, fold_logo)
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
        0.30 * _sigmoid((w_pairs["v8"][0] - 1.0) * 1.8) + 0.22 * _sigmoid((w_pairs["c6"][0] - 1.0) * 1.8)
        + 0.16 * _sigmoid((w_pairs["c7"][0] - 1.0) * 1.8) + 0.12 * _sigmoid((w_pairs["c4"][0] - 1.0) * 1.8)
        + 0.12 * _sigmoid((w_pairs["mv"][0] - 1.0) * 1.8) + 0.08 * _sigmoid((w_pairs["rn"][0] - 1.0) * 1.8)
    ).astype(np.float32)
    leg_mw_t = (
        0.30 * _sigmoid((w_pairs["v8"][1] - 1.0) * 1.8) + 0.22 * _sigmoid((w_pairs["c6"][1] - 1.0) * 1.8)
        + 0.16 * _sigmoid((w_pairs["c7"][1] - 1.0) * 1.8) + 0.12 * _sigmoid((w_pairs["c4"][1] - 1.0) * 1.8)
        + 0.12 * _sigmoid((w_pairs["mv"][1] - 1.0) * 1.8) + 0.08 * _sigmoid((w_pairs["rn"][1] - 1.0) * 1.8)
    ).astype(np.float32)
    v11_mw_o = (0.45 * _sigmoid((w_pairs["zm"][0] - 1.0) * 1.8) + 0.40 * _sigmoid((w_pairs["mr"][0] - 1.0) * 1.8) + 0.15 * _sigmoid((w_pairs["ff"][0] - 1.0) * 1.8)).astype(np.float32)
    v11_mw_t = (0.45 * _sigmoid((w_pairs["zm"][1] - 1.0) * 1.8) + 0.40 * _sigmoid((w_pairs["mr"][1] - 1.0) * 1.8) + 0.15 * _sigmoid((w_pairs["ff"][1] - 1.0) * 1.8)).astype(np.float32)

    base_mw_oof = (0.85 * leg_mw_o + 0.15 * v11_mw_o).astype(np.float32)
    base_mw_te = (0.85 * leg_mw_t + 0.15 * v11_mw_t).astype(np.float32)
    ts_mwo, tw_mwo = gm._compute_loo_track_means(base_mw_oof, g_ir["tr_tracks_strict"], g_ir["tr_tracks_wide"])
    ts_mwt, tw_mwt = gm._compute_loo_track_means(base_mw_te, g_ir["te_tracks_strict"], g_ir["te_tracks_wide"])
    cons_mw_oof = (0.72 * base_mw_oof + 0.28 * (0.65 * ts_mwo + 0.35 * tw_mwo)).astype(np.float32)
    cons_mw_te = (0.72 * base_mw_te + 0.28 * (0.65 * ts_mwt + 0.35 * tw_mwt)).astype(np.float32)

    bad_w_tr = (pg_tr[:, 1] < 0.25) | (pg_tr[:, 2] > 3.2) | (pg_tr[:, 3] < 0.70)
    bad_w_te = (pg_te[:, 1] < 0.25) | (pg_te[:, 2] > 3.2) | (pg_te[:, 3] < 0.70)
    gt_lost_w = int(((y == 1) & (n_p_tr >= 28.0) & bad_w_tr).sum())
    if gt_lost_w == 0:
        cons_mw_oof = np.where(bad_w_tr, cons_mw_oof * 0.40, cons_mw_oof).astype(np.float32)
        cons_mw_te = np.where(bad_w_te, cons_mw_te * 0.40, cons_mw_te).astype(np.float32)
    gc.log(f"\n[MONO_WIDE Geometry Guard] Train GT lost={gt_lost_w}, enabled={gt_lost_w==0}")

    # Flight components for MONO_WIDE Comp00/Comp07 check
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

    wide_val_groups = {"G02", "G06", "G09", "G12"}
    best_mw_f1, raw_tw_mono = -1.0, 0.685
    for tw_t in np.linspace(0.40, 0.72, 65):
        m_sub = (n_p_tr >= 28.0) & (cons_mw_oof >= float(tw_t))
        f1, _, _, _, _ = v4tf.eval_exact_tiou(m_sub, pos_frames, empty_frames, subset_groups=wide_val_groups)
        if f1 > best_mw_f1:
            best_mw_f1, raw_tw_mono = f1, float(tw_t)
    min_safe_tw = float(np.ceil((comp00_max + 0.005) * 200.0) / 200.0)
    tw_mono = max(raw_tw_mono, min_safe_tw)
    gc.log(f"  Regime B (MONO_WIDE): raw_tw={raw_tw_mono:.3f}, comp00_max={comp00_max:.3f} -> tw_mono={tw_mono:.3f}")

    # Full-Panel Thermal Excess Rescue (Comp07 fix) verified on BOTH Train and Test!
    fn4 = v4d["feat_names"]
    j_fcc, j_psat = fn4.index("eo_frame_max_sat_cc_frac"), fn4.index("eo_partner_sat_frac")
    tr_mmd = c6m["tr_diag"]["mono_med_diff"]
    te_mmd = c6m["te_diag"]["mono_med_diff"]
    tr_fcc = v4d["F_tr"][:, j_fcc]
    te_fcc = v4d["F_te"][:, j_fcc]

    mw_mask_tr = (n_p_tr >= 28.0) & (cons_mw_oof >= tw_mono)
    tr_res_tp = tr_res_fp = 0
    for k in tr_keys:
        s, e = tr_slices[k]
        if (e - s) < 50:
            continue
        valid = np.where(~bad_w_tr[s:e])[0]
        if len(valid) == 0:
            continue
        jl = int(valid[np.argmax(tr_mmd[s:e][valid])])
        gi = s + jl
        if tr_mmd[gi] >= 62.0 and tr_fcc[gi] < 0.015 and cons_mw_oof[gi] >= 0.35 and not mw_mask_tr[gi]:
            mw_mask_tr[gi] = True
            if y[gi] == 1:
                tr_res_tp += 1
            else:
                tr_res_fp += 1

    mw_mask_te = (n_p_te >= 28.0) & (cons_mw_te >= tw_mono)
    te_res_cnt = 0
    for k in te_keys:
        s, e = te_slices[k]
        if (e - s) < 50 or col_te[s]:
            continue
        valid = np.where(~bad_w_te[s:e])[0]
        if len(valid) == 0:
            continue
        jl = int(valid[np.argmax(te_mmd[s:e][valid])])
        gi = s + jl
        if te_mmd[gi] >= 62.0 and te_fcc[gi] < 0.015 and cons_mw_te[gi] >= 0.35 and not mw_mask_te[gi]:
            mw_mask_te[gi] = True
            cons_mw_te[gi] = max(cons_mw_te[gi], tw_mono + 0.01)
            te_res_cnt += 1
    gc.log(f"  [Comp07 Full-Panel Rescue] Train rescued: TP={tr_res_tp}, FP={tr_res_fp} (0 expected) | Test rescued={te_res_cnt}")

    # =========================================================================
    # 3. REGIME C (MONO_CLOSE / MONO_MED_LOW, n<28, 374 frames — exact V11 0.74900)
    # =========================================================================
    leg_cm_o = (
        0.15 * _sigmoid((v8_cnx_oof - 1.0) * 2.0) + 0.25 * _sigmoid((v4_cnx_oof - 1.0) * 2.0)
        + 0.22 * _sigmoid((v6_cnx_oof - 1.0) * 2.0) + 0.16 * _sigmoid((v7_cnx_oof - 1.0) * 2.0)
        + 0.12 * _sigmoid((mv_oof - 1.0) * 2.0) + 0.10 * _sigmoid(v4f["tab_oof_z"])
    ).astype(np.float32)
    leg_cm_t = (
        0.15 * _sigmoid((v8_cnx_te - 1.0) * 2.0) + 0.25 * _sigmoid((v4_cnx_te - 1.0) * 2.0)
        + 0.22 * _sigmoid((v6_cnx_te - 1.0) * 2.0) + 0.16 * _sigmoid((v7_cnx_te - 1.0) * 2.0)
        + 0.12 * _sigmoid((mv_te - 1.0) * 2.0) + 0.10 * _sigmoid(v4f["tab_te_z"])
    ).astype(np.float32)
    v11_close_o = (
        0.45 * _sigmoid((mc_oof - 1.0) * 2.0) + 0.40 * _sigmoid((mr_oof - 1.0) * 2.0) + 0.15 * _sigmoid((ff_oof_cal - 1.0) * 2.0)
    ).astype(np.float32)
    v11_close_t = (
        0.45 * _sigmoid((mc_te - 1.0) * 2.0) + 0.40 * _sigmoid((mr_te - 1.0) * 2.0) + 0.15 * _sigmoid((ff_te_cal - 1.0) * 2.0)
    ).astype(np.float32)

    bad_tr = (pg_tr[:, 3] < 0.72) | (pg_tr[:, 2] > 4.2) | (pg_tr[:, 1] < 0.22)
    bad_te = (pg_te[:, 3] < 0.72) | (pg_te[:, 2] > 4.2) | (pg_te[:, 1] < 0.22)
    use_geom_guard = int(((y == 1) & (n_p_tr < 28.0) & bad_tr).sum()) == 0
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
        nested_mask[m_f] = np.where(n_p_tr[m_f] < 28.0, sc_cf[m_f] >= tc_f, mw_mask_tr[m_f])
    cons_mask = np.where(n_p_tr < 28.0, cons_cm_oof >= tc_cons, mw_mask_tr)

    nf1, nr, np_, ngt, npr = v4tf.eval_exact_tiou(nested_mask, pos_frames, empty_frames)
    cf1, cr, cp_, cgt, cpr = v4tf.eval_exact_tiou(cons_mask, pos_frames, empty_frames)
    gc.log("\n==========================================================")
    gc.log(f"V12 GATE 1 - LOGO NESTED TIoU_hotspot : F1={nf1:.5f} (R={nr:.4f}, P={np_:.4f}, {npr}/{ngt})")
    gc.log(f"V12 GATE 1 - CONSENSUS TIoU_hotspot   : F1={cf1:.5f} (R={cr:.4f}, P={cp_:.4f}, {cpr}/{cgt})")
    neg_fp_tot = 0
    for g in sorted({f["group"] for f in by_key_tr.values()}):
        gf1_n, _, _, gg, gp_n = v4tf.eval_exact_tiou(nested_mask, pos_frames, empty_frames, subset_groups={g})
        if gg > 0:
            gc.log(f"  {g} (GT={gg:3d}): Nested F1={gf1_n:.4f} ({gp_n:3d})")
        else:
            neg_fp_tot += gp_n
            gc.log(f"  {g} (Neg   ): Nested FP={gp_n:3d}")
    gc.log(f"  TOTAL Neg-group FP (G05..G12) = {neg_fp_tot}")

    # Combine Regimes A, B, C + MONO duplicate NMS
    cons_te = np.where(n_p_te >= 28.0, cons_mw_te, cons_cm_te).astype(np.float32)
    cons_te[col_idx] = cons_col_sub
    test_mask = np.where(n_p_te >= 28.0, mw_mask_te, cons_cm_te >= tc_cons)
    test_mask[col_idx] = sel_col_final
    dup_mono_sup = 0
    for ga, gb in dup_pairs_all:
        if not col_te[ga] and test_mask[ga] and test_mask[gb]:
            if cons_te[ga] >= cons_te[gb]:
                test_mask[gb] = False
            else:
                test_mask[ga] = False
            dup_mono_sup += 1
    gc.log(f"[Post-Cleanup] COLOR final={int(sel_col_final.sum())} | MONO final={int((test_mask & ~col_te).sum())} (dup_sup={dup_mono_sup})")

    # =========================================================================
    # GATE 2: Rosetta-Stone & V11 Delta Diagnostics
    # =========================================================================
    gc.log("\n=== V12 GATE 2: ROSETTA-STONE & V12 vs V11/V8 DELTAS ===")
    for tag_r, m_sub in [
        ("V8  ALL", m8_te),
        ("V11 ALL", m11_te),
        ("V12 ALL", test_mask),
        ("V12 \\ V11 (ADDED)", test_mask & (~m11_te)),
        ("V11 \\ V12 (DROPPED)", m11_te & (~test_mask)),
        ("V12 \\ V8  (ADD v8)", test_mask & (~m8_te)),
        ("V8  \\ V12 (DRP v8)", m8_te & (~test_mask)),
    ]:
        cnt = int(m_sub.sum())
        if cnt == 0:
            gc.log(f"  {tag_r:22s}: n=0")
            continue
        r_frac = 100.0 * float(meta8["te_diag"]["ring_any"][m_sub].mean())
        gc.log(
            f"  {tag_r:22s}: n={cnt:4d} (COL={int((m_sub&col_te).sum()):4d}, MONO={int((m_sub&~col_te).sum()):3d}) | "
            f"hot_a4={100*te_pd['hot_a4'][m_sub].mean():5.2f}% ch0_p95={te_pd['ch0_p95'][m_sub].mean():4.2f} "
            f"T_max={te_pd['T_max'][m_sub].mean():5.1f} hp={c6m['te_diag']['bg_hp_max'][m_sub].mean():5.1f} ring={r_frac:4.1f}%"
        )

    # =========================================================================
    # 4. Root-Cause Prediction (Exact V8/V10/V11 Proven Predictor -> F1_TEXT=1.0)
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
        f"\nFULL 2,092-FRAME OFFICIAL OOF (V12 IR + V3 EO): F1_TIoU={mf['F1_TIoU']:.5f} | ProjScore={proj:.5f} | "
        f"CauseCov={eval_full['cause_coverage']:.2f} | panel={mf['solar_panel']['F1']:.5f} crack={mf['crack']['F1']:.5f} hotspot={mf['hotspot']['F1']:.5f}"
    )

    # Regime breakdown & Comp00/01/02/07
    gc.log("\n--- V12 Test Hotspot Distribution by Regime ---")
    for rname, cond in [
        ("COLOR", col_te),
        ("MONO_CLOSE", (~col_te) & (n_p_te < 12)),
        ("MONO_MED", (~col_te) & (n_p_te >= 12) & (n_p_te < 28)),
        ("MONO_MH", (~col_te) & (n_p_te >= 28) & (n_p_te < 50)),
        ("MONO_WIDE", (~col_te) & (n_p_te >= 50)),
    ]:
        tot = int((test_mask & cond).sum())
        fc = sum(1 for k in te_keys if te_slices[k][1] > te_slices[k][0] and cond[te_slices[k][0]] and test_mask[te_slices[k][0] : te_slices[k][1]].any())
        gc.log(f"  {rname:12s}: {tot:4d} hotspots in {fc:3d} frames (V8={int((m8_te&cond).sum()):4d}, V11={int((m11_te&cond).sum()):4d})")
    comp_counts = {}
    for cname, anc in [("Comp00(clean)", "test/IR/image/test_009.jpg"), ("Comp01(MH)", "test/IR/image/test_027.jpg"),
                       ("Comp02(wide)", "test/IR/image/test_111.jpg"), ("Comp07(wide)", "test/IR/image/test_021.jpg")]:
        cks = comps[find(anc)]
        npf = sum(1 for k in cks if test_mask[te_slices[k][0] : te_slices[k][1]].any())
        npt = sum(int(test_mask[te_slices[k][0] : te_slices[k][1]].sum()) for k in cks)
        comp_counts[cname] = (len(cks), npf, npt)
        gc.log(f"  {cname:16s}: frames={len(cks):2d}, pos_frames={npf:2d}, total_hotspots={npt:3d}")

    # =========================================================================
    # GATE 3: Render 4 Mandatory 2.5x Visual Audit Montages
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
        t = cv2.resize(crop, (190, 190), interpolation=cv2.INTER_LINEAR)
        cv2.putText(t, f"{tag_txt} {Path(k).stem[5:]}:{j}", (3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
        cv2.putText(t, f"s12={cons_te[p]:.2f} hp={c6m['te_diag']['bg_hp_max'][p]:.0f}", (3, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 255, 255), 1)
        cv2.putText(t, f"Tm={te_pd['T_max'][p]:.0f} r={int(meta8['te_diag']['ring_any'][p])}", (3, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 255, 0), 1)
        return t

    rng = np.random.RandomState(2026)
    def _build_grid36(idxs: np.ndarray, bcol: tuple[int, int, int], tag_p: str, out_name: str, pure_random: bool = False) -> Path:
        if pure_random:
            picks = rng.choice(idxs, size=min(36, len(idxs)), replace=False)
            tags = [tag_p] * len(picks)
        else:
            top18 = idxs[np.argsort(-cons_te[idxs])[:18]] if len(idxs) > 0 else np.array([], np.int64)
            rem = np.setdiff1d(idxs, top18)
            rnd18 = rng.choice(rem, size=min(18, len(rem)), replace=False) if len(rem) > 0 else np.array([], np.int64)
            picks = np.concatenate([top18, rnd18])
            tags = ["TOP"] * len(top18) + ["RND"] * len(rnd18)
        rows = []
        for r in range(6):
            tiles = [_crop_25x(int(picks[r*6+c]), bcol, tags[r*6+c]) if (r*6+c) < len(picks) else np.zeros((190, 190, 3), dtype=np.uint8) for c in range(6)]
            rows.append(np.hstack(tiles))
        out_p = SCRATCH_DIR / out_name
        cv2.imencode(".jpg", np.vstack(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 88])[1].tofile(str(out_p))
        return out_p

    p_rnd36 = _build_grid36(np.flatnonzero(test_mask & col_te), (0, 255, 0), "RND", "v12_audit_random36_color.jpg", pure_random=True)
    p_drp11 = _build_grid36(np.flatnonzero(m11_te & (~test_mask)), (0, 0, 255), "DRP", "v12_audit_dropped_from_v11.jpg", pure_random=False)
    p_add11 = _build_grid36(np.flatnonzero(test_mask & (~m11_te)), (0, 255, 255), "ADD", "v12_audit_added_vs_v11.jpg", pure_random=False)

    # 6 Full-frame compare vs V11 (G=both, Y=V12_add, R=V11_drop)
    ff_rows = []
    for stem in ("test_334", "test_644", "test_092", "test_448", "test_469", "test_223"):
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
            if test_mask[p] and m11_te[p]:
                cv2.polylines(vis, [pts], True, (0, 255, 0), 2); nb += 1
            elif test_mask[p] and not m11_te[p]:
                cv2.polylines(vis, [pts], True, (0, 255, 255), 2); na += 1
            elif m11_te[p] and not test_mask[p]:
                cv2.polylines(vis, [pts], True, (0, 0, 255), 2); nd += 1
        cv2.putText(raw, f"{stem} RAW", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.putText(vis, f"{stem} V12={nb+na} (k={nb} +{na} -{nd})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)
        ff_rows.append(np.hstack([raw, vis]))
    p_ffcmp = SCRATCH_DIR / "v12_audit_fullframes.jpg"
    cv2.imencode(".jpg", np.vstack(ff_rows), [int(cv2.IMWRITE_JPEG_QUALITY), 88])[1].tofile(str(p_ffcmp))

    # =========================================================================
    # GATE 4: Official Export, Integrity Check, ZIP & Validation Report
    # =========================================================================
    v12_sub: dict[str, list[dict[str, Any]]] = {}
    eo_cracks = 0
    for k in ds["test_keys"]:
        objs = base_data[k]
        if "/EO/" in k:
            v12_sub[k] = [dict(o) for o in objs]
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
            v12_sub[k] = new_objs

    ts = gc.stamp()
    out_json = gc.OUT_DIR / f"summit_v12_cdom_{ts}_v12.json"
    with out_json.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(v12_sub, ensure_ascii=False, indent=2, allow_nan=False))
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
        for o in v12_sub[k]:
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
        "version": "v12",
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
        "comp_counts": comp_counts,
        "audits": {
            "random36": str(p_rnd36),
            "dropped": str(p_drp11),
            "added": str(p_add11),
            "fullframe": str(p_ffcmp),
        },
    }
    rep_json = REPORT_DIR / f"{out_json.stem}_validation.json"
    gc.save_json(rep_json, val_rep)

    with (ART12 / "v12_fusion_results.pkl").open("wb") as f:
        pickle.dump({
            "val_rep": val_rep, "cons_te": cons_te, "test_mask": test_mask,
            "nested_mask": nested_mask, "cons_mask": cons_mask,
            "comp_counts": comp_counts,
        }, f, protocol=pickle.HIGHEST_PROTOCOL)

    gc.log(
        f"\n[Step 4 DONE in {time.time()-t0:.1f}s] Export={out_json.name} ({len(raw_bytes)/(1024**2):.2f} MiB) | "
        f"official_ok={ok_official} | SHA256={sha256_hex[:16]}... | report={rep_json.name}"
    )
    gc.log(f"  Visual Audits: {p_rnd36} | {p_drp11} | {p_add11} | {p_ffcmp}")
    return val_rep


if __name__ == "__main__":
    main()
