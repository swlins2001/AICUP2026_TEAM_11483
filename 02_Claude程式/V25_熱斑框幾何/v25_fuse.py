"""[V25] Copy of 02_Claude程式/V24_熱斑學生擴充/v24_fuse.py, plus the lines marked [V25]:
  V25_MONO_N=<int>     fixed-count MONO operating point. margin = cons_mw_te - tw_mono (n_p >= 28) or cons_cm_te - tc_cons
                       (n_p < 28); the original MONO mask is exactly margin >= 0. Keep the <int> largest margins (one cutoff
                       over both MONO regimes, after the sliver filter). Nested by construction.
  V25_MONO_DUMP=<npz>  save the MONO margins (mono_m, col_te, n_p_te, eligible, original mask).
  FIX: v15_fusion_results.pkl is written to this folder. All earlier copies (V18-V24) wrote it into
       05_GitHub提交_V15c/程式/Gemini/artifacts_v15 (Gemini's folder) by mistake.
  Outputs go to this V25 folder (masks/, reports/, audit/, 產出/).
[V24] Copy of 02_Claude程式/V23_外部資料訓練/v23_fuse.py, plus the lines marked [V24]:
  V24_COLOR_N=<int>  fixed-count COLOR operating point: pick the grid threshold whose COLOR count is closest to <int>
                     (ties -> higher trk12) instead of the trk12-max rule inside the 1225-1265 band. Used to keep the
                     v18a count (1230) so a new member mix is tested as pure swaps, not as a threshold shift.
  V24_DUMP=<file.npz> save col_idx, base_col, cons_col_sub, sel_col_final, t_col after the COLOR choice (round-3 teacher).
  Outputs go to this V24 folder (masks/, reports/, audit/, 產出/).
[V23] Copy of 02_Claude程式/V20_B1_外部熱影像/v20_fuse.py, plus the lines marked [V23]:
  V23_EXT=<p23_<variant>_test.npy>  1-D P(anomaly) from the external-data classifier (b23_train.py) for all 26,733 test IR
                                    modules; mixed into the COLOR score exactly like V20 (rank percentile, w = 0.15, before
                                    track averaging); COLOR threshold re-chosen by the unchanged unsupervised V15 rule; MONO untouched.
  Outputs go to this V23 folder (masks/, reports/, audit/, 產出/).
[V20] Copy of 02_Claude程式/V19_自我一致性檢查/v19_fuse.py, plus the lines marked [V20] (written BEFORE the B1 gate result):
  V20_EXT=<probs_test.npy>  external (InfraredSolarModules) 12-class probabilities for all test IR modules (b1_train.py).
                            S_hot = sum of classes 1..7 (Cell, Cell-Multi, Cracking, Hot-Spot, Hot-Spot-Multi, Diode, Diode-Multi);
                            q = rank percentile of S_hot among the 16,390 COLOR modules (0..1);
                            base_col <- (1 - w) * base_col + w * q, right after the R8 / tiny_bg / cold-shadow adjustments and
                            before track averaging; w = 0.15 fixed (V20_EXT_W exists only for diagnostics, not for picking).
                            The COLOR threshold is then chosen by the unchanged unsupervised V15 rule. MONO is untouched.
  Outputs go to this V20 folder.
[V19] Copy of 02_Claude程式/V18_熱斑集成/v18_fuse.py (byte-identical except the lines marked [V19]):
  V19_TRACKS=<path>  load the COLOR tracks pickle from <path> instead of artifacts_v12/v12_clean_color_tracks.pkl
                     (A1: tracks rebuilt without the links judged off-by-one, a1c_rebuild_tracks.py)
  Outputs go to this V19 folder (masks/, reports/, audit/, 產出/), never to 05 or V18.
V18 copy of Gemini's V15 Step 2 fuse (05_GitHub提交_V15c/程式/Gemini/v15_hotspot/v15_fuse_audit_export.py, which stays
untouched). With no V18_* variable set it reproduces V15c. Changes, all marked [V18]:
  V18_A=1          r2_blend <- (1 - V18_A_MIX) * r2_blend + V18_A_MIX * mean(new COLOR students, artifacts_v18/v18_students_preds.pkl)
                   V18_A_MIX default 0.5; V18_A_NAMES comma list (default: all new students)
  V18_B=<glob>     MONO member 'v8' (oof_z_cal / te_z_cal) <- mean over artifacts_v18/mono_runs/<glob>.pkl
                   V18_B_KEY = '' (snapshot mean, default) or '_last' (last epoch only, diagnostic)
  V18_STOP=1       stop after GATE 1 (no geometry / export; for gating runs)
  V18_TAG          name of the output json (default v18)
  Gate asserts (COLOR safety band, GATE 1, GATE 2) only log a warning; the official-format asserts are kept.
Outputs: 產出/<tag>_<stamp>.json, reports/, audit/, masks/<tag>_test_mask.npy"""
from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from pathlib import Path as _P
_GEM = _P(__file__).resolve().parents[2] / "05_GitHub提交_V15c" / "程式" / "Gemini"  # [V18]
os.environ.setdefault("TORCH_HOME", str(_GEM / ".cache" / "torch"))

import collections
import glob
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
import torch
from shapely.geometry import Polygon
from sklearn.metrics import roc_auc_score

# Compatibility shim for unpickling numpy 2.x arrays under numpy 1.26.x (strictly AFTER cv2/torch/shapely/sklearn imports!)
try:
    import numpy._core.numeric  # noqa: F401
except ImportError:
    sys.modules["numpy._core"] = np.core
    sys.modules["numpy._core.numeric"] = np.core.numeric
    sys.modules["numpy._core.multiarray"] = np.core.multiarray
    _sys_umath = getattr(np.core, "umath", None)
    if _sys_umath is not None:
        sys.modules["numpy._core.umath"] = _sys_umath

CODE_DIR = _GEM  # [V18] the Gemini code folder (this copy lives in 02_Claude程式/V18_熱斑集成)
V18_DIR = Path(__file__).resolve().parent  # [V18]
V18_ART = Path(os.environ["V18_ART_DIR"]) if os.environ.get("V18_ART_DIR") else V18_DIR / "artifacts_v18"  # [V18] [V23] V18_ART_DIR: read-only, to build on v18a (its student preds live in V18_熱斑集成/artifacts_v18)
V18_TAG = os.environ.get("V18_TAG", "v18")  # [V18]
V4_DIR = CODE_DIR / "v4_hotspot"
V5_DIR = CODE_DIR / "v5_hotspot"
V6_DIR = CODE_DIR / "v6_hotspot"
V7_DIR = CODE_DIR / "v7_hotspot"
V8_DIR = CODE_DIR / "v8_hotspot"
V10_DIR = CODE_DIR / "v10_hotspot"
V11_DIR = CODE_DIR / "v11_hotspot"
V12_DIR = CODE_DIR / "v12_hotspot"
V15_DIR = CODE_DIR / "v15_hotspot"
CLAUDE_DIR = CODE_DIR.parents[1] / "產出" / "Claude"
CLAUDE_B_DIR = CODE_DIR.parent / "Claude_branch_b"  # [整理 2026-11-29] Claude Branch B code moved from 產出/Claude/branch_b
for _p in (str(CODE_DIR), str(V4_DIR), str(V5_DIR), str(V6_DIR), str(V7_DIR), str(V8_DIR), str(V10_DIR), str(V11_DIR), str(V12_DIR), str(V15_DIR), str(CLAUDE_B_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

import gemini_common as gc
import gemini_models as gm
import v4_train_fusion as v4tf
import v5_train_fusion as v5tf
import v10_fuse_audit_export as v10f
import v11_fuse_audit_export as v11f_mod
from b9_refine import refine as b9_refine
import b17_post as bp
from b17_seg_train import Net as ClaudeSegNet, predict as b17_predict
from b9_tiou import to_poly

ART4 = CODE_DIR / "artifacts_v4"
ART5 = CODE_DIR / "artifacts_v5"
ART6 = CODE_DIR / "artifacts_v6"
ART7 = CODE_DIR / "artifacts_v7"
ART8 = CODE_DIR / "artifacts_v8"
ART11 = CODE_DIR / "artifacts_v11"
ART12 = CODE_DIR / "artifacts_v12"
ART13 = CODE_DIR / "artifacts_v13"
ART15 = CODE_DIR / "artifacts_v15"
ART15.mkdir(parents=True, exist_ok=True)
BASE_V3_FIX = gc.OUT_DIR / "summit_v3_formatfix_20261116_092600.json"
CLAUDE_EOSEG = CLAUDE_DIR / "summit_v11_eoseg60.json"
CLAUDE_ART_B = CLAUDE_B_DIR / "artifacts_b"
REPORT_DIR = V18_DIR / "reports"  # [V18] (was gc.OUT_DIR / validation_reports)
SCRATCH_DIR = V18_DIR / "audit"  # [V18] (was 產出/gemini/audit_scratch)
LOGO_FOLD = v4tf.LOGO_FOLD

NOMINAL_R2_WEIGHTS = {
    "ctx_cnx": 0.35,
    "ctx_swin": 0.25,
    "tarc_cnx": 0.20,
    "v8ctx_cnx": 0.20,
}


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


def _sanitize_pts(pts: Any, w: int, h: int) -> list[list[float]]:
    arr = np.asarray(pts, dtype=np.float32)
    if len(arr) == 2:
        (x0, y0), (x1, y1) = arr
        arr = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
    arr[:, 0] = np.clip(arr[:, 0], 0.0, float(w) - 0.01)
    arr[:, 1] = np.clip(arr[:, 1], 0.0, float(h) - 0.01)
    if len(arr) > 95:
        per = cv2.arcLength(arr, True)
        arr = cv2.approxPolyDP(arr, 0.01 * per, True).reshape(-1, 2).astype(np.float32)
    out = [[round(float(x), 2), round(float(y), 2)] for x, y in arr]
    pg = Polygon(out)
    if (not pg.is_valid) or pg.area <= 0.0:
        pg = pg.buffer(0)
        if pg.geom_type == "MultiPolygon":
            pg = max(pg.geoms, key=lambda g: g.area)
        if pg.geom_type == "Polygon" and not pg.is_empty and pg.area > 0.0:
            coords = np.asarray(pg.exterior.coords[:-1], dtype=np.float32)
            coords[:, 0] = np.clip(coords[:, 0], 0.0, float(w) - 0.01)
            coords[:, 1] = np.clip(coords[:, 1], 0.0, float(h) - 0.01)
            if len(coords) > 95:
                per = cv2.arcLength(coords, True)
                coords = cv2.approxPolyDP(coords, 0.01 * per, True).reshape(-1, 2).astype(np.float32)
            out = [[round(float(x), 2), round(float(y), 2)] for x, y in coords]
        if (not Polygon(out).is_valid) or Polygon(out).area <= 0.0:
            bx = cv2.boxPoints(cv2.minAreaRect(arr))
            bx[:, 0] = np.clip(bx[:, 0], 0.0, float(w) - 0.01)
            bx[:, 1] = np.clip(bx[:, 1], 0.0, float(h) - 0.01)
            out = [[round(float(x), 2), round(float(y), 2)] for x, y in bx]
    return out


def _poly_sliver_mask(keys: list[str], slices: dict[str, tuple[int, int]], polys_dict: dict[str, list[Any]], n_tot: int) -> np.ndarray:
    slv = np.zeros(n_tot, dtype=bool)
    for k in keys:
        s, e = slices[k]
        if (e - s) < 4:
            continue
        areas = np.array([max(float(cv2.contourArea(np.asarray(p, dtype=np.float32))), 1.0) for p in polys_dict[k]], dtype=np.float32)
        med_a = float(np.median(areas))
        for j, pts in enumerate(polys_dict[k]):
            rect = cv2.minAreaRect(np.asarray(pts, dtype=np.float32))
            rw, rh = rect[1]
            asp = max(rw, rh) / max(min(rw, rh), 1e-3)
            if areas[j] < 0.20 * med_a and asp > 3.5:
                slv[s + j] = True
    return slv


def _best_poly_match(q: Polygon, cands: list[Polygon]) -> tuple[int | None, float]:
    bi, bv = None, 0.0
    for i, c in enumerate(cands):
        if not q.intersects(c):
            continue
        a = q.intersection(c).area
        v = a / max(q.area + c.area - a, 1e-9)
        if v > bv:
            bi, bv = i, float(v)
    return bi, bv


def _load_sub_mask_pat(pat: str, te_keys: list[str], te_slices: dict[str, tuple[int, int]], n_te: int) -> np.ndarray:
    files = sorted(glob.glob(str(gc.OUT_DIR / pat)))
    assert files, f"Missing submission matching {pat}"
    d = json.loads(Path(files[-1]).read_text(encoding="utf-8"))
    m = np.zeros(n_te, dtype=bool)
    for k in te_keys:
        a, _ = te_slices[k]
        for j, o in enumerate(d[k]):
            if o["label"] == "hotspot":
                m[a + j] = True
    return m


def main() -> dict[str, Any]:
    t0 = time.time()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)

    ds = gc.load_dataset_index()
    with (gc.ART_DIR / "oof_polygons_v1.pkl").open("rb") as f: oof_polys = pickle.load(f)
    with (gc.ART_DIR / "test_polygons_v1.pkl").open("rb") as f: te_polys = pickle.load(f)
    with (gc.ART_DIR / "features_IR_v1.pkl").open("rb") as f: pack_ir = pickle.load(f)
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

    with (ART11 / "v11_wctx_preds.pkl").open("rb") as f: v11w = pickle.load(f)
    with (ART11 / "v11_ff2d_preds.pkl").open("rb") as f: ff2dp = pickle.load(f)
    with (ART11 / "v11_phys_diag.pkl").open("rb") as f: pdiag = pickle.load(f)
    with (ART11 / "v11_fusion_results.pkl").open("rb") as f: f11 = pickle.load(f)

    _trk_p = Path(os.environ["V19_TRACKS"]) if os.environ.get("V19_TRACKS") else ART12 / "v12_clean_color_tracks.pkl"  # [V19]
    with _trk_p.open("rb") as f: ctrk12 = pickle.load(f)  # [V19]
    gc.log(f"  [V19] COLOR tracks from {_trk_p} ({len(ctrk12['tracks_color_v12'])} tracks)")  # [V19]
    with (ART12 / "v12_c6_meta.pkl").open("rb") as f: c6m = pickle.load(f)
    with (ART12 / "v12_model_preds.pkl").open("rb") as f: p12 = pickle.load(f)

    with (ART13 / "v13_peer_feats.pkl").open("rb") as f: peer13 = pickle.load(f)
    with (ART13 / "v13_corner_recovery.pkl").open("rb") as f: corn13 = pickle.load(f)
    with (ART13 / "v13_fusion_results.pkl").open("rb") as f: f13 = pickle.load(f)
    with (ART15 / "v15_clean_r2_preds.pkl").open("rb") as f: st2_v15 = pickle.load(f)

    with (CLAUDE_ART_B / "selftrain_r1_ctx_v8.pkl").open("rb") as f: st_rgb_v8_d = pickle.load(f)
    with (CLAUDE_ART_B / "selftrain_r1_v8.pkl").open("rb") as f: st_tarc_v8_d = pickle.load(f)
    with (CLAUDE_ART_B / "selftrain_r1_ctx.pkl").open("rb") as f: st_rgb_v7_d = pickle.load(f)
    with (CLAUDE_ART_B / "selftrain_r1.pkl").open("rb") as f: st_tarc_v7_d = pickle.load(f)

    assert BASE_V3_FIX.exists() and CLAUDE_EOSEG.exists()
    base_data = json.loads(BASE_V3_FIX.read_text(encoding="utf-8"))
    claude_eoseg = json.loads(CLAUDE_EOSEG.read_text(encoding="utf-8"))

    te_keys, te_slices = pack_ir["te_keys"], pack_ir["te_slices"]
    tr_keys, tr_slices = pack_ir["tr_keys"], pack_ir["tr_slices"]
    y = pack_ir["y_anom"].astype(np.int32)
    grp = pack_ir["row_groups"]
    fold_logo = np.array([LOGO_FOLD[str(g)] for g in grp], dtype=np.int32)
    n_p_tr = np.expm1(np.maximum(pack_ir["X_tr"][:, 478], 0.0))
    n_p_te = np.expm1(np.maximum(pack_ir["X_te"][:, 478], 0.0))
    col_te = v4d["col_te"].astype(bool)
    N_tr, N_te = len(y), len(col_te)

    m1_te = _load_sub_mask_pat("summit_v1_*192113*_v1.json", te_keys, te_slices, N_te)
    m4_te = _load_sub_mask_pat("summit_v4_*_v4.json", te_keys, te_slices, N_te)
    m11_te = _load_sub_mask_pat("summit_v11_*_v11.json", te_keys, te_slices, N_te)  # [V15c] newest V11 from this pipeline
    m13_te = f13["test_mask"].astype(bool)  # diagnostics only (V13c of this pipeline)
    col_idx = meta8["col_idx"]
    # [V15c clean] public-leaderboard-aligned diagnostics/asserts (hard-coded LB scores of V7..V14) removed.

    by_key_tr = {m["key"]: m for m in ds["train_frames"] if m["mod"] == "IR"}
    by_key_te = {m["key"]: m for m in ds["test_frames"] if m["mod"] == "IR"}
    g_ir = graphs["IR"]

    col_pos = {int(gi): p for p, gi in enumerate(col_idx)}
    assert np.array_equal(st2_v15["col_idx"], col_idx)
    assert np.array_equal(st_rgb_v8_d["col_idx"], col_idx)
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
    g_med_col = meta8["te_diag"]["g_med"][col_idx].astype(np.float32)

    dup_pairs_all, touch_pairs_col, in_core_max, out_max = v10f._precompute_col_geometry_and_bleed(
        te_keys, te_slices, te_polys, col_te, col_idx, te_tens,
    )
    dup_pairs_col_local = [(col_pos[a], col_pos[b]) for a, b in dup_pairs_all if col_te[a] and col_te[b]]
    n_tr_adj_pos_pairs = v11f_mod._verify_bleed_safety_on_train(tr_keys, tr_slices, oof_polys, y)
    gc.log(f"[Precompute] dup_pairs={len(dup_pairs_all)} (COLOR={len(dup_pairs_col_local)}), touch_COLOR={len(touch_pairs_col)}, Train adj GT pairs={n_tr_adj_pos_pairs}")

    trks_col_v12 = ctrk12["tracks_color_v12"]
    has_t12 = np.zeros(N_te, dtype=bool)
    trk_members_col: list[list[int]] = []
    for gl in trks_col_v12:
        if len(gl) > 1:
            has_t12[gl] = True
            trk_members_col.append([col_pos[int(gi)] for gi in gl])
    hc_col = has_t12[col_idx]

    # =========================================================================
    # 1. REGIME A (COLOR, 200 frames, 16,390 panels) — Clean V15 Super-Fusion
    # =========================================================================
    ff_r34 = ff2dp["resnet34"]
    s11_col = f11["cons_te"][col_idx].astype(np.float32)
    s11_cal = _sigmoid((s11_col - 0.36) * 10.0)
    st_rgb_v8 = st_rgb_v8_d["score"].astype(np.float32)
    st_tarc_v8 = st_tarc_v8_d["score"].astype(np.float32)
    st_rgb_v7 = st_rgb_v7_d["score"].astype(np.float32)
    st_tarc_v7 = st_tarc_v7_d["score"].astype(np.float32)

    used_models = ["ctx_cnx", "ctx_swin", "tarc_cnx", "v8ctx_cnx"]  # all four round-2 models, fixed nominal weights
    gc.log(f"\n=== Regime A (COLOR): Using 4 clean V15 Round-2 models = {used_models} ===")
    w_sum = sum(NOMINAL_R2_WEIGHTS[nm] for nm in used_models)
    r2_blend = np.zeros(len(col_idx), dtype=np.float32)
    for nm in used_models:
        w_norm = NOMINAL_R2_WEIGHTS[nm] / w_sum
        r2_blend += w_norm * st2_v15[f"oof_{nm}"].astype(np.float32)
        gc.log(f"  + {nm:10s}: norm_w={w_norm:.4f}")
    if os.environ.get("V18_A"):  # [V18-A] widen the round-2 student ensemble
        st18 = pickle.load(open(V18_ART / "v18_students_preds.pkl", "rb"))
        assert np.array_equal(st18["col_idx"], col_idx)
        names18 = [n for n in os.environ.get("V18_A_NAMES", "").split(",") if n] or sorted(st18["specs"])
        mix18 = float(os.environ.get("V18_A_MIX", "0.5"))
        new18 = np.mean([st18[f"oof_{n}"].astype(np.float32) for n in names18], axis=0)
        gc.log(f"  [V18-A] r2_blend = {1 - mix18:.2f} * V15 r2 + {mix18:.2f} * mean of {names18} (top-1241 overlap old/new "
               f"{len(set(np.argsort(-r2_blend)[:1241]) & set(np.argsort(-new18)[:1241])) / 1241:.3f})")
        r2_blend = ((1.0 - mix18) * r2_blend + mix18 * new18).astype(np.float32)
    base_col = (
        0.48 * r2_blend
        + 0.20 * st_rgb_v8
        + 0.14 * st_tarc_v8
        + 0.14 * s11_cal
        + 0.04 * st_rgb_v7
    ).astype(np.float32)

    # Clean, minimal post-processing: R8 gate + tiny_bg + cold-shadow (NO co_strict, NO nbr_colight damping, NO iso_floor!)
    col_gate = col_ring_strong & (base_col >= 0.28) & (base_col < 0.72)
    base_col = np.clip(base_col + 0.06 * col_gate.astype(np.float32), 0.0, 1.0)
    base_col = np.where(tiny_bg_col, base_col * 0.35, base_col).astype(np.float32)
    sh_col = (
        (te_pd["rp10"][col_idx] < -35.0)
        & (te_pd["rmax"][col_idx] < 35.0)
        & (~ring_any_col)
        & (ff_r34["test"]["c_max"][col_idx] < 0.40)
        & (base_col < 0.55)
    )
    base_col = np.where(sh_col, base_col * 0.55, base_col).astype(np.float32)
    if os.environ.get("V20_EXT"):  # [V20] external-dataset classifier as a new, teacher-independent signal
        _pt = np.load(os.environ["V20_EXT"])  # [V20]
        assert _pt.shape == (N_te, 12)  # [V20]
        _s = _pt[col_idx][:, 1:8].sum(1)  # [V20] S_hot
        _q = (np.argsort(np.argsort(_s, kind="stable"), kind="stable") / max(len(_s) - 1, 1)).astype(np.float32)  # [V20]
        _w = float(os.environ.get("V20_EXT_W", "0.15"))  # [V20]
        gc.log(f"  [V20] ext mix w={_w} | corr(base_col, S_hot)={np.corrcoef(base_col, _s)[0, 1]:.3f}")  # [V20]
        base_col = ((1.0 - _w) * base_col + _w * _q).astype(np.float32)  # [V20]
    if os.environ.get("V23_EXT"):  # [V23] same mixing as [V20], but a 1-D external anomaly score P(anomaly) per test IR module
        _s = np.load(os.environ["V23_EXT"]).astype(np.float64)  # [V23]
        assert _s.shape == (N_te,)  # [V23]
        _s = _s[col_idx]  # [V23]
        _q = (np.argsort(np.argsort(_s, kind="stable"), kind="stable") / max(len(_s) - 1, 1)).astype(np.float32)  # [V23]
        _w = float(os.environ.get("V23_EXT_W", "0.15"))  # [V23] 0.15 fixed in advance (same as V20)
        gc.log(f"  [V23] ext mix w={_w} | corr(base_col, P_anom)={np.corrcoef(base_col, _s)[0, 1]:.3f}")  # [V23]
        base_col = ((1.0 - _w) * base_col + _w * _q).astype(np.float32)  # [V23]

    gc.log(f"  R8 rescue={int(col_gate.sum())}/{int(col_ring_strong.sum())} | tiny_bg={int(tiny_bg_col.sum())} | cold_shadow={int(sh_col.sum())}")

    base_full = np.zeros(N_te, dtype=np.float32)
    base_full[col_idx] = base_col
    ts_12, _ = gm._compute_loo_track_means(base_full, trks_col_v12, trks_col_v12)
    cons_col_sub = np.where(hc_col, 0.78 * base_col + 0.22 * ts_12[col_idx], base_col).astype(np.float32)

    m1_col = m1_te[col_idx]
    m4_col = m4_te[col_idx]
    m11_col = m11_te[col_idx]
    m13_col = m13_te[col_idx]

    s_cnx12 = _sigmoid((p12["v12_cdom_cnx"]["col_z"] - 0.5) * 0.45)
    ma_prob_col = 0.50 * v11f_mod._norm_col_q92(v11w["v11_ma240_cnx"]["col_z"]) + 0.50 * v11f_mod._norm_col_q92(v11w["v11_ma240_r34"]["col_z"])
    core_own_col = 0.65 * s_cnx12 + 0.35 * ma_prob_col
    ff_cin_col = ff_r34["test"]["c_in_core"][col_idx]
    ff_cout_col = ff_r34["test"]["c_out_ring"][col_idx]
    sp_int_col = te_pd["sp_int"][col_idx]

    def _apply_v15_arbiter(tc_thr: float) -> tuple[np.ndarray, int, int, int, int]:
        out = cons_col_sub >= tc_thr

        # Track-consistency arbiter (NO nbr_colight blocking on rescue so same-row multi-panel defects aren't blocked)
        n_pruned = n_rescued = 0
        for trk in trk_members_col:
            if len(trk) < 3:
                continue
            sc_arr = cons_col_sub[trk]
            sel_arr = out[trk]
            for idx_k, p in enumerate(trk):
                other_sc = np.delete(sc_arr, idx_k)
                other_sel = np.delete(sel_arr, idx_k)
                if out[p]:
                    sib_hi = int((other_sc >= (tc_thr - 0.06)).sum())
                    if sib_hi == 0 and (not col_ring_strong[p]) and base_col[p] < 0.80:
                        out[p] = False
                        n_pruned += 1
                else:
                    if (not tiny_bg_col[p]) and (float(other_sel.mean()) >= 0.75) and cons_col_sub[p] >= (tc_thr - 0.07):
                        out[p] = True
                        n_rescued += 1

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

    gc.log("  --- V15 COLOR Operating Table ---")
    t_grid = np.linspace(0.35, 0.78, 87)
    nbr_colight_col = peer13["te"]["nbr_colight"][col_idx]
    op_rows = []
    for tc_t in t_grid:
        sel_arb, n_prn, n_res, nbld, ndup = _apply_v15_arbiter(float(tc_t))
        cnt_a = int(sel_arb.sum())
        v1_c = int((sel_arb & m1_col).sum())
        v4_c = int((sel_arb & m4_col).sum())
        r8_c = int((sel_arb & ring_any_col).sum())
        co50 = 100.0 * float((nbr_colight_col[sel_arb] >= 0.50).mean()) if cnt_a > 0 else 0.0
        ov13 = int((sel_arb & m13_col).sum()) / max(cnt_a, 1)
        add13 = int((sel_arb & ~m13_col).sum())
        drp13 = int((m13_col & ~sel_arb).sum())

        in_sel = np.zeros(N_te, dtype=np.float32)
        in_sel[col_idx[sel_arb]] = 1.0
        ts_sel, _ = gm._compute_loo_track_means(in_sel, trks_col_v12, trks_col_v12)
        sel_hc = sel_arb & hc_col
        agr12 = float(ts_sel[col_idx][sel_hc].mean()) if int(sel_hc.sum()) > 0 else 0.0
        op_rows.append((float(tc_t), cnt_a, n_prn, n_res, nbld, ndup, v1_c, v4_c, r8_c, agr12, co50, ov13, add13, drp13, sel_arb))

    elig = [r for r in op_rows if 1225 <= r[1] <= 1265 and r[6] >= 333 and r[7] >= 229 and r[8] >= 255]
    if not elig:
        elig = [r for r in op_rows if 1200 <= r[1] <= 1280 and r[6] >= 330 and r[7] >= 228]
    if not elig:
        elig = [r for r in op_rows if 1150 <= r[1] <= 1280]
    chosen = max(elig, key=lambda r: (round(r[9], 4), -abs(r[1] - 1241)))
    if os.environ.get("V24_COLOR_N"):  # [V24] fixed-count operating point
        _n24 = int(os.environ["V24_COLOR_N"])  # [V24]
        chosen = min(op_rows, key=lambda r: (abs(r[1] - _n24), -round(r[9], 4)))  # [V24]
        gc.log(f"  [V24] fixed COLOR count target={_n24} -> t={chosen[0]:.3f} count={chosen[1]}")  # [V24]
    best_t_col, cnt_col_chosen, _, _, _, _, v1_ch, v4_ch, r8_ch, _, _, _, _, _, sel_col_final = chosen

    for r in op_rows:
        tc_t, ca, np_, nr_, nb_, nd_, v1c, v4k, r8c, agr, co50, ov13, a13, d13, _ = r
        if round(tc_t, 3) in {0.38, 0.42, 0.46, 0.50, 0.54, 0.58, 0.62, 0.66, 0.70} or abs(tc_t - best_t_col) <= 0.011:
            mk = " <-- CHOSEN" if abs(tc_t - best_t_col) < 1e-4 else ""
            gc.log(
                f"    t={tc_t:.3f} | COL={ca:4d} (prn=-{np_:2d} res=+{nr_:2d} bld=-{nb_:2d}) "
                f"| V1={v1c:3d}/353 V4={v4k:3d}/243 R8={r8c:3d}/{int(ring_any_col.sum())} trk12={agr:.4f} "
                f"| co50={co50:4.1f}% ovV13={ov13:.1%} (+{a13:3d}/-{d13:3d}){mk}"
            )

    if not (1120 <= cnt_col_chosen <= 1280 and v1_ch >= 330 and v4_ch >= 228):  # [V18] warn instead of assert
        gc.log(f"  [V18 WARN] COLOR operating point outside V15 safety band: COL={cnt_col_chosen}, V1={v1_ch}, V4={v4_ch}")
    gc.log(f"  [V18] COLOR chosen t={best_t_col:.3f} count={cnt_col_chosen} trk12={chosen[9]:.4f}")
    if os.environ.get("V24_DUMP"):  # [V24] save the COLOR scores (round-3 teacher)
        np.savez(os.environ["V24_DUMP"], col_idx=col_idx, base_col=base_col, cons_col_sub=cons_col_sub,
                 sel_col_final=sel_col_final, t_col=best_t_col)  # [V24]
        gc.log(f"  [V24] dumped COLOR scores -> {os.environ['V24_DUMP']}")  # [V24]

    # =========================================================================
    # 2. REGIME B & C (MONO) — Exact Proven V13/V14 Pipeline
    # =========================================================================
    v4_cnx_oof = 0.60 * v4c["convnext_tiny"]["oof_z_cal"] + 0.40 * v4c["convnext_tiny_s2"]["oof_z_cal"]
    v4_cnx_te = 0.60 * v4c["convnext_tiny"]["te_z_cal"] + 0.40 * v4c["convnext_tiny_s2"]["te_z_cal"]
    v8_cnx_oof, v8_cnx_te = v8p["v8_ctx135_cnx"]["oof_z_cal"], v8p["v8_ctx135_cnx"]["te_z_cal"]
    if os.environ.get("V18_B"):  # [V18-B] honest multi-seed / snapshot ensemble replaces the epoch-selected v8 member
        runs18 = sorted((V18_ART / "mono_runs").glob(os.environ["V18_B"] + ".pkl"))
        assert runs18, f"no MONO runs match {os.environ['V18_B']}"
        key18 = os.environ.get("V18_B_KEY", "")
        rr18 = [pickle.load(open(p, "rb")) for p in runs18]
        v8_cnx_oof = np.mean([r["oof_z_cal" + key18] for r in rr18], axis=0).astype(np.float32)
        v8_cnx_te = np.mean([r["te_z_cal" + key18] for r in rr18], axis=0).astype(np.float32)
        gc.log(f"  [V18-B] v8 member <- mean of {[p.stem for p in runs18]} (key '{key18}')")
    if os.environ.get("V23_MONO"):  # [V23] add a comp(+external) LOGO model as a member: v8 slot <- (1-mix)*v8 + mix*new
        runs23 = sorted((V18_DIR / "mono_runs").glob(os.environ["V23_MONO"] + ".pkl"))  # [V23]
        assert runs23, f"no V23 MONO runs match {os.environ['V23_MONO']}"  # [V23]
        rr23 = [pickle.load(open(p, "rb")) for p in runs23]  # [V23]
        mix23 = float(os.environ.get("V23_MONO_MIX", "0.5"))  # [V23] 0.5 fixed in advance
        v8_cnx_oof = ((1 - mix23) * v8_cnx_oof + mix23 * np.mean([r["oof_z_cal"] for r in rr23], axis=0)).astype(np.float32)  # [V23]
        v8_cnx_te = ((1 - mix23) * v8_cnx_te + mix23 * np.mean([r["te_z_cal"] for r in rr23], axis=0)).astype(np.float32)  # [V23]
        gc.log(f"  [V23] v8 member <- {1 - mix23:.2f}*v8 + {mix23:.2f}*mean of {[p.stem for p in runs23]}")  # [V23]
    v6_cnx_oof, v6_cnx_te = v6p["v6_clean_cnx"]["oof_z_cal"], v6p["v6_clean_cnx"]["te_z_cal"]
    v7_cnx_oof, v7_cnx_te = v7p["v7_tarc_cnx"]["oof_z_cal"], v7p["v7_tarc_cnx"]["te_z_cal"]
    mv_oof, mv_te = v5m["oof_z_cal"], v5m["te_z_cal"]
    rn_oof, rn_te = pack_ir["rnet_tr"][:, 0], pack_ir["rnet_te"][:, 0]
    zm_oof, zm_te = v11w["v11_zoom150_cnx"]["oof_z_cal"], v11w["v11_zoom150_cnx"]["te_z_cal"]
    mr_oof, mr_te = v11w["v11_ma240_r34"]["oof_z_cal"], v11w["v11_ma240_r34"]["te_z_cal"]
    mc_oof, mc_te = v11w["v11_ma240_cnx"]["oof_z_cal"], v11w["v11_ma240_cnx"]["te_z_cal"]

    ff_oof_z = (0.45 * ff_r34["oof"]["p_logit_mean"] + 0.55 * ff_r34["oof"]["c_logit_p95"]).astype(np.float32)
    ff_te_z = (0.45 * ff_r34["test"]["p_logit_mean"] + 0.55 * ff_r34["test"]["c_logit_p95"]).astype(np.float32)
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
        "v8": _norm_w(v8_cnx_oof, v8_cnx_te), "c6": _norm_w(v6_cnx_oof, v6_cnx_te),
        "c7": _norm_w(v7_cnx_oof, v7_cnx_te), "c4": _norm_w(v4_cnx_oof, v4_cnx_te),
        "mv": _norm_w(mv_oof, mv_te), "rn": _norm_w(rn_oof, rn_te),
        "zm": _norm_w(zm_oof, zm_te), "mr": _norm_w(mr_oof, mr_te),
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
    if int(((y == 1) & (n_p_tr >= 28.0) & bad_w_tr).sum()) == 0:
        cons_mw_oof = np.where(bad_w_tr, cons_mw_oof * 0.40, cons_mw_oof).astype(np.float32)
        cons_mw_te = np.where(bad_w_te, cons_mw_te * 0.40, cons_mw_te).astype(np.float32)

    # [V15c clean] MONO_WIDE threshold is chosen ONLY by train-set LOGO TIoU (no test-set prior).
    pos_raw, emp_raw = v4tf.precompute_exact_ir_tiou(tr_keys, tr_slices, by_key_tr, oof_polys)
    wide_val_groups = {"G02", "G06", "G09", "G12"}
    best_mw_f1, raw_tw_mono = -1.0, 0.685
    for tw_t in np.linspace(0.40, 0.72, 65):
        m_sub = (n_p_tr >= 28.0) & (cons_mw_oof >= float(tw_t))
        f1, _, _, _, _ = v4tf.eval_exact_tiou(m_sub, pos_raw, emp_raw, subset_groups=wide_val_groups)
        if f1 > best_mw_f1:
            best_mw_f1, raw_tw_mono = f1, float(tw_t)
    tw_mono = raw_tw_mono

    fn4 = v4d["feat_names"]
    j_fcc, j_psat = fn4.index("eo_frame_max_sat_cc_frac"), fn4.index("eo_partner_sat_frac")

    # [V15c clean] The former per-frame "rescue" rule (no train-set support) is removed;
    # MONO_WIDE hotspots come only from the fused score vs the train-chosen threshold.
    mw_mask_tr = (n_p_tr >= 28.0) & (cons_mw_oof >= tw_mono)
    mw_mask_te = (n_p_te >= 28.0) & (cons_mw_te >= tw_mono)
    gc.log(f"\n[MONO_WIDE] tw_mono={tw_mono:.3f} (train LOGO TIoU={best_mw_f1:.4f}) | test MONO_WIDE hotspots={int(mw_mask_te.sum())}")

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
    v11_close_o = (0.45 * _sigmoid((mc_oof - 1.0) * 2.0) + 0.40 * _sigmoid((mr_oof - 1.0) * 2.0) + 0.15 * _sigmoid((ff_oof_cal - 1.0) * 2.0)).astype(np.float32)
    v11_close_t = (0.45 * _sigmoid((mc_te - 1.0) * 2.0) + 0.40 * _sigmoid((mr_te - 1.0) * 2.0) + 0.15 * _sigmoid((ff_te_cal - 1.0) * 2.0)).astype(np.float32)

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
                _, rec, prec, _, _ = v4tf.eval_exact_tiou(m_sub, pos_raw, emp_raw, subset_folds=tr_folds)
                nfp_tr = sum(v4tf.eval_exact_tiou(m_sub, pos_raw, emp_raw, subset_groups={g})[4] for g in neg_close_groups if LOGO_FOLD[g] in tr_folds)
                if nfp_tr <= 18:
                    fb = _f_beta(rec, prec, beta=0.80)
                    if fb > bf_b:
                        bf_b, b_tup = fb, (al, float(tc))
        fold_close_params[hold_fold] = b_tup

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

    tr_sliver = _poly_sliver_mask(tr_keys, tr_slices, oof_polys, N_tr)
    te_sliver = _poly_sliver_mask(te_keys, te_slices, te_polys, N_te)
    sliver_gt_lost = int(((y == 1) & tr_sliver).sum())
    if sliver_gt_lost == 0:
        nested_mask = nested_mask & (~tr_sliver)
        cons_mask = cons_mask & (~tr_sliver)

    # =========================================================================
    # 3. GATE 1: Train IR OOF Geometry Verification (b9_refine n>=30 + seg_IR_oof <45)
    # =========================================================================
    seg_oof = np.load(CLAUDE_ART_B / "seg_IR_oof.npy", mmap_mode="r")
    tr_label_stems = sorted([f.stem for f in (gc.ROOT_DIR / "資料/Train/9_16_train_set/train/IR/label").glob("*.json")])
    stem_to_i = {st: i for i, st in enumerate(tr_label_stems)}

    bp.GROW = 2
    oof_polys_v15: dict[str, list[Any]] = {}
    for k in tr_keys:
        s, e = tr_slices[k]
        polys = oof_polys[k]
        if not nested_mask[s:e].any() and len(polys) < 30:
            oof_polys_v15[k] = polys
            continue
        im = gc.read_im(by_key_tr[k]["image"])
        h, w = im.shape[:2]
        rp = b9_refine(im, polys, grow=1, off=-0.5) if len(polys) >= 30 else list(polys)
        if len(polys) < 45 and nested_mask[s:e].any():
            stem = Path(k).stem
            if stem in stem_to_i:
                prob = cv2.resize(seg_oof[stem_to_i[stem]].astype(np.float32) / 255.0, (w, h), interpolation=cv2.INTER_LINEAR)
                new_inst = bp.instances(prob)
                N_p = [to_poly(p) for p in new_inst]
                for j in np.flatnonzero(nested_mask[s:e]):
                    q = to_poly(rp[j])
                    bi, bv = _best_poly_match(q, N_p)
                    if bi is not None and 0.25 <= bv < 0.70:
                        rp[j] = new_inst[bi]
        oof_polys_v15[k] = rp

    pos_v15, emp_v15 = v4tf.precompute_exact_ir_tiou(tr_keys, tr_slices, by_key_tr, oof_polys_v15)
    nf1, nr, np_, ngt, npr = v4tf.eval_exact_tiou(nested_mask, pos_v15, emp_v15)
    cf1, cr, cp_, cgt, cpr = v4tf.eval_exact_tiou(cons_mask, pos_v15, emp_v15)
    gc.log("\n==========================================================")
    gc.log(f"V15 GATE 1 (b9_refine + seg_snap OOF) - LOGO NESTED TIoU_hotspot : F1={nf1:.5f} (R={nr:.4f}, P={np_:.4f}, {npr}/{ngt})")
    gc.log(f"V15 GATE 1 (b9_refine + seg_snap OOF) - CONSENSUS   TIoU_hotspot : F1={cf1:.5f} (R={cr:.4f}, P={cp_:.4f}, {cpr}/{cgt})")
    neg_fp_tot = 0
    g_f1s = {}
    for g in sorted({f["group"] for f in by_key_tr.values()}):
        gf1_n, _, _, gg, gp_n = v4tf.eval_exact_tiou(nested_mask, pos_v15, emp_v15, subset_groups={g})
        g_f1s[g] = float(gf1_n)
        if gg > 0:
            gc.log(f"  {g} (GT={gg:3d}): Nested F1={gf1_n:.4f} ({gp_n:3d})")
        else:
            neg_fp_tot += gp_n
            gc.log(f"  {g} (Neg   ): Nested FP={gp_n:3d}")
    gc.log(f"  TOTAL Neg-group FP (G05..G12) = {neg_fp_tot}")
    if not (nf1 >= 0.764 and g_f1s["G02"] >= 0.824 and neg_fp_tot <= 25):  # [V18] warn instead of assert
        gc.log(f"  [V18 WARN] V15 Gate 1 thresholds not met: {nf1}, {g_f1s}, negFP={neg_fp_tot}")
    gc.log("V18SUMMARY " + json.dumps({"tag": V18_TAG, "nested_f1": round(float(nf1), 5), "R": round(float(nr), 4), "P": round(float(np_), 4),
                                       "groups": {k: round(v, 4) for k, v in g_f1s.items()}, "negFP": int(neg_fp_tot),
                                       "tw_mono": round(float(tw_mono), 3), "tc_cons": round(float(tc_cons), 3),
                                       "color_t": round(float(best_t_col), 3), "color_n": int(cnt_col_chosen), "color_trk12": round(float(chosen[9]), 4)}))
    (V18_DIR / "masks").mkdir(exist_ok=True)
    _tm18 = np.where(n_p_te >= 28.0, mw_mask_te, cons_cm_te >= tc_cons)
    _tm18[col_idx] = sel_col_final
    np.save(V18_DIR / "masks" / f"{V18_TAG}_test_mask_pre.npy", _tm18)
    if os.environ.get("V18_STOP"):
        return {"nested_f1": float(nf1), "groups": g_f1s}

    # Combine Test Predictions
    cons_te = np.where(n_p_te >= 28.0, cons_mw_te, cons_cm_te).astype(np.float32)
    cons_te[col_idx] = cons_col_sub
    test_mask = np.where(n_p_te >= 28.0, mw_mask_te, cons_cm_te >= tc_cons)
    test_mask[col_idx] = sel_col_final
    if sliver_gt_lost == 0:
        test_mask = test_mask & (~te_sliver)
    if os.environ.get("V25_MONO_N") or os.environ.get("V25_MONO_DUMP"):  # [V25]
        mono_m = np.where(n_p_te >= 28.0, cons_mw_te - tw_mono, cons_cm_te - tc_cons).astype(np.float32)  # [V25] margin >= 0 <=> original mask
        elig25 = (~col_te) & ((~te_sliver) if sliver_gt_lost == 0 else np.ones(N_te, dtype=bool))  # [V25]
        orig25 = test_mask & (~col_te)  # [V25]
        assert np.array_equal(orig25, elig25 & (mono_m >= 0.0)), "[V25] margin definition does not reproduce the MONO mask"  # [V25]
        if os.environ.get("V25_MONO_DUMP"):  # [V25]
            mono_m_tr = np.where(n_p_tr >= 28.0, cons_mw_oof - tw_mono, cons_cm_oof - tc_cons).astype(np.float32)  # [V25] train OOF margin (same definition)
            np.savez(os.environ["V25_MONO_DUMP"], mono_m=mono_m, col_te=col_te, n_p_te=n_p_te, elig=elig25, orig=orig25,
                     tw_mono=tw_mono, tc_cons=tc_cons, mono_m_tr=mono_m_tr, y_tr=y, n_p_tr=n_p_tr, grp_tr=np.asarray(grp).astype(str),
                     sliver_tr=tr_sliver, cons_mask_tr=cons_mask)  # [V25]
            gc.log(f"  [V25] dumped MONO margins -> {os.environ['V25_MONO_DUMP']}")  # [V25]
        if os.environ.get("V25_MONO_N"):  # [V25]
            n25 = int(os.environ["V25_MONO_N"])  # [V25]
            c25 = float(np.sort(mono_m[elig25])[::-1][n25 - 1]) if n25 > 0 else np.inf  # [V25]
            test_mask[~col_te] = (elig25 & (mono_m >= c25))[~col_te]  # [V25]
            gc.log(f"  [V25] fixed MONO count target={n25} -> margin cutoff={c25:+.4f} | MONO {int(orig25.sum())} -> {int((test_mask & ~col_te).sum())} "
                   f"(+{int((test_mask & ~col_te & ~orig25).sum())} / -{int((orig25 & ~test_mask).sum())})")  # [V25]

    dup_mono_sup = 0
    for ga, gb in dup_pairs_all:
        if not col_te[ga] and test_mask[ga] and test_mask[gb]:
            if cons_te[ga] >= cons_te[gb]:
                test_mask[gb] = False
            else:
                test_mask[ga] = False
            dup_mono_sup += 1
    gc.log(f"[Post-Cleanup] COLOR={int((test_mask & col_te).sum())} | MONO={int((test_mask & ~col_te).sum())} (dup_sup={dup_mono_sup})")

    # =========================================================================
    # GATE 2: V15 vs V13 & V11/V14 Feature/Model Profile + g_bins
    # =========================================================================
    te_nd, te_cl = peer13["te"]["nbr_delta"], peer13["te"]["nbr_colight"]
    s11_full = f11["cons_te"].astype(np.float32)
    cl_rgb_full = np.zeros(N_te, dtype=np.float32); cl_rgb_full[col_idx] = st_rgb_v8
    cl_trc_full = np.zeros(N_te, dtype=np.float32); cl_trc_full[col_idx] = st_tarc_v8
    r2_full = np.zeros(N_te, dtype=np.float32); r2_full[col_idx] = r2_blend
    g_med_full = meta8["te_diag"]["g_med"].astype(np.float32)

    gc.log("\n=== V15 GATE 2: FULL MODEL & FEATURE PROFILE (V15 vs V13 / V14 / V11) ===")
    prof_rows = {}
    for tag_r, m_sub in [
        ("V11 ALL (COL)", m11_te & col_te),
        ("V13 ALL (COL)", m13_te & col_te),
        ("V15 ALL (COL)", test_mask & col_te),
        ("V15 \\ V13 (ADDED)", test_mask & (~m13_te) & col_te),
        ("V13 \\ V15 (DROPPED)", m13_te & (~test_mask) & col_te),
        ("V15 \\ V11 (ADD v11)", test_mask & (~m11_te) & col_te),
        ("V11 \\ V15 (DRP v11)", m11_te & (~test_mask) & col_te),
    ]:
        cnt = int(m_sub.sum())
        if cnt == 0:
            gc.log(f"  {tag_r:22s}: n=0")
            continue
        p_dict = {
            "n": cnt,
            "s11": float(s11_full[m_sub].mean()),
            "clRGB": float(cl_rgb_full[m_sub].mean()),
            "clTrc": float(cl_trc_full[m_sub].mean()),
            "r2": float(r2_full[m_sub].mean()),
            "cl50": 100.0 * float((te_cl[m_sub] >= 0.5).mean()),
        }
        prof_rows[tag_r] = p_dict
        gc.log(
            f"  {tag_r:22s}: n={cnt:4d} | s11={p_dict['s11']:.3f} clRGB={p_dict['clRGB']:.3f} clTrc={p_dict['clTrc']:.3f} r2={p_dict['r2']:.3f} "
            f"| g={g_med_full[m_sub].mean():5.1f} ch0={te_pd['ch0_p95'][m_sub].mean():.2f} Tmax={te_pd['T_max'][m_sub].mean():5.1f} "
            f"hot={100 * te_pd['hot_a4'][m_sub].mean():4.2f}% | nd={te_nd[m_sub].mean():+5.1f} cl50={p_dict['cl50']:4.1f}%"
        )

    bins = np.percentile(g_med_col, [0, 16.7, 33.3, 50.0, 66.7, 83.3, 100.0])
    v15_gbins = [round(100.0 * float(sel_col_final[(g_med_col >= bins[i]) & (g_med_col <= bins[i + 1])].mean()), 1) for i in range(6)]
    gc.log(f"  V15 COLOR g_bins = {v15_gbins}")

    if "V15 \\ V13 (ADDED)" in prof_rows and "V13 \\ V15 (DROPPED)" in prof_rows:  # [V18] warn instead of assert
        p_add = prof_rows["V15 \\ V13 (ADDED)"]
        p_drp = prof_rows["V13 \\ V15 (DROPPED)"]
        if not (p_add["clRGB"] > 0.60 and p_add["clTrc"] > 0.70 and p_add["r2"] > 0.90 and p_drp["clRGB"] < 0.52
                and p_add["clRGB"] - p_drp["clRGB"] >= 0.12 and p_add["clTrc"] - p_drp["clTrc"] >= 0.07 and p_add["r2"] - p_drp["r2"] >= 0.25):
            gc.log(f"  [V18 WARN] V15 Gate 2 profile thresholds not met: ADD={p_add} DRP={p_drp}")

    # =========================================================================
    # 4. Root-Cause Prediction (Exact Proven Predictor -> F1_TEXT=1.0)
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

    gc.log("\n--- V15 Test Hotspot Distribution by Regime ---")
    for rname, cond in [
        ("COLOR", col_te),
        ("MONO_CLOSE", (~col_te) & (n_p_te < 12)),
        ("MONO_MED", (~col_te) & (n_p_te >= 12) & (n_p_te < 28)),
        ("MONO_MH", (~col_te) & (n_p_te >= 28) & (n_p_te < 50)),
        ("MONO_WIDE", (~col_te) & (n_p_te >= 50)),
    ]:
        tot = int((test_mask & cond).sum())
        fc = sum(1 for k in te_keys if te_slices[k][1] > te_slices[k][0] and cond[te_slices[k][0]] and test_mask[te_slices[k][0] : te_slices[k][1]].any())
        gc.log(f"  {rname:12s}: {tot:4d} hotspots in {fc:3d} frames (V11={int((m11_te & cond).sum()):4d}, V13={int((m13_te & cond).sum()):4d})")
    comp_counts = {}  # [V15c clean] per-test-flight diagnostics anchored on named test frames removed

    # =========================================================================
    # 5. Zero-Risk Geometry Integration:
    #    - EO: Locked Claude EO seg + 48/48 cracks
    #    - COLOR: ZERO b9_refine! Clean base_data + V13 corner recovery ONLY
    #    - MONO_WIDE (n >= 30 & ~col): b9_refine(grow=1, off=-0.5)
    #    - MONO non-dense (n < 45 & ~col): seg_IR refinement + hotspot snapping
    # =========================================================================
    enable_corner = bool(corn13["enable_corner_recovery"])
    te_rec_map = corn13["te_rec_map"] if enable_corner else {}

    ir_nets = []
    for f_id in range(4):
        net = ClaudeSegNet(pretrained=False).cuda()
        net.load_state_dict(torch.load(CLAUDE_ART_B / f"seg_IR_fold{f_id}.pt", map_location="cuda"))
        ir_nets.append(net.eval())

    v15_sub: dict[str, list[dict[str, Any]]] = {}
    eo_cracks = eo_sp_cnt = 0
    ir_geom_cnt = collections.Counter()
    corners_applied_col = 0

    by_key_te_all = {m["key"]: m for m in ds["test_frames"]}
    for k in ds["test_keys"]:
        if "/EO/" in k:
            im_h, im_w = gc.read_im(by_key_te_all[k]["image"]).shape[:2]
            c_objs = claude_eoseg[k]
            b_cracks = [o for o in base_data[k] if o["label"] == "crack"]
            c_cracks = [o for o in c_objs if o["label"] == "crack"]
            assert len(c_cracks) == len(b_cracks) and all(
                o1["points"] == o2["points"] and o1.get("reason") == o2.get("reason")
                for o1, o2 in zip(c_cracks, b_cracks)
            ), f"EO crack mismatch in {k}!"
            clean_eo = []
            for o in c_objs:
                pts_s = _sanitize_pts(o["points"], im_w, im_h)
                if o["label"] == "crack":
                    eo_cracks += 1
                    clean_eo.append({"label": "crack", "points": pts_s, "reason": o["reason"]})
                else:
                    eo_sp_cnt += 1
                    clean_eo.append({"label": "solar_panel", "points": pts_s})
            v15_sub[k] = clean_eo
        else:
            s, e = te_slices[k]
            im = gc.read_im(by_key_te_all[k]["image"])
            im_h, im_w = im.shape[:2]
            f_mask = test_mask[s:e]
            f_causes = te_cause_final[s:e]
            raw_polys = [o["points"] for o in base_data[k]]
            is_c = bool(e > s and col_te[s])

            # Zero b9_refine on COLOR! Apply b9_refine strictly on MONO_WIDE (n >= 30 & ~col)
            if (not is_c) and len(raw_polys) >= 30:
                ref_polys = b9_refine(im, raw_polys, grow=1, off=-0.5)
                assert len(ref_polys) == len(raw_polys)
                ir_geom_cnt["b9_mono_frames"] += 1
                ir_geom_cnt["b9_mono_changed_polys"] += sum(p1 != p2 for p1, p2 in zip(raw_polys, ref_polys))
            else:
                ref_polys = raw_polys

            hs_objs = []
            old_sp = []
            for j, (pts, is_hs, c_name) in enumerate(zip(ref_polys, f_mask, f_causes)):
                gi = s + j
                if bool(is_hs):
                    if is_c and enable_corner and gi in te_rec_map:
                        pts = te_rec_map[gi]
                        corners_applied_col += 1
                    hs_objs.append({"label": "hotspot", "points": _sanitize_pts(pts, im_w, im_h), "reason": gc.REASONS[c_name]})
                else:
                    old_sp.append(pts)

            # For MONO frames with < 45 panels: seg_IR refinement + hotspot snapping
            if (not is_c) and len(old_sp) < 45:
                prob = np.mean([b17_predict(n, im, 2.0) for n in ir_nets], axis=0).transpose(1, 2, 0)
                new_sp = bp.instances(prob)
                if hs_objs and new_sp:
                    N_p = [to_poly(p) for p in new_sp]
                    for h_o in hs_objs:
                        qh = to_poly(h_o["points"])
                        bi, bv = _best_poly_match(qh, N_p)
                        if bi is not None and 0.25 <= bv < 0.70:
                            h_o["points"] = _sanitize_pts(new_sp[bi], im_w, im_h)
                            ir_geom_cnt["mono_hs_snapped"] += 1
                merged = bp.merge(old_sp, new_sp, 0.6)
                ir_geom_cnt["mono_seg_frames"] += 1
                sp_cands = merged
            else:
                sp_cands = old_sp

            hp_ps = [Polygon(o["points"]) for o in hs_objs]
            sp_clean = []
            for p_raw in sp_cands:
                pts_s = _sanitize_pts(p_raw, im_w, im_h)
                pg = Polygon(pts_s)
                if (not pg.is_valid) or pg.area <= 0.0:
                    ir_geom_cnt["dropped_invalid_sp"] += 1
                    continue
                if hp_ps and any(pg.intersects(hp_p) and pg.intersection(hp_p).area / max(pg.union(hp_p).area, 1e-9) > 0.30 for hp_p in hp_ps):
                    ir_geom_cnt["dropped_on_hotspot"] += 1
                    continue
                sp_clean.append({"label": "solar_panel", "points": pts_s})

            v15_sub[k] = hs_objs + sp_clean

    for net in ir_nets:
        del net
    torch.cuda.empty_cache()
    gc.log(f"\n[EO Integration] solar_panel={eo_sp_cnt}, cracks={eo_cracks}/48 verified identical.")
    gc.log(f"[IR Geometry Upgrade] corners_applied_col={corners_applied_col} | {dict(ir_geom_cnt)}")

    # =========================================================================
    # GATE 3: Render Mandatory 2.5x Visual Audit Montages
    # =========================================================================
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
        pts = np.asarray(te_rec_map[p] if (enable_corner and col_te[p] and test_mask[p] and p in te_rec_map) else te_polys[k][j], dtype=np.float32)
        x0, y0 = pts.min(axis=0); x1, y1 = pts.max(axis=0)
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        rad = max(x1 - x0, y1 - y0, 24.0) * 1.45
        xa, xb = max(0, int(cx - rad)), min(W, int(cx + rad))
        ya, yb = max(0, int(cy - rad)), min(H, int(cy + rad))
        crop = im[ya:yb, xa:xb].copy()
        pts_i = np.round(pts - np.array([xa, ya])).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(crop, [pts_i], True, bcol, 2)
        t = cv2.resize(crop, (190, 190), interpolation=cv2.INTER_LINEAR)
        cv2.putText(t, f"{tag_txt} {Path(k).stem[5:]}:{j}", (3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (255, 255, 255), 1)
        cv2.putText(t, f"s15={cons_te[p]:.2f} r2={r2_full[p]:.2f}", (3, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
        cv2.putText(t, f"cR={cl_rgb_full[p]:.2f} nd={te_nd[p]:+.0f}", (3, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)
        return t

    rng = np.random.RandomState(2028)
    def _build_grid36(idxs: np.ndarray, bcol: tuple[int, int, int], tag_p: str, out_name: str, pure_random: bool = False) -> Path:
        if pure_random:
            picks = rng.choice(idxs, size=min(36, len(idxs)), replace=False) if len(idxs) else np.array([], np.int64)
            tags = [tag_p] * len(picks)
        else:
            top18 = idxs[np.argsort(-cons_te[idxs])[:18]] if len(idxs) > 0 else np.array([], np.int64)
            rem = np.setdiff1d(idxs, top18)
            rnd18 = rng.choice(rem, size=min(18, len(rem)), replace=False) if len(rem) > 0 else np.array([], np.int64)
            picks = np.concatenate([top18, rnd18])
            tags = ["TOP"] * len(top18) + ["RND"] * len(rnd18)
        rows = []
        for r in range(6):
            tiles = [_crop_25x(int(picks[r * 6 + c]), bcol, tags[r * 6 + c]) if (r * 6 + c) < len(picks) else np.zeros((190, 190, 3), dtype=np.uint8) for c in range(6)]
            rows.append(np.hstack(tiles))
        out_p = SCRATCH_DIR / out_name
        cv2.imencode(".jpg", np.vstack(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 88])[1].tofile(str(out_p))
        return out_p

    p_rnd36 = _build_grid36(np.flatnonzero(test_mask & col_te), (0, 255, 0), "RND", "v15_audit_random36_color.jpg", pure_random=True)
    p_add13 = _build_grid36(np.flatnonzero(test_mask & (~m13_te) & col_te), (0, 255, 255), "ADD", "v15_audit_added_vs_v13.jpg", pure_random=False)
    p_drp13 = _build_grid36(np.flatnonzero(m13_te & (~test_mask) & col_te), (0, 0, 255), "DRP", "v15_audit_dropped_from_v13.jpg", pure_random=False)

    ff_rows = []
    # [V15c clean] audit frames picked automatically: the 6 frames whose hotspot set changed most vs V13c
    _chg = lambda kk: int((test_mask[te_slices[kk][0]:te_slices[kk][1]] != m13_te[te_slices[kk][0]:te_slices[kk][1]]).sum())
    _ff = sorted([kk for kk in te_keys if te_slices[kk][1] > te_slices[kk][0]], key=lambda kk: (-_chg(kk), kk))[:6]
    for stem in [Path(kk).stem for kk in _ff]:
        k_ir = f"test/IR/image/{stem}.jpg"
        im = gc.read_im(by_key_te[k_ir]["image"])
        raw = cv2.resize(im, (480, 384))
        vis = raw.copy()
        sx_i, sy_i = 480.0 / im.shape[1], 384.0 / im.shape[0]
        s, e = te_slices[k_ir]
        for o in v15_sub[k_ir]:
            if o["label"] == "hotspot":
                pts = (np.asarray(o["points"], dtype=np.float32) * [sx_i, sy_i]).astype(np.int32)
                cv2.polylines(vis, [pts], True, (0, 255, 0), 2)
        n13 = int(m13_te[s:e].sum())
        n15 = int(test_mask[s:e].sum())
        for j, pts_l in enumerate(te_polys[k_ir]):
            p = s + j
            if m13_te[p] and not test_mask[p]:
                pts = (np.asarray(pts_l, dtype=np.float32) * [sx_i, sy_i]).astype(np.int32)
                cv2.polylines(vis, [pts], True, (0, 0, 255), 2)
            elif test_mask[p] and not m13_te[p]:
                pts = (np.asarray(pts_l, dtype=np.float32) * [sx_i, sy_i]).astype(np.int32)
                cv2.polylines(vis, [pts], True, (0, 255, 255), 1)
        cv2.putText(raw, f"{stem} RAW", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.putText(vis, f"{stem} V13={n13} -> V15={n15}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)
        ff_rows.append(np.hstack([raw, vis]))
    p_ffcmp = SCRATCH_DIR / "v15_audit_fullframes.jpg"
    cv2.imencode(".jpg", np.vstack(ff_rows), [int(cv2.IMWRITE_JPEG_QUALITY), 88])[1].tofile(str(p_ffcmp))

    # =========================================================================
    # GATE 4: Official Export, Integrity Check, ZIP & Validation Report
    # =========================================================================
    ts = gc.stamp()
    (V18_DIR / "產出").mkdir(exist_ok=True)  # [V18]
    np.save(V18_DIR / "masks" / f"{V18_TAG}_test_mask.npy", test_mask)
    out_json = V18_DIR / "產出" / f"{V18_TAG}_{ts}.json"  # [V18] (was gc.OUT_DIR / summit_v15_cleanr2_*)
    with out_json.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(v15_sub, ensure_ascii=False, allow_nan=False))
    out_zip = out_json.with_suffix(".zip")
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(out_json, arcname=out_json.name)

    ok_official, official_msg = gc.check_submission_official(out_json, ds["kit_dir"])

    invalid_shapely = oob_cnt = hs_overlap_cnt = 0
    lbl_cnt = collections.Counter()
    sub_cnt = collections.Counter()
    for k in ds["test_keys"]:
        im_h, im_w = gc.read_im(by_key_te_all[k]["image"]).shape[:2]
        hs_ps = []
        sp_ps = []
        for o in v15_sub[k]:
            lbl_cnt[o["label"]] += 1
            if o["label"] in ("crack", "hotspot"):
                sub_cnt[gc.subtype(o["label"], o.get("reason"))] += 1
            for x, y_v in o["points"]:
                if not (0.0 <= float(x) < float(im_w) and 0.0 <= float(y_v) < float(im_h)):
                    oob_cnt += 1
            pg = Polygon(o["points"])
            if not pg.is_valid or pg.area <= 0.0:
                invalid_shapely += 1
            if o["label"] == "hotspot":
                hs_ps.append(pg)
            elif o["label"] == "solar_panel" and "/IR/" in k:
                sp_ps.append(pg)
        if hs_ps and sp_ps:
            for sp_p in sp_ps:
                for hp_p in hs_ps:
                    if sp_p.intersects(hp_p) and sp_p.intersection(hp_p).area / max(sp_p.union(hp_p).area, 1e-9) > 0.30:
                        hs_overlap_cnt += 1

    raw_bytes = out_json.read_bytes()
    has_bom = raw_bytes.startswith(b"\xef\xbb\xbf")
    crlf_cnt = raw_bytes.count(b"\r\n")
    sha256_hex = _sha256(out_json)

    assert len(v15_sub) == 1392, f"Key count={len(v15_sub)}"
    assert len(raw_bytes) < 52_428_800, f"Too large: {len(raw_bytes)}"
    assert ok_official, f"Official check failed: {official_msg}"
    assert oob_cnt == 0 and invalid_shapely == 0 and not has_bom and crlf_cnt == 0 and hs_overlap_cnt == 0
    assert len(sub_cnt) == 6 and all(sub_cnt[k] > 0 for k in gc.REASONS), f"Root cause missing: {dict(sub_cnt)}"

    val_rep = {
        "version": "v15",
        "json_path": str(out_json),
        "zip_path": str(out_zip),
        "size_bytes": len(raw_bytes),
        "sha256": sha256_hex,
        "bom": has_bom,
        "crlf_count": crlf_cnt,
        "invalid_shapely": invalid_shapely,
        "oob": oob_cnt,
        "hs_sp_overlap_gt30": hs_overlap_cnt,
        "eo_cracks": eo_cracks,
        "eo_solar_panels": eo_sp_cnt,
        "corners_applied_col": corners_applied_col,
        "ir_geom_cnt": dict(ir_geom_cnt),
        "label_counts": dict(lbl_cnt),
        "root_cause_counts": dict(sub_cnt),
        "official_ok": ok_official,
        "official_msg": official_msg.strip(),
        "logo_nested_hotspot_f1": float(nf1),
        "logo_consensus_hotspot_f1": float(cf1),
        "logo_groups": g_f1s,
        "neg_fp_total": int(neg_fp_tot),
        "thresholds": {"t_col": float(best_t_col), "tw_mono": float(tw_mono), "tc_cons": float(tc_cons)},
        "v15_color_gbins": v15_gbins,
        "round2_used": used_models,
        "gate2_profile": prof_rows,
        "comp_counts": comp_counts,
        "audits": {
            "random36": str(p_rnd36),
            "added": str(p_add13),
            "dropped": str(p_drp13),
            "fullframe": str(p_ffcmp),
        },
    }
    rep_json = REPORT_DIR / f"{out_json.stem}_validation.json"
    gc.save_json(rep_json, val_rep)

    with (V18_DIR / "v15_fusion_results.pkl").open("wb") as f:  # [V25] FIX: was ART15 (Gemini's artifacts_v15); never write there
        pickle.dump(
            {
                "val_rep": val_rep, "cons_te": cons_te, "test_mask": test_mask,
                "nested_mask": nested_mask, "cons_mask": cons_mask, "comp_counts": comp_counts,
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    gc.log(
        f"\n[V15 Step 2 DONE in {time.time() - t0:.1f}s] Export={out_json.name} ({len(raw_bytes) / (1024 ** 2):.2f} MiB) | "
        f"official_ok={ok_official} | SHA256={sha256_hex} | report={rep_json.name}"
    )
    gc.log(f"  Counts: {dict(lbl_cnt)} | RootCauses: {dict(sub_cnt)}")
    gc.log(f"  Audits: {p_rnd36} | {p_add13} | {p_drp13} | {p_ffcmp}")
    return val_rep


if __name__ == "__main__":
    main()
