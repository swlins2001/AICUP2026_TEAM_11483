"""V9 Step A2: Re-score Clean Models on Fake-Ring-Free Tensors + Train Orthogonal V9-Ctx135-ResNet34."""
from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCH_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache", "torch"))

import argparse
import collections
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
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
import v4_train_cnn as v4cnn
import v5_train_maxvit as v5mv
import v6_score_and_train as v6st
import v8_train_ctx_models as v8t

ART4 = CODE_DIR / "artifacts_v4"
ART5 = CODE_DIR / "artifacts_v5"
ART6 = CODE_DIR / "artifacts_v6"
ART7 = CODE_DIR / "artifacts_v7"
ART8 = CODE_DIR / "artifacts_v8"
ART9 = CODE_DIR / "artifacts_v9"
ART9.mkdir(parents=True, exist_ok=True)
LOGO_FOLD = v4cnn.LOGO_FOLD


def debias_q92(cz: np.ndarray, g_med_c: np.ndarray) -> np.ndarray:
    """Smooth 6-bin brightness-conditioned (q50, q92) normalization on Test COLOR."""
    bins = [(0, 110), (110, 145), (145, 175), (175, 200), (200, 220), (220, 260)]
    ctrs = [85.0, 128.0, 160.0, 187.5, 210.0, 235.0]
    q50s, q92s = [], []
    for lo, hi in bins:
        m = (g_med_c >= lo) & (g_med_c < hi)
        if int(m.sum()) >= 20:
            q50s.append(float(np.percentile(cz[m], 50.0)))
            q92s.append(float(np.percentile(cz[m], 92.0)))
        else:
            q50s.append(float(np.percentile(cz, 50.0)))
            q92s.append(float(np.percentile(cz, 92.0)))
    q50_i = np.interp(g_med_c, ctrs, q50s)
    q92_i = np.interp(g_med_c, ctrs, q92s)
    return ((cz - q50_i) / np.maximum(q92_i - q50_i, 0.50)).astype(np.float32)


def _col_diag_both(
    z_col: np.ndarray,
    col_idx: np.ndarray,
    g_med_c: np.ndarray,
    n_te: int,
    strict_tracks: list[list[int]],
    wide_tracks: list[list[int]],
) -> dict[str, Any]:
    has_t = np.zeros(n_te, dtype=bool)
    for gl in strict_tracks:
        if len(gl) > 1:
            has_t[gl] = True
    hc = has_t[col_idx]
    bins = [(0, 110), (110, 145), (145, 175), (175, 200), (200, 220), (220, 260)]

    q50, q92 = float(np.percentile(z_col, 50.0)), float(np.percentile(z_col, 92.0))
    zn_raw = (z_col - q50) / max(q92 - q50, 0.50)
    zn_deb = debias_q92(z_col, g_med_c)

    res = {}
    for tag, z in (("raw", zn_raw), ("deb", zn_deb)):
        top1200 = np.argsort(z)[-1200:]
        in_t = np.zeros(n_te, dtype=bool)
        in_t[col_idx[top1200]] = True
        ts_t, _ = gm._compute_loo_track_means(in_t.astype(np.float32), strict_tracks, wide_tracks)
        agree = float(ts_t[col_idx][in_t[col_idx] & hc].mean()) if int((in_t[col_idx] & hc).sum()) > 0 else 0.0
        sel = np.zeros(len(z), dtype=bool)
        sel[top1200] = True
        gd = [round(100.0 * float((sel & (g_med_c >= lo) & (g_med_c < hi)).sum()) / max(int(((g_med_c >= lo) & (g_med_c < hi)).sum()), 1), 1) for lo, hi in bins]
        res[f"{tag}_agree"] = agree
        res[f"{tag}_gbins"] = gd
    return res


def rescore_clean_models(
    val_t8: np.ndarray,
    col_t8: np.ndarray,
    val_t4: np.ndarray,
    col_t4: np.ndarray,
    y_val: np.ndarray,
    val_fold_logo: np.ndarray,
    col_idx: np.ndarray,
    g_med_c: np.ndarray,
    n_te: int,
    strict_tracks: list[list[int]],
    wide_tracks: list[list[int]],
    device: str,
) -> dict[str, dict[str, Any]]:
    specs = [
        ("v8_ctx135_cnx", ART8 / "v8_ctx135_cnx_fold{}.pt", lambda: v4cnn.V4VisionNet("convnext_tiny.in12k_ft_in1k", pretrained=False), 128, True),
        ("v6_clean_cnx",  ART6 / "v6_clean_cnx_fold{}.pt",  lambda: v4cnn.V4VisionNet("convnext_tiny.in12k_ft_in1k", pretrained=False), 128, False),
        ("v7_tarc_cnx",   ART7 / "v7_tarc_cnx_fold{}.pt",   lambda: v4cnn.V4VisionNet("convnext_tiny.in12k_ft_in1k", pretrained=False), 128, False),
        ("v5_maxvit",     ART5 / "maxvit_fold{}.pt",        lambda: v5mv.V5MaxViTNet(pretrained=False), 64, False),
    ]
    out: dict[str, dict[str, Any]] = {}
    folds_val = sorted(set(int(f) for f in val_fold_logo))
    for name, ck_pat, net_fn, bs, is_ctx135 in specs:
        t0 = time.time()
        vt = val_t8 if is_ctx135 else val_t4
        ct = col_t8 if is_ctx135 else col_t4
        inf_fn = v8t.infer_ctx135_array if is_ctx135 else v6st.infer_u8_array

        val_z = np.zeros(len(vt), dtype=np.float32)
        col_z = np.zeros(len(ct), dtype=np.float32)
        col_c = np.zeros((len(ct), len(gc.IR_CAUSES)), dtype=np.float32)
        for fold in range(4):
            ck = torch.load(Path(str(ck_pat).format(fold)), map_location="cpu", weights_only=False)
            net = net_fn().to(device)
            net.load_state_dict({k: v.float() for k, v in ck["state"].items()})
            if fold in folds_val:
                vm = np.flatnonzero(val_fold_logo == fold)
                vz, _ = inf_fn(net, vt[vm], device, batch_size=bs)
                val_z[vm] = vz
            cz, cc = inf_fn(net, ct, device, batch_size=bs)
            col_z += cz / 4.0
            col_c += cc / 4.0
            del net
            torch.cuda.empty_cache()

        raw_ap = float(average_precision_score(y_val, val_z))
        dg = _col_diag_both(col_z, col_idx, g_med_c, n_te, strict_tracks, wide_tracks)
        gc.log(
            f"[V9 CleanRescore {name:14s}] SynVal_rawAP={raw_ap:.4f} | "
            f"Top1200_agree: raw={dg['raw_agree']:.4f} -> debiased={dg['deb_agree']:.4f} | "
            f"deb_gbins={dg['deb_gbins']} ({time.time()-t0:.1f}s)"
        )
        out[name] = {"val_z": val_z, "col_z": col_z, "col_c": col_c, "raw_val_ap": raw_ap, "col_diag": dg}
    return out


def main(refresh: bool = False) -> dict[str, Any]:
    out_path = ART9 / "v9_model_preds.pkl"
    if out_path.exists() and not refresh:
        gc.log(f"Reusing cached {out_path.name}")
        with out_path.open("rb") as f:
            return pickle.load(f)

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with (gc.ART_DIR / "features_IR_v1.pkl").open("rb") as f:
        pack_ir = pickle.load(f)
    with (gc.ART_DIR / "flight_graphs_v1.pkl").open("rb") as f:
        graphs = pickle.load(f)
    with (ART4 / "v4_ir_data.pkl").open("rb") as f:
        v4d = pickle.load(f)
    with (ART8 / "v8_ctx135_meta.pkl").open("rb") as f:
        meta8 = pickle.load(f)
    with (ART9 / "v9_tarc_meta.pkl").open("rb") as f:
        meta9 = pickle.load(f)

    tr_t8 = np.load(ART8 / "v8_ctx135_tr.npy", mmap_mode="r")
    te_t8 = np.load(ART8 / "v8_ctx135_te.npy", mmap_mode="r")
    col_t8 = np.load(ART9 / "v9_col_ctx135.npy", mmap_mode="r")
    val_t8 = np.load(ART9 / "v9_val_ctx135.npy", mmap_mode="r")
    col_t4 = np.load(ART9 / "v9_col_tarc_128x80.npy", mmap_mode="r")
    val_t4 = np.load(ART9 / "v9_val_tarc_128x80.npy", mmap_mode="r")

    y_val = meta9["y_val"].astype(np.int32)
    val_fold_logo = np.array([LOGO_FOLD[str(g)] for g in meta9["groups_val"]], dtype=np.int32)
    col_idx = meta9["col_idx"]
    g_med_c = meta9["col_diag"]["g_med"]
    g_ir = graphs["IR"]

    gc.log("=== V9 Step A2.1: Re-scoring 4 Proven Models on Fake-Ring-Free V9 Tensors ===")
    rescored = rescore_clean_models(
        val_t8=val_t8, col_t8=col_t8, val_t4=val_t4, col_t4=col_t4,
        y_val=y_val, val_fold_logo=val_fold_logo,
        col_idx=col_idx, g_med_c=g_med_c, n_te=len(te_t8),
        strict_tracks=g_ir["te_tracks_strict"], wide_tracks=g_ir["te_tracks_wide"],
        device=device,
    )

    gc.log("\n=== V9 Step A2.2: Training Orthogonal 4-Fold LOGO V9-Ctx135-ResNet34 ===")
    y = pack_ir["y_anom"].astype(np.int32)
    grp = pack_ir["row_groups"]
    fold_logo = np.array([LOGO_FOLD[str(g)] for g in grp], dtype=np.int32)
    ir_cause_map = {gc.CAUSES.index(c): i for i, c in enumerate(gc.IR_CAUSES)}
    y_c_all = pack_ir["matched_cause"]
    cause_local = np.array([ir_cause_map.get(int(c), -1) if y[i] == 1 else -1 for i, c in enumerate(y_c_all)], dtype=np.int64)
    j_r995 = v4d["feat_names"].index("r_p995")
    hard_neg = (y == 0) & (v4d["F_tr"][:, j_r995] > 3.2)
    adj_to_pos = meta8["adj_to_pos"].astype(bool)
    hard_neg_all = hard_neg | adj_to_pos

    # Train V9-Ctx135-ResNet34 (save checkpoints under artifacts_v9/ via monkey-patched ART8? Use explicit train loop or redirect!)
    old_art8 = v8t.ART8
    v8t.ART8 = ART9
    try:
        m_r34 = v8t.train_ctx135_model(
            tag="V9-Ctx135-R34",
            backbone_name="resnet34.a1_in1k",
            ckpt_prefix="v9_ctx135_r34",
            epochs=10,
            lr_backbone=2.0e-4,
            lr_head=6.0e-4,
            batch_size=64,
            seed_base=20261231,
            tensors_tr=tr_t8, tensors_te=te_t8, val_tens=val_t8,
            y=y, cause_local=cause_local, grp=grp, fold_logo=fold_logo,
            hard_neg_all=hard_neg_all, adj_to_pos=adj_to_pos,
            y_val=y_val, val_fold_logo=val_fold_logo,
            col_idx=col_idx, g_med_col=g_med_c,
            te_slices=pack_ir["te_slices"], te_keys=pack_ir["te_keys"],
            strict_tracks=g_ir["te_tracks_strict"], wide_tracks=g_ir["te_tracks_wide"],
            device=device, refresh=refresh,
        )
    finally:
        v8t.ART8 = old_art8

    # Re-score V9-Ctx135-ResNet34 on clean brightness-matched v9_col_ctx135 & v9_val_ctx135!
    col_z_clean = np.zeros(len(col_t8), dtype=np.float32)
    col_c_clean = np.zeros((len(col_t8), len(gc.IR_CAUSES)), dtype=np.float32)
    val_z_clean = np.zeros(len(val_t8), dtype=np.float32)
    folds_val = sorted(set(int(f) for f in val_fold_logo))
    for fold in range(4):
        ck = torch.load(ART9 / f"v9_ctx135_r34_fold{fold}.pt", map_location="cpu", weights_only=False)
        net = v4cnn.V4VisionNet("resnet34.a1_in1k", pretrained=False).to(device)
        net.load_state_dict({k: v.float() for k, v in ck["state"].items()})
        if fold in folds_val:
            vm = np.flatnonzero(val_fold_logo == fold)
            val_z_clean[vm], _ = v8t.infer_ctx135_array(net, val_t8[vm], device, batch_size=128)
        cz, cc = v8t.infer_ctx135_array(net, col_t8, device, batch_size=128)
        col_z_clean += cz / 4.0
        col_c_clean += cc / 4.0
        del net
        torch.cuda.empty_cache()

    raw_val_ap_r34 = float(average_precision_score(y_val, val_z_clean))
    dg_r34 = _col_diag_both(col_z_clean, col_idx, g_med_c, len(te_t8), g_ir["te_tracks_strict"], g_ir["te_tracks_wide"])
    m_r34["val_z_clean"] = val_z_clean
    m_r34["col_z_clean"] = col_z_clean
    m_r34["col_c_clean"] = col_c_clean
    m_r34["raw_val_ap_clean"] = raw_val_ap_r34
    m_r34["col_diag_clean"] = dg_r34
    gc.log(
        f"[V9-Ctx135-R34 CleanRescore] SynVal_rawAP={raw_val_ap_r34:.4f} | "
        f"Top1200_agree: raw={dg_r34['raw_agree']:.4f} -> debiased={dg_r34['deb_agree']:.4f} | deb_gbins={dg_r34['deb_gbins']}"
    )

    out = {"rescored": rescored, "v9_ctx135_r34": m_r34}
    tmp = out_path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, out_path)
    gc.log(f"\nV9 Step A2 finished cleanly in {time.time()-t0:.1f}s -> {out_path}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    main(refresh=args.refresh)
