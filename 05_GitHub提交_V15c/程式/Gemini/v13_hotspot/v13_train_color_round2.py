"""V13 Step 2: Super-Teacher + Round-2 Native-COLOR Cross-Fitted Self-Training (RGB EffNet-B2 + 6-Ch ConvNeXt-Tiny)."""
from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCH_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache", "torch"))

import argparse
import glob
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from sklearn.metrics import roc_auc_score

# Compatibility shim for unpickling numpy 2.x arrays under numpy 1.26.x (strictly after cv2/torch/sklearn imports!)
try:
    import numpy._core.numeric  # noqa: F401
except ImportError:
    sys.modules["numpy._core"] = np.core
    sys.modules["numpy._core.numeric"] = np.core.numeric
    sys.modules["numpy._core.multiarray"] = np.core.multiarray
    _sys_umath = getattr(np.core, "umath", None)
    if _sys_umath is not None:
        sys.modules["numpy._core.umath"] = _sys_umath


def _load_effnet_safetensors(model: nn.Module, model_name: str = "efficientnet_b2.ra_in1k") -> None:
    cands = sorted(glob.glob(os.path.join(os.environ.get("HF_HUB_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")), f"models--timm--{model_name}", "snapshots", "*", "model.safetensors")))
    if not cands:
        raise FileNotFoundError(f"Offline cached safetensors not found for {model_name}")
    sd = load_file(cands[-1])
    sd_f = {k: v for k, v in sd.items() if not k.startswith("classifier.")}
    res = model.load_state_dict(sd_f, strict=False)
    assert len(res.unexpected_keys) == 0, f"Unexpected keys: {res.unexpected_keys}"


def _load_convnext6_safetensors(backbone: nn.Module, model_name: str = "convnext_tiny.in12k_ft_in1k") -> None:
    cands = sorted(glob.glob(os.path.join(os.environ.get("HF_HUB_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")), f"models--timm--{model_name}", "snapshots", "*", "model.safetensors")))
    if not cands:
        raise FileNotFoundError(f"Offline cached safetensors not found for {model_name}")
    sd = load_file(cands[-1])
    mapped: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k.startswith("head."):
            continue
        nk = k
        if nk.startswith("stem.0."):
            nk = "stem_0." + nk[7:]
        elif nk.startswith("stem.1."):
            nk = "stem_1." + nk[7:]
        elif nk.startswith("stages."):
            parts = nk.split(".")
            nk = f"stages_{parts[1]}." + ".".join(parts[2:])
        if nk == "stem_0.weight":
            v = torch.cat([v, v], dim=1) * 0.5
        mapped[nk] = v
    backbone.load_state_dict(mapped, strict=True)

CODE_DIR = Path(__file__).resolve().parents[1]
V4_DIR = CODE_DIR / "v4_hotspot"
V8_DIR = CODE_DIR / "v8_hotspot"
V11_DIR = CODE_DIR / "v11_hotspot"
V12_DIR = CODE_DIR / "v12_hotspot"
for _p in (str(CODE_DIR), str(V4_DIR), str(V8_DIR), str(V11_DIR), str(V12_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

import gemini_common as gc
import gemini_models as gm
from v12_train_colordom_models import DualPoolColorDomNet

ART8 = CODE_DIR / "artifacts_v8"
ART11 = CODE_DIR / "artifacts_v11"
ART12 = CODE_DIR / "artifacts_v12"
ART13 = CODE_DIR / "artifacts_v13"
ART13.mkdir(parents=True, exist_ok=True)
CLAUDE_ART_B = gc.ROOT_DIR / "程式" / "Claude_branch_b" / "artifacts_b"  # [整理 2026-11-29] moved from 產出/Claude/branch_b



def _sigmoid(z: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))).astype(np.float32)


def _load_sub_mask(pat: str, te_keys: list[str], te_slices: dict[str, tuple[int, int]], n_te: int) -> np.ndarray:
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


def evaluate_color_stream(
    name: str,
    sc: np.ndarray,
    col_idx: np.ndarray,
    n_te: int,
    trks12: list[list[int]],
    hc_col: np.ndarray,
    m1_col: np.ndarray,
    m4_col: np.ndarray,
    ring_col: np.ndarray,
    topk: int = 1250,
) -> dict[str, float]:
    sel = np.zeros(len(sc), dtype=bool)
    sel[np.argsort(sc)[-topk:]] = True
    full = np.zeros(n_te, dtype=np.float32)
    full[col_idx[sel]] = 1.0
    ts_sel, _ = gm._compute_loo_track_means(full, trks12, trks12)
    shc = sel & hc_col
    trk12 = float(ts_sel[col_idx][shc].mean()) if int(shc.sum()) > 0 else 0.0

    v1_k = int((sel & m1_col).sum())
    v4_k = int((sel & m4_col).sum())
    r8_k = int((sel & ring_col).sum())
    gc.log(
        f"  [{name:22s}] trk12={trk12:.4f} | V1={v1_k:3d}/353 | V4={v4_k:3d}/243 | R8={r8_k:3d}/{int(ring_col.sum())}"
    )
    return {"trk12": trk12, "v1": v1_k, "v4": v4_k, "r8": r8_k}


def train_rgb_effb2_4fold(
    X_rgb: np.ndarray,
    y_pseudo: np.ndarray,
    fold: np.ndarray,
    epochs: int = 10,
    batch_size: int = 64,
    refresh: bool = False,
) -> np.ndarray:
    """Train 4-fold cross-fitted EfficientNet-B2 on native Ironbow RGB context crops (160x112x3 -> 224x160)."""
    N = len(y_pseudo)
    oof = np.zeros(N, dtype=np.float32)
    dev = "cuda"
    mean_t = torch.tensor([0.5, 0.5, 0.5], device=dev).view(1, 3, 1, 1)

    def _batch(idxs: np.ndarray, aug: bool) -> torch.Tensor:
        x = torch.from_numpy(X_rgb[idxs]).to(dev).permute(0, 3, 1, 2).float() / 255.0
        if aug:
            if np.random.rand() < 0.5:
                x = x.flip(3)
            if np.random.rand() < 0.5:
                x = x.flip(2)
            # Mild brightness/contrast jitter (+-8%) + Gaussian noise (0.025)
            scale = 1.0 + 0.08 * torch.empty((x.shape[0], 1, 1, 1), device=dev).uniform_(-1.0, 1.0)
            shift = 0.04 * torch.empty((x.shape[0], 1, 1, 1), device=dev).uniform_(-1.0, 1.0)
            x = (x * scale + shift + 0.025 * torch.randn_like(x)).clamp(0.0, 1.0)
        x = F.interpolate(x, size=(224, 160), mode="bilinear", align_corners=False)
        return (x - mean_t) / 0.25

    t0 = time.time()
    for f in range(4):
        ckpt_p = ART13 / f"v13_st2_rgb_effb2_fold{f}.pt"
        np.random.seed(1300 + f)
        torch.manual_seed(1300 + f)
        torch.cuda.manual_seed_all(1300 + f)

        model = timm.create_model("efficientnet_b2.ra_in1k", pretrained=False, num_classes=1, drop_rate=0.3).to(dev)

        if ckpt_p.exists() and not refresh:
            model.load_state_dict(torch.load(ckpt_p, map_location=dev, weights_only=True))
            gc.log(f"  [v13_st2_rgb_effb2 F{f}] Loaded cached checkpoint")
        else:
            _load_effnet_safetensors(model, "efficientnet_b2.ra_in1k")
            tr = np.flatnonzero((fold != f) & (y_pseudo >= 0))
            pos = tr[y_pseudo[tr] == 1]
            neg = tr[y_pseudo[tr] == 0]
            half = batch_size // 2
            steps = epochs * (2 * len(pos) // half + 1)
            opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=steps + 5, pct_start=0.15)
            scaler = torch.amp.GradScaler("cuda")

            model.train()
            lsum = 0.0
            for st in range(steps):
                b_idx = np.concatenate([np.random.choice(pos, half), np.random.choice(neg, half)])
                yy = torch.from_numpy(y_pseudo[b_idx]).float().to(dev) * 0.95 + 0.025
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    lo = model(_batch(b_idx, True)).squeeze(1)
                    loss = F.binary_cross_entropy_with_logits(lo, yy)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scale_before = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() >= scale_before:
                    sch.step()
                lsum += float(loss.item())
            torch.save(model.state_dict(), ckpt_p)
            gc.log(f"  [v13_st2_rgb_effb2 F{f}] pos={len(pos)} neg={len(neg)} steps={steps} loss={lsum/max(steps,1):.4f} ({time.time()-t0:.1f}s)")

        model.eval()
        te = np.flatnonzero(fold == f)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            for i in range(0, len(te), 256):
                b_idx = te[i : i + 256]
                x = _batch(b_idx, False)
                p = (torch.sigmoid(model(x)) + torch.sigmoid(model(x.flip(3))) + torch.sigmoid(model(x.flip(2)))) / 3.0
                oof[b_idx] = p.squeeze(1).float().cpu().numpy()

        del model
        torch.cuda.empty_cache()

    return oof


def train_c6_cnx_4fold(
    X_c6: np.ndarray,
    y_pseudo: np.ndarray,
    fold: np.ndarray,
    epochs: int = 9,
    batch_size: int = 48,
    refresh: bool = False,
) -> np.ndarray:
    """Train 4-fold cross-fitted 6-Channel ConvNeXt-Tiny DualPool on native COLOR crops."""
    N = len(y_pseudo)
    oof = np.zeros(N, dtype=np.float32)
    dev = "cuda"

    def _batch(local_idxs: np.ndarray, aug: bool) -> torch.Tensor:
        x = torch.from_numpy(X_c6[local_idxs]).to(dev).permute(0, 3, 1, 2).float()  # (B, 6, 160, 112) in [0..255]
        if aug:
            if np.random.rand() < 0.5:
                x = x.flip(3)
            if np.random.rand() < 0.5:
                x = x.flip(2)
            # Mild intensity jitter ONLY on Ch0..Ch3; preserve Ch4 (dip) & NEVER touch Ch5 mask!
            sc = 1.0 + 0.08 * torch.empty((x.shape[0], 4, 1, 1), device=dev).uniform_(-1.0, 1.0)
            sh = 6.0 * torch.empty((x.shape[0], 4, 1, 1), device=dev).uniform_(-1.0, 1.0)
            x[:, :4] = (x[:, :4] * sc + sh).clamp(0.0, 255.0)
        return x

    t0 = time.time()
    for f in range(4):
        ckpt_p = ART13 / f"v13_st2_c6_cnx_fold{f}.pt"
        np.random.seed(1400 + f)
        torch.manual_seed(1400 + f)
        torch.cuda.manual_seed_all(1400 + f)

        model = DualPoolColorDomNet("convnext_tiny.in12k_ft_in1k", pretrained=False, drop_rate=0.3).to(dev)
        if ckpt_p.exists() and not refresh:
            model.load_state_dict(torch.load(ckpt_p, map_location=dev, weights_only=True))
            gc.log(f"  [v13_st2_c6_cnx   F{f}] Loaded cached checkpoint")
        else:
            _load_convnext6_safetensors(model.backbone, "convnext_tiny.in12k_ft_in1k")
            tr = np.flatnonzero((fold != f) & (y_pseudo >= 0))
            pos = tr[y_pseudo[tr] == 1]
            neg = tr[y_pseudo[tr] == 0]
            half = batch_size // 2
            steps = epochs * (2 * len(pos) // half + 1)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-2)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-4, total_steps=steps + 5, pct_start=0.15)
            scaler = torch.amp.GradScaler("cuda")

            model.train()
            lsum = 0.0
            for st in range(steps):
                b_idx = np.concatenate([np.random.choice(pos, half), np.random.choice(neg, half)])
                yy = torch.from_numpy(y_pseudo[b_idx]).float().to(dev) * 0.95 + 0.025
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    bz, _ = model(_batch(b_idx, True))
                    loss = F.binary_cross_entropy_with_logits(bz, yy)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scale_before = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() >= scale_before:
                    sch.step()
                lsum += float(loss.item())
            torch.save(model.state_dict(), ckpt_p)
            gc.log(f"  [v13_st2_c6_cnx   F{f}] pos={len(pos)} neg={len(neg)} steps={steps} loss={lsum/max(steps,1):.4f} ({time.time()-t0:.1f}s)")

        model.eval()
        te = np.flatnonzero(fold == f)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            for i in range(0, len(te), 128):
                b_idx = te[i : i + 128]
                x = _batch(b_idx, False)
                p0 = torch.sigmoid(model(x)[0])
                p1 = torch.sigmoid(model(x.flip(3))[0])
                p2 = torch.sigmoid(model(x.flip(2))[0])
                oof[b_idx] = ((p0 + p1 + p2) / 3.0).float().cpu().numpy()

        del model
        torch.cuda.empty_cache()

    return oof


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    gc.log("=== V13 Step 2: Building Super-Teacher & Round-2 Native-COLOR Self-Training ===")

    with (ART8 / "v8_ctx135_meta.pkl").open("rb") as f:
        meta8 = pickle.load(f)
    with (ART11 / "v11_fusion_results.pkl").open("rb") as f:
        f11 = pickle.load(f)
    with (ART11 / "v11_phys_diag.pkl").open("rb") as f:
        pdiag = pickle.load(f)
    with (ART11 / "v11_ff2d_preds.pkl").open("rb") as f:
        ff2dp = pickle.load(f)
    with (ART12 / "v12_model_preds.pkl").open("rb") as f:
        p12 = pickle.load(f)
    with (ART12 / "v12_clean_color_tracks.pkl").open("rb") as f:
        ctrk12 = pickle.load(f)
    with (ART12 / "v12_c6_meta.pkl").open("rb") as f:
        c6m = pickle.load(f)
    with (ART13 / "v13_peer_feats.pkl").open("rb") as f:
        peer = pickle.load(f)
    with (CLAUDE_ART_B / "selftrain_r1_ctx_v8.pkl").open("rb") as f:
        st_rgb_d = pickle.load(f)
    with (CLAUDE_ART_B / "selftrain_r1_v8.pkl").open("rb") as f:
        st_tarc_d = pickle.load(f)

    col_idx = meta8["col_idx"]
    assert np.array_equal(st_rgb_d["col_idx"], col_idx), "Alignment mismatch on selftrain_r1_ctx_v8!"
    assert np.array_equal(st_tarc_d["col_idx"], col_idx), "Alignment mismatch on selftrain_r1_v8!"
    gc.log(f"[Alignment] Verified exact 16,390 COLOR row alignment across Gemini & Claude artifacts.")

    te_keys, te_slices = c6m["te_keys"], c6m["te_slices"]
    n_te = len(c6m["col_te"])
    col_pos = {int(gi): p for p, gi in enumerate(col_idx)}

    m1_te = _load_sub_mask("summit_v1_*_v1.json", te_keys, te_slices, n_te)
    m4_te = _load_sub_mask("summit_v4_*_v4.json", te_keys, te_slices, n_te)
    m1_col, m4_col = m1_te[col_idx], m4_te[col_idx]

    ring_any_col = meta8["te_diag"]["ring_any"][col_idx].astype(bool)
    pg_te = meta8["poly_geom_te"]
    col_ring_strong = (
        (meta8["te_diag"]["dip_max"][col_idx] >= 32.0)
        & (meta8["te_diag"]["dip_cnt"][col_idx] >= 28)
        & ring_any_col
        & (pg_te[col_idx, 1] >= 0.35)
    )
    tiny_bg_col = pg_te[col_idx, 1] < 0.22
    te_pd = pdiag["te_diag"]
    ff_r34 = ff2dp["resnet34"]

    trks12 = ctrk12["tracks_color_v12"]
    has_t12 = np.zeros(n_te, dtype=bool)
    for gl in trks12:
        if len(gl) > 1:
            has_t12[gl] = True
    hc_col = has_t12[col_idx]

    # Build V13 Round-1 Super-Teacher
    s11 = f11["cons_te"][col_idx].astype(np.float32)
    st_rgb_v8 = st_rgb_d["score"].astype(np.float32)
    st_tarc_v8 = st_tarc_d["score"].astype(np.float32)
    s_cnx12 = _sigmoid((p12["v12_cdom_cnx"]["col_z"] - 0.5) * 0.45)

    ch2_p99 = peer["te"]["ch2_p99"][col_idx]
    nbr_delta = peer["te"]["nbr_delta"][col_idx]
    nbr_colight = peer["te"]["nbr_colight"][col_idx]

    ch2_n = _sigmoid((ch2_p99 - 150.0) / 14.0)
    nd_n = _sigmoid((nbr_delta - 45.0) / 22.0)
    nc_n = (1.0 - nbr_colight).astype(np.float32)
    peer_uniq = (0.45 * ch2_n + 0.35 * nd_n + 0.20 * nc_n).astype(np.float32)

    teacher_raw = (0.28 * s11 + 0.28 * st_rgb_v8 + 0.20 * st_tarc_v8 + 0.14 * s_cnx12 + 0.10 * peer_uniq).astype(np.float32)
    col_gate = col_ring_strong & (teacher_raw >= 0.25) & (teacher_raw < 0.70) & (nbr_colight < 0.50)
    teacher_raw = np.clip(teacher_raw + 0.08 * col_gate.astype(np.float32), 0.0, 1.0)
    teacher_raw = np.where(tiny_bg_col, teacher_raw * 0.35, teacher_raw).astype(np.float32)

    sh_col = (
        (te_pd["rp10"][col_idx] < -35.0)
        & (te_pd["rmax"][col_idx] < 35.0)
        & (~ring_any_col)
        & (s_cnx12 < 0.45)
        & (ff_r34["test"]["c_max"][col_idx] < 0.40)
    )
    teacher_raw = np.where(sh_col, teacher_raw * 0.55, teacher_raw).astype(np.float32)

    co_damp = (nbr_colight >= 0.67) & (nbr_delta < 35.0) & (~col_ring_strong)
    teacher_raw = np.where(co_damp, teacher_raw * 0.78, teacher_raw).astype(np.float32)

    full_t = np.zeros(n_te, dtype=np.float32)
    full_t[col_idx] = teacher_raw
    ts_12, _ = gm._compute_loo_track_means(full_t, trks12, trks12)
    teacher_sc = np.where(hc_col, 0.78 * teacher_raw + 0.22 * ts_12[col_idx], teacher_raw).astype(np.float32)

    gc.log(f"\n--- Component & Super-Teacher COLOR Check (co_damped={int(co_damp.sum())}, tiny_bg={int(tiny_bg_col.sum())}, shadow={int(sh_col.sum())}) ---")
    for nm, sc in [
        ("V11 (s11)", s11),
        ("Claude st_rgb_v8", st_rgb_v8),
        ("Claude st_tarc_v8", st_tarc_v8),
        ("V12 s_cnx12", s_cnx12),
        ("V13 Super-Teacher", teacher_sc),
    ]:
        evaluate_color_stream(nm, sc, col_idx, n_te, trks12, hc_col, m1_col, m4_col, ring_any_col)

    # Pseudo-label construction on contiguous frame blocks
    frame_of = st_rgb_d["frame_of"].astype(np.int32)
    fold = (frame_of * 4) // (int(frame_of.max()) + 1)

    q_pos = float(np.sort(teacher_sc)[-1050])
    q_neg = float(np.percentile(teacher_sc, 82.0))
    y_pseudo = np.full(len(col_idx), -1, dtype=np.int64)
    y_pseudo[(teacher_sc >= q_pos) & (~tiny_bg_col) & ((nbr_colight < 0.70) | col_ring_strong)] = 1
    y_pseudo[teacher_sc < q_neg] = 0
    hard_neg = (nbr_colight >= 0.67) & (nbr_delta < 30.0) & (~col_ring_strong) & (teacher_sc < 0.65)
    y_pseudo[hard_neg] = 0
    gc.log(
        f"\n[Pseudo-Labels] pos={int((y_pseudo == 1).sum())} (q_pos={q_pos:.3f}), "
        f"neg={int((y_pseudo == 0).sum())} (q_neg={q_neg:.3f}, hard_colight_neg={int(hard_neg.sum())}), "
        f"ignored={int((y_pseudo < 0).sum())}"
    )

    gc.log("[Preloading RGB & 6-Channel COLOR tensors into RAM for fast training ...]")
    X_rgb = np.array(np.load(CLAUDE_ART_B / "ctx_crops_color.npy"), copy=True)
    assert X_rgb.shape == (len(col_idx), 160, 112, 3), f"Unexpected ctx_crops_color shape: {X_rgb.shape}"
    X_c6 = np.array(np.load(ART12 / "v12_c6_te.npy", mmap_mode="r")[col_idx], copy=True)
    assert X_c6.shape == (len(col_idx), 160, 112, 6), f"Unexpected c6 COLOR shape: {X_c6.shape}"

    gc.log("\n[Model A] Training/Loading 4-Fold Cross-Fitted v13_st2_rgb_effb2 ...")
    oof_rgb_effb2 = train_rgb_effb2_4fold(X_rgb, y_pseudo, fold, epochs=10, batch_size=64, refresh=args.refresh)

    gc.log("\n[Model B] Training/Loading 4-Fold Cross-Fitted v13_st2_c6_cnx ...")
    oof_c6_cnx = train_c6_cnx_4fold(X_c6, y_pseudo, fold, epochs=9, batch_size=48, refresh=args.refresh)

    gc.log("\n=== V13 Round-2 Out-Of-Fold Model Evaluation ===")
    m_rgb = evaluate_color_stream("v13_st2_rgb_effb2", oof_rgb_effb2, col_idx, n_te, trks12, hc_col, m1_col, m4_col, ring_any_col)
    m_c6 = evaluate_color_stream("v13_st2_c6_cnx", oof_c6_cnx, col_idx, n_te, trks12, hc_col, m1_col, m4_col, ring_any_col)
    m_ens = evaluate_color_stream("Round-2 50/50", 0.5 * oof_rgb_effb2 + 0.5 * oof_c6_cnx, col_idx, n_te, trks12, hc_col, m1_col, m4_col, ring_any_col)

    out_p = ART13 / "v13_color_st2_preds.pkl"
    with out_p.with_suffix(".tmp").open("wb") as f:
        pickle.dump(
            {
                "teacher_sc": teacher_sc,
                "teacher_raw": teacher_raw,
                "peer_uniq": peer_uniq,
                "y_pseudo": y_pseudo,
                "fold": fold,
                "oof_rgb_effb2": oof_rgb_effb2,
                "oof_c6_cnx": oof_c6_cnx,
                "metrics": {"rgb_effb2": m_rgb, "c6_cnx": m_c6, "ens": m_ens},
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    os.replace(out_p.with_suffix(".tmp"), out_p)
    gc.log(f"\n[Step 2 DONE in {time.time() - t0:.1f}s] Saved -> {out_p}")


if __name__ == "__main__":
    main()
