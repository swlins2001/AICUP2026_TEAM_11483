"""V15 Step 1: Clean Round-2 Multi-Backbone Cross-Fitted Self-Training on Native COLOR (Zero v12/co_strict Contamination)."""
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
import shapely  # noqa: F401
import sklearn  # noqa: F401
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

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

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import gemini_common as gc
import gemini_models as gm

ART7 = CODE_DIR / "artifacts_v7"
ART8 = CODE_DIR / "artifacts_v8"
ART11 = CODE_DIR / "artifacts_v11"
ART12 = CODE_DIR / "artifacts_v12"
ART13 = CODE_DIR / "artifacts_v13"
ART15 = CODE_DIR / "artifacts_v15"
ART15.mkdir(parents=True, exist_ok=True)
CLAUDE_ART_B = gc.ROOT_DIR / "程式" / "Claude_branch_b" / "artifacts_b"  # [整理 2026-11-29] moved from 產出/Claude/branch_b

# [V13c] resolved from the local HuggingFace cache (see _create_offline_model fallback glob)
BACKBONE_SAFETENSORS: dict[str, str] = {}

# [V15c clean] No public-leaderboard scores are used anywhere in this script.


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))).astype(np.float32)


def _create_offline_model(arch: str, drop_rate: float = 0.25) -> nn.Module:
    sf_path = BACKBONE_SAFETENSORS.get(arch)
    if sf_path is None or not os.path.exists(sf_path):
        cands = sorted(glob.glob(os.path.join(os.environ.get("HF_HUB_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")), f"models--timm--{arch}", "snapshots", "*", "model.safetensors")))
        assert cands, f"Offline safetensors not found for {arch}"
        sf_path = cands[-1]
    model = timm.create_model(arch, pretrained=False, num_classes=1, drop_rate=drop_rate)
    sd = load_file(sf_path)
    msd = model.state_dict()
    matched = {k: v for k, v in sd.items() if k in msd and v.shape == msd[k].shape and not k.startswith("head.fc.") and k not in ("head.weight", "head.bias")}
    ratio = len(matched) / max(len(msd), 1)
    assert ratio >= 0.95, f"Backbone {arch} match ratio too low: {len(matched)}/{len(msd)} ({ratio:.3f})"
    res = model.load_state_dict(matched, strict=False)
    assert len(res.unexpected_keys) == 0, f"Unexpected keys in {arch}: {res.unexpected_keys}"
    return model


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


def evaluate_stream(
    name: str,
    sc: np.ndarray,
    col_idx: np.ndarray,
    n_te: int,
    trks12: list[list[int]],
    hc_col: np.ndarray,
    g_med_col: np.ndarray,
    m1_col: np.ndarray,
    m4_col: np.ndarray,
    ring_col: np.ndarray,
    topk: int = 1200,
) -> dict[str, Any]:
    """Unsupervised diagnostics only (cross-frame track consistency + overlap with earlier model outputs)."""
    full = np.zeros(n_te, dtype=np.float32)
    full[col_idx] = sc
    ts_raw, _ = gm._compute_loo_track_means(full, trks12, trks12)
    trk_r = float(np.corrcoef(sc[hc_col], ts_raw[col_idx][hc_col])[0, 1])

    sel = np.zeros(len(sc), dtype=bool)
    sel[np.argsort(-sc)[:topk]] = True
    in_sel = np.zeros(n_te, dtype=np.float32)
    in_sel[col_idx[sel]] = 1.0
    ts_bin, _ = gm._compute_loo_track_means(in_sel, trks12, trks12)
    shc = sel & hc_col
    trk12_agr = float(ts_bin[col_idx][shc].mean()) if int(shc.sum()) > 0 else 0.0

    v1_k = int((sel & m1_col).sum())
    v4_k = int((sel & m4_col).sum())
    r8_k = int((sel & ring_col).sum())

    bins = np.percentile(g_med_col, [0, 16.7, 33.3, 50.0, 66.7, 83.3, 100.0])
    g_bins = [round(100.0 * float(sel[(g_med_col >= bins[i]) & (g_med_col <= bins[i + 1])].mean()), 1) for i in range(6)]

    passed = bool((trk_r >= 0.90) and (v1_k >= 325) and (v4_k >= 228))
    gc.log(
        f"  [{name:14s}] trk_r={trk_r:.4f} trk12={trk12_agr:.4f} | V1={v1_k}/353 V4={v4_k}/243 R8={r8_k}/{int(ring_col.sum())} "
        f"| g_bins={g_bins} | PASS={passed}"
    )
    return {
        "trk_r": trk_r,
        "trk12_agr": trk12_agr,
        "v1_1200": v1_k,
        "v4_1200": v4_k,
        "r8_1200": r8_k,
        "g_bins_1200": g_bins,
        "pass_gate": passed,
    }


def train_4fold_r2_model(
    name: str,
    arch: str,
    X_u8: np.ndarray,
    y_pseudo: np.ndarray,
    fold: np.ndarray,
    size_hw: tuple[int, int],
    epochs: int,
    batch_size: int,
    max_lr: float,
    weight_decay: float = 2e-2,
    seed_base: int = 2100,
    mask_ch: int | None = None,
    refresh: bool = False,
) -> np.ndarray:
    """4-fold contiguous-block cross-fitted trainer matching b15_selftrain discipline."""
    N = len(y_pseudo)
    oof = np.zeros(N, dtype=np.float32)
    dev = "cuda"
    mean_t = torch.tensor([0.5, 0.5, 0.5], device=dev).view(1, 3, 1, 1)

    def _batch(idxs: np.ndarray, aug: bool) -> torch.Tensor:
        x = torch.from_numpy(np.ascontiguousarray(X_u8[idxs])).to(dev).permute(0, 3, 1, 2).float() / 255.0
        if aug:
            if np.random.rand() < 0.5:
                x = x.flip(3)
            if np.random.rand() < 0.5:
                x = x.flip(2)
            # Mild photometric jitter ONLY on continuous channels (never on binary target mask channel!)
            scale = 1.0 + 0.08 * torch.randn((x.shape[0], 1, 1, 1), device=dev)
            shift = 0.025 * torch.randn((x.shape[0], 3, 1, 1), device=dev)
            if mask_ch is not None:
                m_orig = x[:, mask_ch : mask_ch + 1].clone()
                x = (x * scale + shift).clamp(0.0, 1.0)
                x[:, mask_ch : mask_ch + 1] = m_orig
            else:
                x = (x * scale + shift).clamp(0.0, 1.0)
        if tuple(x.shape[2:]) != size_hw:
            x = F.interpolate(x, size=size_hw, mode="bilinear", align_corners=False)
        return (x - mean_t) / 0.25

    t0 = time.time()
    for f in range(4):
        ckpt_p = ART15 / f"v15_r2_{name}_fold{f}.pt"
        np.random.seed(seed_base + f)
        torch.manual_seed(seed_base + f)
        torch.cuda.manual_seed_all(seed_base + f)

        model = _create_offline_model(arch, drop_rate=0.25).to(dev)
        if ckpt_p.exists() and not refresh:
            model.load_state_dict(torch.load(ckpt_p, map_location=dev, weights_only=True))
            gc.log(f"  [v15_r2_{name:10s} F{f}] Loaded cached checkpoint {ckpt_p.name}")
        else:
            tr = np.flatnonzero((fold != f) & (y_pseudo >= 0))
            pos = tr[y_pseudo[tr] == 1]
            neg = tr[y_pseudo[tr] == 0]
            half = batch_size // 2
            steps = epochs * (2 * len(pos) // half + 1)
            opt = torch.optim.AdamW(model.parameters(), lr=max_lr, weight_decay=weight_decay)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lr, total_steps=steps + 10, pct_start=0.15)
            scaler = torch.amp.GradScaler("cuda")

            model.train()
            lsum = 0.0
            for _ in range(steps):
                b_idx = np.concatenate([np.random.choice(pos, half), np.random.choice(neg, half)])
                yy = torch.from_numpy(y_pseudo[b_idx]).float().to(dev) * 0.95 + 0.025
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    lo = model(_batch(b_idx, True)).squeeze(1)
                    loss = F.binary_cross_entropy_with_logits(lo, yy)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                sb = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() >= sb:
                    sch.step()
                lsum += float(loss.item())
            torch.save(model.state_dict(), ckpt_p)
            gc.log(
                f"  [v15_r2_{name:10s} F{f}] arch={arch.split('.')[0]} size={size_hw} "
                f"pos={len(pos)} neg={len(neg)} steps={steps} loss={lsum / max(steps, 1):.4f} ({time.time() - t0:.1f}s)"
            )

        model.eval()
        te = np.flatnonzero(fold == f)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            for i in range(0, len(te), 256):
                b_idx = te[i : i + 256]
                x = _batch(b_idx, False)
                p = (
                    torch.sigmoid(model(x))
                    + torch.sigmoid(model(x.flip(3)))
                    + torch.sigmoid(model(x.flip(2)))
                    + torch.sigmoid(model(x.flip(3).flip(2)))
                ) / 4.0
                oof[b_idx] = p.squeeze(1).float().cpu().numpy()

        del model
        torch.cuda.empty_cache()

    return oof


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    with (CODE_DIR / "artifacts_v1" / "features_IR_v1.pkl").open("rb") as f:
        pack_ir = pickle.load(f)
    with (ART7 / "v7_tarc_meta.pkl").open("rb") as f:
        meta7 = pickle.load(f)
    with (ART8 / "v8_ctx135_meta.pkl").open("rb") as f:
        meta8 = pickle.load(f)
    with (ART11 / "v11_fusion_results.pkl").open("rb") as f:
        f11 = pickle.load(f)
    with (ART12 / "v12_clean_color_tracks.pkl").open("rb") as f:
        ctrk12 = pickle.load(f)
    with (CLAUDE_ART_B / "selftrain_r1_ctx_v8.pkl").open("rb") as f:
        st_rgb_v8_d = pickle.load(f)
    with (CLAUDE_ART_B / "selftrain_r1_v8.pkl").open("rb") as f:
        st_tarc_v8_d = pickle.load(f)
    with (CLAUDE_ART_B / "selftrain_r1_ctx.pkl").open("rb") as f:
        st_rgb_v7_d = pickle.load(f)
    with (CLAUDE_ART_B / "selftrain_r1.pkl").open("rb") as f:
        st_tarc_v7_d = pickle.load(f)

    te_keys, te_slices = pack_ir["te_keys"], pack_ir["te_slices"]
    col_idx = meta8["col_idx"]
    N_te = sum(e - s for s, e in te_slices.values())
    assert np.array_equal(meta7["col_idx"], col_idx), "col_idx mismatch between v7 and v8"
    assert np.array_equal(st_rgb_v8_d["col_idx"], col_idx), "col_idx mismatch in st_rgb_v8"
    assert np.array_equal(st_tarc_v8_d["col_idx"], col_idx), "col_idx mismatch in st_tarc_v8"

    frame_of = np.zeros(len(col_idx), dtype=np.int64)
    for fi, k in enumerate(meta7["col_frames"]):
        a, b = meta7["col_slices"][k]
        s, e = te_slices[k]
        assert col_idx[a] == s and col_idx[b - 1] == e - 1, f"Alignment failure at {k}"
        frame_of[a:b] = fi
    fold = (frame_of * 4) // (int(frame_of.max()) + 1)

    trks12 = ctrk12["tracks_color_v12"]
    has_t12 = np.zeros(N_te, dtype=bool)
    for gl in trks12:
        if len(gl) > 1:
            has_t12[gl] = True
    hc_col = has_t12[col_idx]

    # Reference masks for unsupervised diagnostics (earlier model outputs, no scores)
    m1_col = _load_sub_mask("summit_v1_*192113*_v1.json", te_keys, te_slices, N_te)[col_idx]
    m4_col = _load_sub_mask("summit_v4_*_v4.json", te_keys, te_slices, N_te)[col_idx]
    ring_col = meta8["te_diag"]["ring_any"][col_idx].astype(bool)
    g_med_col = meta8["te_diag"]["g_med"][col_idx].astype(np.float32)

    # 1. Build Clean Round-2 Teacher (t15_clean) — ZERO v12_cdom_cnx, ZERO iso_floor, ZERO co_strict
    s11_cal = _sigmoid((f11["cons_te"][col_idx].astype(np.float32) - 0.36) * 10.0)
    st_rgb_v8 = st_rgb_v8_d["score"].astype(np.float32)
    st_tarc_v8 = st_tarc_v8_d["score"].astype(np.float32)
    st_rgb_v7 = st_rgb_v7_d["score"].astype(np.float32)
    st_tarc_v7 = st_tarc_v7_d["score"].astype(np.float32)

    t15_raw = (
        0.35 * st_rgb_v8
        + 0.25 * st_tarc_v8
        + 0.10 * st_rgb_v7
        + 0.05 * st_tarc_v7
        + 0.25 * s11_cal
    ).astype(np.float32)

    full_t = np.zeros(N_te, dtype=np.float32)
    full_t[col_idx] = t15_raw
    ts12_t15, _ = gm._compute_loo_track_means(full_t, trks12, trks12)
    t15_clean = np.where(hc_col, 0.80 * t15_raw + 0.20 * ts12_t15[col_idx], t15_raw).astype(np.float32)

    pos_thr = 0.72
    pos_cnt = int((t15_clean >= pos_thr).sum())
    if not (850 <= pos_cnt <= 1150):
        pos_thr = float(np.sort(t15_clean)[-1000])
        gc.log(f"[V15 Teacher] Adjusted pos_thr from 0.72 to {pos_thr:.4f} so pos=1000")
    neg_thr = 0.22
    y_pseudo = np.full(len(col_idx), -1, dtype=np.int64)
    y_pseudo[t15_clean >= pos_thr] = 1
    y_pseudo[t15_clean < neg_thr] = 0
    gc.log(
        f"[V15 Step 1] Teacher t15_clean: pos_thr={pos_thr:.4f} (pos={int((y_pseudo == 1).sum())}), "
        f"neg_thr={neg_thr:.2f} (neg={int((y_pseudo == 0).sum())}), ambig={int((y_pseudo < 0).sum())}"
    )

    metrics: dict[str, Any] = {}
    metrics["t15_clean"] = evaluate_stream(
        "t15_clean", t15_clean, col_idx, N_te, trks12, hc_col, g_med_col, m1_col, m4_col, ring_col,
    )

    # Verify weight loading if check-only
    if args.check_only:
        for nm, arch in [("convnext", "convnext_tiny.in12k_ft_in1k"), ("swin", "swin_tiny_patch4_window7_224.ms_in1k")]:
            m = _create_offline_model(arch)
            del m
        gc.log("[V15 Step 1] --check-only succeeded.")
        return

    # 2. Load Tensors & Train 4 Diverse 4-Fold Clean Round-2 Models
    X_ctx = np.load(CLAUDE_ART_B / "ctx_crops_color.npy", mmap_mode="r")
    X_tarc = np.load(ART7 / "v7_col_tarc_tensors.npy", mmap_mode="r")
    X_v8_all = np.load(ART8 / "v8_ctx135_te.npy", mmap_mode="r")
    X_v8 = np.ascontiguousarray(X_v8_all[col_idx])
    assert X_ctx.shape == (len(col_idx), 160, 112, 3)
    assert X_tarc.shape == (len(col_idx), 128, 80, 3)
    assert X_v8.shape == (len(col_idx), 160, 112, 3)

    model_specs = [
        ("ctx_cnx", "convnext_tiny.in12k_ft_in1k", X_ctx, (224, 160), 10, 48, 2.5e-4, 2100, None),
        ("ctx_swin", "swin_tiny_patch4_window7_224.ms_in1k", X_ctx, (224, 224), 10, 48, 2.0e-4, 2200, None),
        ("tarc_cnx", "convnext_tiny.in12k_ft_in1k", X_tarc, (192, 120), 8, 64, 2.5e-4, 2300, None),
        ("v8ctx_cnx", "convnext_tiny.in12k_ft_in1k", X_v8, (224, 160), 8, 48, 2.5e-4, 2400, 2),
    ]

    oofs: dict[str, np.ndarray] = {}
    for name, arch, X_arr, size_hw, epochs, bs, lr, seed_b, mch in model_specs:
        oof_m = train_4fold_r2_model(
            name=name,
            arch=arch,
            X_u8=X_arr,
            y_pseudo=y_pseudo,
            fold=fold,
            size_hw=size_hw,
            epochs=epochs,
            batch_size=bs,
            max_lr=lr,
            weight_decay=2e-2,
            seed_base=seed_b,
            mask_ch=mch,
            refresh=args.refresh,
        )
        oofs[name] = oof_m
        metrics[name] = evaluate_stream(
            name, oof_m, col_idx, N_te, trks12, hc_col, g_med_col, m1_col, m4_col, ring_col,
        )

    passing = [nm for nm, *_ in model_specs if metrics[nm]["pass_gate"]]
    gc.log(f"\n[V15 Step 1 Summary] Passing models ({len(passing)}/4): {passing}")

    out_pkl = ART15 / "v15_clean_r2_preds.pkl"
    with out_pkl.open("wb") as f:
        pickle.dump(
            {
                "col_idx": col_idx,
                "fold": fold,
                "t15_raw": t15_raw,
                "t15_clean": t15_clean,
                "y_pseudo": y_pseudo,
                "pos_thr": pos_thr,
                "neg_thr": neg_thr,
                "oof_ctx_cnx": oofs["ctx_cnx"],
                "oof_ctx_swin": oofs["ctx_swin"],
                "oof_tarc_cnx": oofs["tarc_cnx"],
                "oof_v8ctx_cnx": oofs["v8ctx_cnx"],
                "metrics": metrics,
                "passing": passing,
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    gc.log(f"[V15 Step 1 DONE in {time.time() - t0:.1f}s] Saved -> {out_pkl}")
    assert len(passing) >= 2, f"Fewer than 2 V15 Round-2 models passed the track-consistency gate: {passing}"


if __name__ == "__main__":
    main()
