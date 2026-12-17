"""V6 Step 2: Score 4 Proven 4-Fold Vision Models on Clean R_pure + Train 1 Clean R_pure-Aware V6-Clean-ConvNeXt."""
from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCH_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache", "torch"))

import argparse
import pickle
import random
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

CODE_DIR = Path(__file__).resolve().parents[1]
V4_DIR = CODE_DIR / "v4_hotspot"
V5_DIR = CODE_DIR / "v5_hotspot"
for _p in (str(CODE_DIR), str(V4_DIR), str(V5_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

import gemini_common as gc
import v4_features as v4fe
import v4_train_cnn as v4cnn
import v5_train_maxvit as v5mv

ART4 = CODE_DIR / "artifacts_v4"
ART5 = CODE_DIR / "artifacts_v5"
ART6 = CODE_DIR / "artifacts_v6"
ART6.mkdir(parents=True, exist_ok=True)

SEED = 20261130
LOGO_FOLD = v4cnn.LOGO_FOLD
H4, W4 = v4fe.H4, v4fe.W4
Q_LO, Q_HI = v4fe.Q_LO, v4fe.Q_HI
NEUTRAL_U8 = int(round((0.0 - Q_LO) / (Q_HI - Q_LO) * 255.0))


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _best_f1(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float, float, float]:
    prec, rec, _ = precision_recall_curve(y_true, scores)
    denom = prec + rec
    f1s = np.where(denom > 0, 2.0 * prec * rec / np.maximum(denom, 1e-9), 0.0)
    bi = int(np.argmax(f1s))
    return float(f1s[bi]), float(prec[bi]), float(rec[bi]), float(average_precision_score(y_true, scores))


@torch.no_grad()
def infer_u8_array(net: nn.Module, tens_u8: np.ndarray, device: str, batch_size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    net.eval()
    zs, cs = [], []
    with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
        for i in range(0, len(tens_u8), batch_size):
            arr = tens_u8[i : i + batch_size]
            x = (arr.astype(np.float32) / 255.0 * (Q_HI - Q_LO) + Q_LO).transpose(0, 3, 1, 2) / 3.0
            xt = torch.from_numpy(x).to(device)
            z0, c0 = net(xt)
            z1, c1 = net(torch.flip(xt, dims=[-1]))
            zs.append((0.5 * (z0.float() + z1.float())).cpu().numpy())
            cs.append((0.5 * (c0.float() + c1.float())).cpu().numpy())
    return np.concatenate(zs, axis=0), np.concatenate(cs, axis=0)


def score_existing_models(
    val_tens: np.ndarray,
    col_tens: np.ndarray,
    y_val: np.ndarray,
    val_fold_logo: np.ndarray,
    device: str,
) -> dict[str, dict[str, Any]]:
    specs = [
        ("v4_cnx_s1", ART4 / "convnext_tiny_fold{}.pt", lambda: v4cnn.V4VisionNet("convnext_tiny.in12k_ft_in1k", pretrained=False), 128),
        ("v4_cnx_s2", ART4 / "convnext_tiny_s2_fold{}.pt", lambda: v4cnn.V4VisionNet("convnext_tiny.in12k_ft_in1k", pretrained=False), 128),
        ("v4_resnet34", ART4 / "resnet34_fold{}.pt", lambda: v4cnn.V4VisionNet("resnet34.a1_in1k", pretrained=False), 192),
        ("v5_maxvit", ART5 / "maxvit_fold{}.pt", lambda: v5mv.V5MaxViTNet(pretrained=False), 64),
    ]
    out: dict[str, dict[str, Any]] = {}
    for name, ck_pat, net_fn, bs in specs:
        t0 = time.time()
        val_z = np.zeros(len(val_tens), dtype=np.float32)
        col_z = np.zeros(len(col_tens), dtype=np.float32)
        col_c = np.zeros((len(col_tens), len(gc.IR_CAUSES)), dtype=np.float32)
        for fold in range(4):
            ck = torch.load(Path(str(ck_pat).format(fold)), map_location="cpu", weights_only=False)
            net = net_fn().to(device)
            net.load_state_dict({k: v.float() for k, v in ck["state"].items()})
            vm = np.flatnonzero(val_fold_logo == fold)
            if len(vm) > 0:
                vz, _ = infer_u8_array(net, val_tens[vm], device, batch_size=bs)
                val_z[vm] = vz
            cz, cc = infer_u8_array(net, col_tens, device, batch_size=bs)
            col_z += cz / 4.0
            col_c += cc / 4.0
            del net
            torch.cuda.empty_cache()
        f1, pr, rc, ap = _best_f1(y_val, val_z)
        gc.log(f"[Existing {name:11s}] Clean Ironbow Val (strict F0/F2 OOF): AP={ap:.4f}, bestF1={f1:.4f} (P={pr:.4f}, R={rc:.4f}) in {time.time()-t0:.1f}s")
        out[name] = {"val_z": val_z, "col_z": col_z, "col_c": col_c, "ironbow_val_ap": ap, "ironbow_val_f1": f1}
    return out


class V6CleanDomainDataset(Dataset):
    """V4 scale-invariant tensors + 45% targeted R_pure domain-bridge augmentation (NO fake blob pasting)."""
    def __init__(self, tensors_u8: np.ndarray, y: np.ndarray, cause_local: np.ndarray, ids: np.ndarray, augment: bool = False):
        self.tensors = tensors_u8
        self.y = y
        self.cause = cause_local
        self.ids = ids
        self.augment = augment

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        idx = int(self.ids[i])
        arr = np.array(self.tensors[idx], copy=True)

        if self.augment:
            if random.random() < 0.5:
                arr = arr[:, ::-1].copy()
            if random.random() < 0.5:
                arr = arr[::-1, :].copy()
            if random.random() < 0.60:
                M = cv2.getRotationMatrix2D((W4 * 0.5, H4 * 0.5), random.uniform(-3.0, 3.0), random.uniform(0.95, 1.05))
                M[0, 2] += random.uniform(-0.03 * W4, 0.03 * W4)
                M[1, 2] += random.uniform(-0.03 * H4, 0.03 * H4)
                arr = cv2.warpAffine(arr, M, (W4, H4), borderMode=cv2.BORDER_CONSTANT, borderValue=(NEUTRAL_U8, NEUTRAL_U8, NEUTRAL_U8))

        x = arr.astype(np.float32) / 255.0 * (Q_HI - Q_LO) + Q_LO

        if self.augment:
            if random.random() < 0.45:
                # Zero-background R_pure domain-bridge mode matching R_pure COLOR tensors
                r = np.maximum(0.0, x[:, :, 2])
                r = r * random.uniform(0.75, 1.25)
                clip_hi = random.uniform(5.5, 11.5)
                r = np.minimum(r, clip_hi)
                x = np.stack([r, 0.85 * r, r], axis=-1)
            else:
                if random.random() < 0.70:
                    x = x * random.uniform(0.82, 1.22)
                if random.random() < 0.50:
                    gx = np.linspace(-1.0, 1.0, W4, dtype=np.float32)[None, :]
                    gy = np.linspace(-1.0, 1.0, H4, dtype=np.float32)[:, None]
                    for ch in (0, 1):
                        x[:, :, ch] += random.uniform(-0.5, 0.5) * gx + random.uniform(-0.5, 0.5) * gy

        x = np.clip(x, -4.0, 12.0).transpose(2, 0, 1).astype(np.float32) / 3.0
        return torch.from_numpy(x), float(self.y[idx]), int(self.cause[idx])


@torch.no_grad()
def infer_loader_v6clean(net: nn.Module, loader: DataLoader, device: str) -> tuple[np.ndarray, np.ndarray]:
    net.eval()
    zs, cs = [], []
    with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
        for xb, _, _ in loader:
            xt = xb.to(device, non_blocking=True)
            z0, c0 = net(xt)
            z1, c1 = net(torch.flip(xt, dims=[-1]))
            zs.append((0.5 * (z0.float() + z1.float())).cpu().numpy())
            cs.append((0.5 * (c0.float() + c1.float())).cpu().numpy())
    return np.concatenate(zs, axis=0), np.concatenate(cs, axis=0)


def train_v6_clean_cnx(
    tensors_tr: np.ndarray,
    tensors_te: np.ndarray,
    val_tens: np.ndarray,
    col_tens: np.ndarray,
    y: np.ndarray,
    cause_local: np.ndarray,
    grp: np.ndarray,
    fold_logo: np.ndarray,
    hard_neg: np.ndarray,
    y_val: np.ndarray,
    val_fold_logo: np.ndarray,
    device: str,
    refresh: bool,
) -> dict[str, Any]:
    t0 = time.time()
    epochs = 7
    samples_per_epoch = 4000
    batch_size = 48

    oof_z = np.zeros(len(y), dtype=np.float32)
    oof_z_cal = np.zeros(len(y), dtype=np.float32)
    oof_c = np.zeros((len(y), len(gc.IR_CAUSES)), dtype=np.float32)
    te_z = np.zeros(len(tensors_te), dtype=np.float32)
    te_z_cal = np.zeros(len(tensors_te), dtype=np.float32)
    te_c = np.zeros((len(tensors_te), len(gc.IR_CAUSES)), dtype=np.float32)
    val_z = np.zeros(len(val_tens), dtype=np.float32)
    col_z = np.zeros(len(col_tens), dtype=np.float32)
    col_c = np.zeros((len(col_tens), len(gc.IR_CAUSES)), dtype=np.float32)

    for fold in range(4):
        ckpt_path = ART6 / f"v6_clean_cnx_fold{fold}.pt"
        tr_idx = np.flatnonzero(fold_logo != fold)
        va_idx = np.flatnonzero(fold_logo == fold)
        va_ds = V6CleanDomainDataset(tensors_tr, y, cause_local, va_idx, augment=False)
        va_loader = DataLoader(va_ds, batch_size=128, num_workers=0, pin_memory=(device == "cuda"))

        if ckpt_path.exists() and not refresh:
            gc.log(f"[V6-Clean-Cnx] Reusing {ckpt_path.name}")
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            net = v4cnn.V4VisionNet("convnext_tiny.in12k_ft_in1k", pretrained=False).to(device)
            net.load_state_dict({k: v.float() for k, v in ck["state"].items()})
        else:
            seed_all(SEED + fold * 71)
            weights = v4cnn.build_group_balanced_weights(tr_idx, y, grp, hard_neg)
            tr_ds = V6CleanDomainDataset(tensors_tr, y, cause_local, tr_idx, augment=True)
            net = v4cnn.V4VisionNet("convnext_tiny.in12k_ft_in1k", pretrained=True).to(device)
            opt = torch.optim.AdamW(
                [
                    {"params": net.backbone.parameters(), "lr": 1.2e-4},
                    {"params": list(net.binary.parameters()) + list(net.cause.parameters()), "lr": 5.0e-4},
                ],
                weight_decay=1e-2,
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-6)
            scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

            best_ap = -1.0
            best_state = None
            best_ep = 0
            t_f = time.time()

            for ep in range(epochs):
                sampler = WeightedRandomSampler(
                    torch.from_numpy(weights),
                    num_samples=samples_per_epoch,
                    replacement=True,
                    generator=torch.Generator().manual_seed(SEED + fold * 199 + ep),
                )
                tr_loader = DataLoader(tr_ds, batch_size=batch_size, sampler=sampler, num_workers=0, pin_memory=(device == "cuda"), drop_last=True)
                net.train()
                ep_loss = 0.0
                for xb, yb, cb in tr_loader:
                    xb = xb.to(device, non_blocking=True)
                    yb = yb.float().to(device, non_blocking=True)
                    cb = cb.to(device, non_blocking=True)
                    opt.zero_grad(set_to_none=True)

                    with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
                        z, c_log = net(xb)
                        soft_y = yb * 0.96 + 0.02
                        bce = F.binary_cross_entropy_with_logits(z, soft_y, reduction="none")
                        pt = torch.where(yb > 0.5, z.sigmoid(), 1.0 - z.sigmoid())
                        loss = (bce * (1.0 - pt).pow(1.5)).mean()
                        vc = (yb > 0.5) & (cb >= 0)
                        if vc.any():
                            loss = loss + 0.20 * F.cross_entropy(c_log[vc], cb[vc], label_smoothing=0.03)

                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    scaler.step(opt)
                    scaler.update()
                    ep_loss += float(loss.detach())

                sched.step()
                va_z, _ = infer_loader_v6clean(net, va_loader, device)
                ap = float(average_precision_score(y[va_idx], va_z))
                pos_gs = [g for g in ("G01", "G02", "G03", "G04") if np.any(grp[va_idx] == g)]
                pg_str = " ".join(f"{g}={average_precision_score(y[va_idx][grp[va_idx]==g], va_z[grp[va_idx]==g]):.4f}" for g in pos_gs)
                gc.log(f"[V6-Clean-Cnx F{fold}] ep={ep+1}/{epochs} loss={ep_loss/len(tr_loader):.4f} val_AP={ap:.4f} ({pg_str})")
                if ap > best_ap:
                    best_ap = ap
                    best_ep = ep + 1
                    best_state = {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for k, v in net.state_dict().items()}

            assert best_state is not None
            net.load_state_dict({k: v.float() for k, v in best_state.items()})
            tmp = ckpt_path.with_suffix(".tmp")
            torch.save({"state": best_state, "best_ap": best_ap, "best_ep": best_ep, "fold": fold}, tmp)
            os.replace(tmp, ckpt_path)
            gc.log(f"[V6-Clean-Cnx F{fold}] Saved {ckpt_path.name} (best_ep={best_ep}, val_AP={best_ap:.4f}, {time.time()-t_f:.1f}s)")

        # Leak-free negative-tail calibration on 4,000 train negatives
        tr_neg_idx = tr_idx[y[tr_idx] < 0.5]
        rng = np.random.RandomState(SEED + fold)
        cal_idx = rng.choice(tr_neg_idx, size=min(4000, len(tr_neg_idx)), replace=False)
        cal_ds = V6CleanDomainDataset(tensors_tr, y, cause_local, cal_idx, augment=False)
        cal_loader = DataLoader(cal_ds, batch_size=128, num_workers=0, pin_memory=(device == "cuda"))
        z_tr_neg, _ = infer_loader_v6clean(net, cal_loader, device)
        q50 = float(np.median(z_tr_neg))
        q99 = float(np.percentile(z_tr_neg, 99.0))
        scale = max(q99 - q50, 0.5)

        fz, fc = infer_loader_v6clean(net, va_loader, device)
        oof_z[va_idx] = fz
        oof_z_cal[va_idx] = (fz - q50) / scale
        oof_c[va_idx] = fc

        tz, tc = infer_u8_array(net, tensors_te, device, batch_size=128)
        te_z += tz / 4.0
        te_z_cal += ((tz - q50) / scale) / 4.0
        te_c += tc / 4.0

        vm = np.flatnonzero(val_fold_logo == fold)
        if len(vm) > 0:
            vz, _ = infer_u8_array(net, val_tens[vm], device, batch_size=128)
            val_z[vm] = vz

        cz, cc = infer_u8_array(net, col_tens, device, batch_size=128)
        col_z += cz / 4.0
        col_c += cc / 4.0
        gc.log(f"[V6-Clean-Cnx F{fold}] cal q50={q50:.2f}, q99={q99:.2f}, sc={scale:.2f} | fold_AP={average_precision_score(y[va_idx], fz):.4f}")

        del net
        torch.cuda.empty_cache()

    logo_ap = float(average_precision_score(y, oof_z_cal))
    per_group_ap = {g: round(float(average_precision_score(y[grp == g], oof_z_cal[grp == g])), 4) for g in ("G01", "G02", "G03", "G04")}
    f1, pr, rc, ib_ap = _best_f1(y_val, val_z)
    gc.log(f"\n[V6-Clean-Cnx] STRICT 4-FOLD CLEAN LOGO AP (cal) = {logo_ap:.4f} | per_group = {per_group_ap}")
    gc.log(f"[V6-Clean-Cnx] Clean Ironbow Val (strict F0/F2 OOF): AP={ib_ap:.4f}, bestF1={f1:.4f} (P={pr:.4f}, R={rc:.4f}) in {time.time()-t0:.1f}s")
    return {
        "oof_z": oof_z, "oof_z_cal": oof_z_cal, "oof_cause": oof_c,
        "te_z": te_z, "te_z_cal": te_z_cal, "te_cause": te_c,
        "val_z": val_z, "col_z": col_z, "col_c": col_c,
        "logo_ap": logo_ap, "per_group_ap": per_group_ap,
        "ironbow_val_ap": ib_ap, "ironbow_val_f1": f1,
    }


def _calibrate_val_per_fold(val_z: np.ndarray, y_val: np.ndarray, val_fold_logo: np.ndarray) -> np.ndarray:
    """Calibrate raw validation logits per LOGO fold by (q50, q85) of that fold's negative panels."""
    val_z_cal = np.zeros_like(val_z, dtype=np.float32)
    for fold in sorted(set(int(f) for f in val_fold_logo)):
        vm = val_fold_logo == fold
        neg = vm & (y_val == 0)
        q50 = float(np.median(val_z[neg]))
        q85 = float(np.percentile(val_z[neg], 85.0))
        sc = max(q85 - q50, 0.25)
        val_z_cal[vm] = (val_z[vm] - q50) / sc
    return val_z_cal


def score_val_only_all(
    val_tens: np.ndarray,
    y_val: np.ndarray,
    val_fold_logo: np.ndarray,
    device: str,
) -> dict[str, tuple[np.ndarray, np.ndarray, float, float]]:
    """Fast OOF re-scoring on refreshed v6_ironbow_clean_val_tensors.npy using saved checkpoints (ZERO retraining)."""
    specs = [
        ("v4_cnx_s1", ART4 / "convnext_tiny_fold{}.pt", lambda: v4cnn.V4VisionNet("convnext_tiny.in12k_ft_in1k", pretrained=False), 128),
        ("v4_cnx_s2", ART4 / "convnext_tiny_s2_fold{}.pt", lambda: v4cnn.V4VisionNet("convnext_tiny.in12k_ft_in1k", pretrained=False), 128),
        ("v4_resnet34", ART4 / "resnet34_fold{}.pt", lambda: v4cnn.V4VisionNet("resnet34.a1_in1k", pretrained=False), 192),
        ("v5_maxvit", ART5 / "maxvit_fold{}.pt", lambda: v5mv.V5MaxViTNet(pretrained=False), 64),
        ("v6_clean_cnx", ART6 / "v6_clean_cnx_fold{}.pt", lambda: v4cnn.V4VisionNet("convnext_tiny.in12k_ft_in1k", pretrained=False), 128),
    ]
    out: dict[str, tuple[np.ndarray, np.ndarray, float, float]] = {}
    folds_needed = sorted(set(int(f) for f in val_fold_logo))
    for name, ck_pat, net_fn, bs in specs:
        t0 = time.time()
        val_z = np.zeros(len(val_tens), dtype=np.float32)
        for fold in folds_needed:
            ck = torch.load(Path(str(ck_pat).format(fold)), map_location="cpu", weights_only=False)
            net = net_fn().to(device)
            net.load_state_dict({k: v.float() for k, v in ck["state"].items()})
            vm = np.flatnonzero(val_fold_logo == fold)
            vz, _ = infer_u8_array(net, val_tens[vm], device, batch_size=bs)
            val_z[vm] = vz
            del net
            torch.cuda.empty_cache()
        val_z_cal = _calibrate_val_per_fold(val_z, y_val, val_fold_logo)
        f1, pr, rc, ap = _best_f1(y_val, val_z_cal)
        gc.log(f"[Val-Cal {name:12s}] Clean Ironbow Val (per-fold q50/q85): AP={ap:.4f}, bestF1={f1:.4f} (P={pr:.4f}, R={rc:.4f}) in {time.time()-t0:.1f}s")
        out[name] = (val_z, val_z_cal, ap, f1)
    return out


def main(refresh: bool = False, rescore_val: bool = False) -> dict[str, Any]:
    out_path = ART6 / "v6_model_preds.pkl"
    if rescore_val and out_path.exists():
        t0 = time.time()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        with out_path.open("rb") as f:
            preds = pickle.load(f)
        with (ART6 / "v6_rpure_meta.pkl").open("rb") as f:
            meta = pickle.load(f)
        val_tens = np.load(ART6 / "v6_ironbow_clean_val_tensors.npy", mmap_mode="r")
        y_val = meta["y_val"].astype(np.int32)
        val_fold_logo = np.array([LOGO_FOLD[str(g)] for g in meta["groups_val"]], dtype=np.int32)
        gc.log("=== Re-scoring All 5 Models on Clean Ironbow Val (Strict F0/F2 OOF + Per-Fold Cal) ===")
        res_v = score_val_only_all(val_tens, y_val, val_fold_logo, device)
        for nm in ("v4_cnx_s1", "v4_cnx_s2", "v4_resnet34", "v5_maxvit"):
            vz, vzc, ap, f1 = res_v[nm]
            preds["existing"][nm]["val_z"] = vz
            preds["existing"][nm]["val_z_cal"] = vzc
            preds["existing"][nm]["ironbow_val_ap"] = ap
            preds["existing"][nm]["ironbow_val_f1"] = f1
        vz, vzc, ap, f1 = res_v["v6_clean_cnx"]
        preds["v6_clean_cnx"]["val_z"] = vz
        preds["v6_clean_cnx"]["val_z_cal"] = vzc
        preds["v6_clean_cnx"]["ironbow_val_ap"] = ap
        preds["v6_clean_cnx"]["ironbow_val_f1"] = f1
        tmp = out_path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            pickle.dump(preds, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, out_path)
        gc.log(f"Updated {out_path.name} in {time.time()-t0:.1f}s")
        return preds

    if out_path.exists() and not refresh:
        gc.log(f"Reusing cached {out_path.name}")
        with out_path.open("rb") as f:
            return pickle.load(f)

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with (gc.ART_DIR / "features_IR_v1.pkl").open("rb") as f:
        pack_ir = pickle.load(f)
    with (ART4 / "v4_ir_data.pkl").open("rb") as f:
        v4d = pickle.load(f)
    with (ART6 / "v6_rpure_meta.pkl").open("rb") as f:
        meta = pickle.load(f)

    tensors_tr = np.load(ART4 / "v4_tensors_tr.npy", mmap_mode="r")
    tensors_te = np.load(ART4 / "v4_tensors_te.npy", mmap_mode="r")
    col_tens = np.load(ART6 / "v6_col_rpure_tensors.npy", mmap_mode="r")
    val_tens = np.load(ART6 / "v6_ironbow_clean_val_tensors.npy", mmap_mode="r")

    y = pack_ir["y_anom"].astype(np.int32)
    grp = pack_ir["row_groups"]
    fold_logo = np.array([LOGO_FOLD[str(g)] for g in grp], dtype=np.int32)
    ir_cause_map = {gc.CAUSES.index(c): i for i, c in enumerate(gc.IR_CAUSES)}
    y_c_all = pack_ir["matched_cause"]
    cause_local = np.array([ir_cause_map.get(int(c), -1) if y[i] == 1 else -1 for i, c in enumerate(y_c_all)], dtype=np.int64)
    j_r995 = v4d["feat_names"].index("r_p995")
    hard_neg = (y == 0) & (v4d["F_tr"][:, j_r995] > 3.2)

    y_val = meta["y_val"].astype(np.int32)
    val_fold_logo = np.array([LOGO_FOLD[str(g)] for g in meta["groups_val"]], dtype=np.int32)

    gc.log("=== Scoring 4 Proven 4-Fold Vision Models on Clean R_pure ===")
    existing = score_existing_models(val_tens, col_tens, y_val, val_fold_logo, device)

    gc.log("\n=== Training Clean R_pure-Aware V6-Clean-ConvNeXt-Tiny (4-Fold LOGO) ===")
    v6_cnx = train_v6_clean_cnx(
        tensors_tr=tensors_tr, tensors_te=tensors_te, val_tens=val_tens, col_tens=col_tens,
        y=y, cause_local=cause_local, grp=grp, fold_logo=fold_logo, hard_neg=hard_neg,
        y_val=y_val, val_fold_logo=val_fold_logo, device=device, refresh=refresh,
    )

    out = {"existing": existing, "v6_clean_cnx": v6_cnx}
    tmp = out_path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, out_path)
    gc.log(f"\nStep 2 finished cleanly in {time.time()-t0:.1f}s -> {out_path}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--rescore-val", action="store_true")
    args = parser.parse_args()
    main(refresh=args.refresh, rescore_val=args.rescore_val)
