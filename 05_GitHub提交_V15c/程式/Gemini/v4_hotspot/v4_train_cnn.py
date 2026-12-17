"""V4 Step 2: Train 4-Fold Strict LOGO Deep Vision Backbones (ConvNeXt-Tiny & ResNet-34)."""
from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCH_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache", "torch"))

import argparse
import collections
import math
import pickle
import random
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import timm
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from sklearn.metrics import average_precision_score

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import gemini_common as gc

ART4 = CODE_DIR / "artifacts_v4"
ART4.mkdir(parents=True, exist_ok=True)

SEED = 20261125
H4, W4 = 128, 80
Q_LO, Q_HI = -3.0, 12.0

LOGO_FOLD = {
    "G04": 0, "G06": 0, "G09": 0,
    "G01": 1, "G05": 1, "G08": 1,
    "G02": 2, "G11": 2, "G12": 2,
    "G03": 3, "G07": 3, "G10": 3,
}


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class V4VisionNet(nn.Module):
    def __init__(self, timm_name: str, dropout: float = 0.30, pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model(timm_name, pretrained=pretrained, num_classes=0)
        dim = self.backbone.num_features
        self.dropout = nn.Dropout(dropout)
        self.binary = nn.Linear(dim, 1)
        self.cause = nn.Linear(dim, len(gc.IR_CAUSES))
        nn.init.zeros_(self.binary.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.dropout(self.backbone(x))
        return self.binary(feat).squeeze(1), self.cause(feat)


class V4TensorDataset(Dataset):
    def __init__(
        self,
        tensors_u8: np.ndarray,
        y: np.ndarray,
        cause_local: np.ndarray,
        ids: np.ndarray,
        augment: bool = False,
        allow_vflip: bool = True,
    ):
        self.tensors = tensors_u8
        self.y = y
        self.cause = cause_local
        self.ids = ids
        self.augment = augment
        self.allow_vflip = allow_vflip
        self.neutral_u8 = int(round((0.0 - Q_LO) / (Q_HI - Q_LO) * 255.0))

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        idx = int(self.ids[i])
        arr = np.array(self.tensors[idx], copy=True)

        if self.augment:
            if random.random() < 0.5:
                arr = arr[:, ::-1].copy()
            if self.allow_vflip and random.random() < 0.5:
                arr = arr[::-1].copy()
            if random.random() < 0.65:
                M = cv2.getRotationMatrix2D(
                    (W4 * 0.5, H4 * 0.5),
                    random.uniform(-3.0, 3.0),
                    random.uniform(0.95, 1.05),
                )
                M[0, 2] += random.uniform(-0.03 * W4, 0.03 * W4)
                M[1, 2] += random.uniform(-0.03 * H4, 0.03 * H4)
                arr = cv2.warpAffine(
                    arr, M, (W4, H4),
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(self.neutral_u8, self.neutral_u8, self.neutral_u8),
                )

        # Invert uint8 [0, 255] back to physical sigma units [-3.0, 12.0]
        x = arr.astype(np.float32) / 255.0 * (Q_HI - Q_LO) + Q_LO

        if self.augment:
            if random.random() < 0.75:
                gain = random.uniform(0.82, 1.22)
                x = x * gain
            if random.random() < 0.60:
                gx = np.linspace(-1.0, 1.0, W4, dtype=np.float32)[None, :]
                gy = np.linspace(-1.0, 1.0, H4, dtype=np.float32)[:, None]
                for ch in (0, 1):
                    ax = random.uniform(-0.6, 0.6)
                    ay = random.uniform(-0.6, 0.6)
                    x[:, :, ch] += ax * gx + ay * gy

        return (
            torch.from_numpy(x.transpose(2, 0, 1).copy()),
            float(self.y[idx]),
            int(self.cause[idx]),
        )


def _synthesize_batch_sigma(xb: torch.Tensor, yb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Inject realistic hotspots (spot / string / module) in sigma units on 25% of negative items."""
    neg_idx = torch.nonzero(yb < 0.5, as_tuple=False).squeeze(1)
    if len(neg_idx) == 0:
        return xb, yb, torch.zeros_like(yb)
    k = max(1, len(neg_idx) // 4)
    chosen = neg_idx[torch.randperm(len(neg_idx), device=xb.device)[:k]]
    syn_x = xb[chosen].clone()
    _, _, H, W = syn_x.shape

    yy = torch.linspace(-1.0, 1.0, H, device=xb.device).view(1, H, 1)
    xx = torch.linspace(-1.0, 1.0, W, device=xb.device).view(1, 1, W)

    for b in range(k):
        u = random.random()
        if u < 0.45:
            # Cell / Internal spot avoiding top/bottom-center junction box
            while True:
                cy = random.uniform(-0.85, 0.85)
                cx = random.uniform(-0.80, 0.80)
                if not (abs(cx) < 0.30 and abs(cy) > 0.78):
                    break
            sy = random.uniform(0.05, 0.16)
            sx = random.uniform(0.07, 0.22)
            amp = random.uniform(4.0, 12.0)
            dist2 = ((yy[0] - cy) / sy) ** 2 + ((xx[0] - cx) / sx) ** 2
            if random.random() < 0.4:
                blob = torch.exp(-0.5 * (dist2 ** 1.5))
            else:
                blob = torch.exp(-0.5 * dist2)
            if random.random() < 0.25:
                # Saturated Ironbow isotherm core (+9 sigma) with slight negative dip ring (-1.5 sigma)
                core_amp = random.uniform(7.5, 11.0)
                ring = torch.exp(-0.5 * (((yy[0] - cy) / (sy * 1.9)) ** 2 + ((xx[0] - cx) / (sx * 1.9)) ** 2))
                delta = core_amp * blob - 1.5 * (ring - blob).clamp(min=0.0)
            else:
                delta = amp * blob
            for ch in (0, 1, 2):
                syn_x[b, ch] += delta

        elif u < 0.80:
            # String stripe (vertical or horizontal full-length) with smooth 2px edge
            amp = random.uniform(3.0, 9.0)
            if random.random() < 0.65:
                width = random.uniform(0.22, 0.38)
                cx = random.uniform(-1.0 + width, 1.0 - width)
                edge_s = 2.0 / (W * 0.5)
                mask = torch.sigmoid((width - torch.abs(xx[0] - cx)) / edge_s).expand(H, W)
            else:
                height = random.uniform(0.22, 0.38)
                cy = random.uniform(-1.0 + height, 1.0 - height)
                edge_s = 2.0 / (H * 0.5)
                mask = torch.sigmoid((height - torch.abs(yy[0] - cy)) / edge_s).expand(H, W)
            delta = amp * mask
            for ch in (0, 1, 2):
                syn_x[b, ch] += delta

        else:
            # Partial / Whole module warm zone
            amp = random.uniform(2.5, 6.5)
            frac = random.uniform(0.40, 0.95)
            # Ch1 gets full warm zone
            syn_x[b, 1] += amp * random.uniform(0.85, 1.05)
            # Ch0 and Ch2 get partial/non-linear warm zone
            cy = random.uniform(-0.4, 0.4)
            cx = random.uniform(-0.4, 0.4)
            sy = random.uniform(0.35, 0.85) * math.sqrt(frac)
            sx = random.uniform(0.35, 0.85) * math.sqrt(frac)
            blob = torch.exp(-0.5 * (((yy[0] - cy) / sy) ** 2 + ((xx[0] - cx) / sx) ** 2))
            part = amp * blob * random.uniform(0.6, 1.0)
            syn_x[b, 0] += part
            syn_x[b, 2] += part

    syn_y = torch.ones(k, device=xb.device, dtype=yb.dtype)
    is_syn = torch.cat([torch.zeros_like(yb), torch.ones_like(syn_y)])
    return torch.cat([xb, syn_x], dim=0), torch.cat([yb, syn_y], dim=0), is_syn


@torch.inference_mode()
def infer_loader(net: nn.Module, loader: DataLoader, device: str, tta_4way: bool = False) -> tuple[np.ndarray, np.ndarray]:
    net.eval()
    zs, cs = [], []
    for xb, _, _ in loader:
        xt = xb.to(device, non_blocking=True) / 3.0
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
            z0, c0 = net(xt)
            z1, c1 = net(torch.flip(xt, dims=[-1]))
            if tta_4way:
                z2, c2 = net(torch.flip(xt, dims=[-2]))
                z3, c3 = net(torch.flip(xt, dims=[-2, -1]))
                zm = 0.25 * (z0.float() + z1.float() + z2.float() + z3.float())
                cm = 0.25 * (c0.float() + c1.float() + c2.float() + c3.float())
            else:
                zm = 0.5 * (z0.float() + z1.float())
                cm = 0.5 * (c0.float() + c1.float())
        zs.append(zm.cpu().numpy())
        cs.append(cm.cpu().numpy())
    return np.concatenate(zs, axis=0), np.concatenate(cs, axis=0)


def build_group_balanced_weights(
    tr_idx: np.ndarray,
    y: np.ndarray,
    grp: np.ndarray,
    hard_neg: np.ndarray,
) -> np.ndarray:
    """28% positive (1/sqrt(cnt) balanced across positive groups), 72% negative (balanced across groups, 2.5x hard neg)."""
    pos_counts = collections.Counter(str(grp[i]) for i in tr_idx if y[i] == 1)
    neg_groups = sorted({str(grp[i]) for i in tr_idx if y[i] == 0})
    pos_denom = sum(math.sqrt(v) for v in pos_counts.values())

    neg_group_w_sum: dict[str, float] = collections.defaultdict(float)
    raw_neg = np.ones(len(tr_idx), dtype=np.float64)
    for k_i, row_i in enumerate(tr_idx):
        if y[row_i] == 0:
            w = 2.5 if hard_neg[row_i] else 1.0
            raw_neg[k_i] = w
            neg_group_w_sum[str(grp[row_i])] += w

    n_neg_grps = max(len(neg_groups), 1)
    weights = np.empty(len(tr_idx), dtype=np.float64)
    for k_i, row_i in enumerate(tr_idx):
        g = str(grp[row_i])
        if y[row_i] == 1:
            weights[k_i] = 0.28 / max(pos_denom * math.sqrt(pos_counts[g]), 1.0)
        else:
            weights[k_i] = 0.72 * (raw_neg[k_i] / max(n_neg_grps * neg_group_w_sum[g], 1.0))
    return weights


def train_backbone_logo(
    arch_tag: str,
    timm_name: str,
    lr_backbone: float,
    lr_head: float,
    weight_decay: float,
    freeze_bn: bool,
    tensors_tr: np.ndarray,
    tensors_te: np.ndarray,
    y: np.ndarray,
    cause_local: np.ndarray,
    grp: np.ndarray,
    fold_logo: np.ndarray,
    hard_neg: np.ndarray,
    epochs: int = 12,
    samples_per_epoch: int = 4800,
    batch_size: int = 64,
    refresh: bool = False,
    seed_offset: int = 0,
    allow_vflip: bool = True,
) -> dict[str, Any]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    oof_z = np.zeros(len(y), dtype=np.float32)
    oof_z_cal = np.zeros(len(y), dtype=np.float32)
    oof_c = np.zeros((len(y), len(gc.IR_CAUSES)), dtype=np.float32)
    te_z = np.zeros(len(tensors_te), dtype=np.float32)
    te_z_cal = np.zeros(len(tensors_te), dtype=np.float32)
    te_c = np.zeros((len(tensors_te), len(gc.IR_CAUSES)), dtype=np.float32)

    te_ds = V4TensorDataset(tensors_te, np.zeros(len(tensors_te), dtype=np.float32), np.full(len(tensors_te), -1, dtype=np.int32), np.arange(len(tensors_te)), augment=False)
    te_loader = DataLoader(te_ds, batch_size=batch_size * 2, num_workers=0, pin_memory=(device == "cuda"))

    for fold in range(4):
        ckpt_path = ART4 / f"{arch_tag}_fold{fold}.pt"
        tr_idx = np.flatnonzero(fold_logo != fold)
        va_idx = np.flatnonzero(fold_logo == fold)
        va_ds = V4TensorDataset(tensors_tr, y, cause_local, va_idx, augment=False)
        va_loader = DataLoader(va_ds, batch_size=batch_size * 2, num_workers=0, pin_memory=(device == "cuda"))

        if ckpt_path.exists() and not refresh:
            gc.log(f"[{arch_tag}] Reusing {ckpt_path.name}")
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            net = V4VisionNet(timm_name, dropout=0.30, pretrained=False).to(device)
            net.load_state_dict(ck["state"])
        else:
            seed_all(SEED + seed_offset + fold * 53 + (1000 if "resnet34" in arch_tag else 0))
            weights = build_group_balanced_weights(tr_idx, y, grp, hard_neg)
            tr_ds = V4TensorDataset(tensors_tr, y, cause_local, tr_idx, augment=True, allow_vflip=allow_vflip)

            net = V4VisionNet(timm_name, dropout=0.30, pretrained=True).to(device)
            opt = torch.optim.AdamW(
                [
                    {"params": net.backbone.parameters(), "lr": lr_backbone},
                    {"params": list(net.binary.parameters()) + list(net.cause.parameters()), "lr": lr_head},
                ],
                weight_decay=weight_decay,
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr_backbone * 0.05)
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
                    generator=torch.Generator().manual_seed(SEED + seed_offset + fold * 197 + ep),
                )
                tr_loader = DataLoader(
                    tr_ds, batch_size=batch_size, sampler=sampler,
                    num_workers=0, pin_memory=(device == "cuda"), drop_last=True,
                )
                net.train()
                if freeze_bn:
                    for m_layer in net.modules():
                        if isinstance(m_layer, nn.BatchNorm2d):
                            m_layer.eval()

                ep_loss = 0.0
                for xb, yb, cb in tr_loader:
                    xb = xb.to(device, non_blocking=True)
                    yb = yb.float().to(device, non_blocking=True)
                    cb = cb.to(device, non_blocking=True)

                    xb, yb, is_syn = _synthesize_batch_sigma(xb, yb)
                    xb_in = xb / 3.0
                    opt.zero_grad(set_to_none=True)

                    with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
                        z, c_log = net(xb_in)
                        soft_y = yb * 0.96 + 0.02
                        bce = F.binary_cross_entropy_with_logits(z, soft_y, reduction="none")
                        pt = torch.where(yb > 0.5, z.sigmoid(), 1.0 - z.sigmoid())
                        sample_w = torch.where(is_syn > 0.5, 0.70, 1.0)
                        loss = (bce * (1.0 - pt).pow(1.5) * sample_w).mean()

                        n_orig = len(cb)
                        valid_c = (yb[:n_orig] > 0.5) & (cb >= 0)
                        if valid_c.any():
                            loss = loss + 0.20 * F.cross_entropy(c_log[:n_orig][valid_c], cb[valid_c], label_smoothing=0.03)

                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                    scaler.step(opt)
                    scaler.update()
                    ep_loss += float(loss.detach())

                sched.step()
                va_z, _ = infer_loader(net, va_loader, device, tta_4way=False)
                ap = float(average_precision_score(y[va_idx], va_z))
                pos_grps = [g for g in ("G01", "G02", "G03", "G04") if np.any(grp[va_idx] == g)]
                pg_str = " ".join(f"{g}={average_precision_score(y[va_idx][grp[va_idx]==g], va_z[grp[va_idx]==g]):.4f}" for g in pos_grps)
                gc.log(f"[{arch_tag} F{fold}] ep={ep+1:2d}/{epochs} loss={ep_loss/len(tr_loader):.4f} val_AP={ap:.4f} ({pg_str})")

                if ap > best_ap:
                    best_ap = ap
                    best_ep = ep + 1
                    best_state = {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for k, v in net.state_dict().items()}

            assert best_state is not None
            net.load_state_dict({k: v.float() for k, v in best_state.items()})
            tmp = ckpt_path.with_suffix(".tmp")
            torch.save({"state": best_state, "best_ap": best_ap, "best_ep": best_ep, "arch": timm_name, "fold": fold}, tmp)
            os.replace(tmp, ckpt_path)
            gc.log(f"[{arch_tag} F{fold}] Saved {ckpt_path.name} (best_ep={best_ep}, val_AP={best_ap:.4f}, {time.time()-t_f:.1f}s)")

        # Leak-free per-fold negative-tail logit calibration on 4,000 train negatives
        tr_neg_idx = tr_idx[y[tr_idx] < 0.5]
        rng = np.random.RandomState(SEED + fold)
        cal_idx = rng.choice(tr_neg_idx, size=min(4000, len(tr_neg_idx)), replace=False)
        cal_ds = V4TensorDataset(tensors_tr, y, cause_local, cal_idx, augment=False)
        cal_loader = DataLoader(cal_ds, batch_size=batch_size * 2, num_workers=0, pin_memory=(device == "cuda"))
        z_tr_neg, _ = infer_loader(net, cal_loader, device, tta_4way=False)
        q50 = float(np.median(z_tr_neg))
        q99 = float(np.percentile(z_tr_neg, 99.0))
        scale = max(q99 - q50, 0.5)

        # 2-way TTA (orig+hflip) OOF and Test inference
        fz, fc = infer_loader(net, va_loader, device, tta_4way=False)
        oof_z[va_idx] = fz
        oof_z_cal[va_idx] = (fz - q50) / scale
        oof_c[va_idx] = fc

        tz, tc = infer_loader(net, te_loader, device, tta_4way=False)
        te_z += tz / 4.0
        te_z_cal += ((tz - q50) / scale) / 4.0
        te_c += tc / 4.0
        gc.log(f"[{arch_tag} F{fold}] 2-way cal: q50={q50:.2f}, q99={q99:.2f}, scale={scale:.2f} | fold_AP={average_precision_score(y[va_idx], fz):.4f}")

        del net
        if device == "cuda":
            torch.cuda.empty_cache()

    all_ap = float(average_precision_score(y, oof_z))
    all_ap_cal = float(average_precision_score(y, oof_z_cal))
    per_g = {g: round(float(average_precision_score(y[grp == g], oof_z[grp == g])), 4) for g in ("G01", "G02", "G03", "G04")}
    gc.log(f"==> [{arch_tag}] STRICT 4-FOLD LOGO OOF AP (2-way TTA): raw={all_ap:.4f}, cal={all_ap_cal:.4f} | per_group={per_g}")
    return {
        "oof_z": oof_z,
        "oof_z_cal": oof_z_cal,
        "oof_cause": oof_c,
        "te_z": te_z,
        "te_z_cal": te_z_cal,
        "te_cause": te_c,
        "logo_ap": all_ap,
        "logo_ap_cal": all_ap_cal,
        "per_group_ap": per_g,
    }


def main(refresh: bool = False, recompute_preds: bool = False, epochs: int = 12, batch_size: int = 64) -> dict[str, Any]:
    out_path = ART4 / "v4_cnn_preds.pkl"
    if out_path.exists() and not refresh and not recompute_preds:
        gc.log(f"Reusing cached {out_path.name}")
        with out_path.open("rb") as f:
            return pickle.load(f)

    with (gc.ART_DIR / "features_IR_v1.pkl").open("rb") as f:
        pack_ir = pickle.load(f)
    with (ART4 / "v4_ir_data.pkl").open("rb") as f:
        v4_data = pickle.load(f)

    tensors_tr = np.load(ART4 / "v4_tensors_tr.npy", mmap_mode="r")
    tensors_te = np.load(ART4 / "v4_tensors_te.npy", mmap_mode="r")

    y = pack_ir["y_anom"].astype(np.float32)
    grp = pack_ir["row_groups"]
    fold_logo = np.array([LOGO_FOLD[str(g)] for g in grp], dtype=np.int32)

    # Map matched_cause (2,3,4,5 -> 0,1,2,3)
    mc = pack_ir["matched_cause"]
    cause_local = np.full(len(y), -1, dtype=np.int64)
    for idx_local, cname in enumerate(gc.IR_CAUSES):
        cid = gc.CAUSES.index(cname)
        cause_local[mc == cid] = idx_local

    names = v4_data["feat_names"]
    r_p995 = v4_data["F_tr"][:, names.index("r_p995")]
    d_p995 = v4_data["F_tr"][:, names.index("d_p995")]
    hard_neg = (y < 0.5) & ((r_p995 >= 3.0) | (d_p995 >= 3.0))
    gc.log(f"Loaded tensors: tr={tensors_tr.shape}, te={tensors_te.shape}, pos={int(y.sum())}, hard_neg={int(hard_neg.sum())}")

    res_cnx = train_backbone_logo(
        arch_tag="convnext_tiny",
        timm_name="convnext_tiny.in12k_ft_in1k",
        lr_backbone=8e-5,
        lr_head=5e-4,
        weight_decay=1e-2,
        freeze_bn=False,
        tensors_tr=tensors_tr,
        tensors_te=tensors_te,
        y=y,
        cause_local=cause_local,
        grp=grp,
        fold_logo=fold_logo,
        hard_neg=hard_neg,
        epochs=epochs,
        samples_per_epoch=4800,
        batch_size=batch_size,
        refresh=refresh,
    )

    res_cnx_s2 = train_backbone_logo(
        arch_tag="convnext_tiny_s2",
        timm_name="convnext_tiny.in12k_ft_in1k",
        lr_backbone=6e-5,
        lr_head=5e-4,
        weight_decay=1e-2,
        freeze_bn=False,
        tensors_tr=tensors_tr,
        tensors_te=tensors_te,
        y=y,
        cause_local=cause_local,
        grp=grp,
        fold_logo=fold_logo,
        hard_neg=hard_neg,
        epochs=10,
        samples_per_epoch=4800,
        batch_size=batch_size,
        refresh=refresh,
        seed_offset=7777,
        allow_vflip=False,
    )

    res_r34 = train_backbone_logo(
        arch_tag="resnet34",
        timm_name="resnet34.a1_in1k",
        lr_backbone=1.2e-4,
        lr_head=5e-4,
        weight_decay=1e-3,
        freeze_bn=True,
        tensors_tr=tensors_tr,
        tensors_te=tensors_te,
        y=y,
        cause_local=cause_local,
        grp=grp,
        fold_logo=fold_logo,
        hard_neg=hard_neg,
        epochs=epochs,
        samples_per_epoch=4800,
        batch_size=batch_size,
        refresh=refresh,
    )

    out = {
        "fold_logo": fold_logo,
        "convnext_tiny": res_cnx,
        "convnext_tiny_s2": res_cnx_s2,
        "resnet34": res_r34,
    }
    tmp = out_path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, out_path)
    gc.log(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--recompute-preds", action="store_true")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    main(refresh=args.refresh, recompute_preds=args.recompute_preds, epochs=args.epochs, batch_size=args.batch_size)
