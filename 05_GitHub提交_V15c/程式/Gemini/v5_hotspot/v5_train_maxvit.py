"""V5 Step 2: Train 4-Fold Strict LOGO MaxViT-Tiny on V4 Scale-Invariant Tensors with Synthetic Ironbow Clipping."""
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
from sklearn.metrics import average_precision_score
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import gemini_common as gc

ART4 = CODE_DIR / "artifacts_v4"
ART5 = CODE_DIR / "artifacts_v5"
ART5.mkdir(parents=True, exist_ok=True)

SEED = 20261127
H4, W4 = 128, 80
Q_LO, Q_HI = -3.0, 12.0
NEUTRAL_U8 = int(round((0.0 - Q_LO) / (Q_HI - Q_LO) * 255.0))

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


class V5MaxViTNet(nn.Module):
    def __init__(self, pretrained: bool = True, dropout: float = 0.30):
        super().__init__()
        self.backbone = timm.create_model(
            "maxvit_tiny_tf_224.in1k",
            pretrained=pretrained,
            num_classes=0,
            in_chans=3,
        )
        dim = self.backbone.num_features
        self.dropout = nn.Dropout(dropout)
        self.binary = nn.Linear(dim, 1)
        self.cause = nn.Linear(dim, len(gc.IR_CAUSES))
        nn.init.zeros_(self.binary.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.shape[-2:] != (224, 224):
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        feat = self.dropout(self.backbone(x))
        return self.binary(feat).squeeze(1), self.cause(feat)


class V5MaxViTDataset(Dataset):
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
            if random.random() < 0.65:
                M = cv2.getRotationMatrix2D(
                    (W4 * 0.5, H4 * 0.5),
                    random.uniform(-3.0, 3.0),
                    random.uniform(0.95, 1.05),
                )
                M[0, 2] += random.uniform(-0.03 * W4, 0.03 * W4)
                M[1, 2] += random.uniform(-0.03 * H4, 0.03 * H4)
                arr = cv2.warpAffine(arr, M, (W4, H4), borderValue=(NEUTRAL_U8, NEUTRAL_U8, NEUTRAL_U8))

        x = arr.astype(np.float32) / 255.0 * (Q_HI - Q_LO) + Q_LO

        if self.augment:
            # Synthetic Ironbow top-end clipping & vignetting compression
            if random.random() < 0.50:
                clip_hi = random.uniform(4.0, 9.0)
                x = np.minimum(x, clip_hi)
            if random.random() < 0.75:
                x = x * random.uniform(0.75, 1.25) + random.uniform(-0.30, 0.30)
            sig_n = random.uniform(0.0, 0.15)
            if sig_n > 0.02:
                x = x + np.random.normal(0.0, sig_n, size=x.shape).astype(np.float32)

        x = np.clip(x, -4.0, 12.0).transpose(2, 0, 1).astype(np.float32) / 3.0
        return torch.from_numpy(x), float(self.y[idx]), int(self.cause[idx])


def build_group_balanced_weights(tr_idx: np.ndarray, y: np.ndarray, grp: np.ndarray, hard_neg: np.ndarray) -> np.ndarray:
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
            weights[k_i] = 0.30 / max(pos_denom * math.sqrt(pos_counts[g]), 1.0)
        else:
            weights[k_i] = 0.70 * (raw_neg[k_i] / max(n_neg_grps * neg_group_w_sum[g], 1.0))
    return weights


@torch.no_grad()
def infer_loader(net: nn.Module, loader: DataLoader, device: str) -> tuple[np.ndarray, np.ndarray]:
    net.eval()
    zs, cs = [], []
    for xb, _, _ in loader:
        xt = xb.to(device, non_blocking=True)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
            z0, c0 = net(xt)
            z1, c1 = net(torch.flip(xt, dims=[-1]))
            zm = 0.5 * (z0.float() + z1.float())
            cm = 0.5 * (c0.float() + c1.float())
        zs.append(zm.cpu().numpy())
        cs.append(cm.cpu().numpy())
    return np.concatenate(zs, axis=0), np.concatenate(cs, axis=0)


def main(refresh: bool = False, batch_size: int = 24) -> dict[str, Any]:
    out_path = ART5 / "v5_maxvit_preds.pkl"
    if out_path.exists() and not refresh:
        gc.log(f"Reusing cached {out_path.name}")
        with out_path.open("rb") as f:
            return pickle.load(f)

    t0 = time.time()
    with (gc.ART_DIR / "features_IR_v1.pkl").open("rb") as f:
        pack_ir = pickle.load(f)
    with (ART4 / "v4_ir_data.pkl").open("rb") as f:
        v4d = pickle.load(f)

    tensors_tr = np.load(ART4 / "v4_tensors_tr.npy", mmap_mode="r")
    tensors_te = np.load(ART4 / "v4_tensors_te.npy", mmap_mode="r")

    y = pack_ir["y_anom"].astype(np.int32)
    grp = pack_ir["row_groups"]
    fold_logo = np.array([LOGO_FOLD[str(g)] for g in grp], dtype=np.int32)
    ir_cause_map = {gc.CAUSES.index(c): i for i, c in enumerate(gc.IR_CAUSES)}
    y_c_all = pack_ir["matched_cause"]
    cause_local = np.array([ir_cause_map.get(int(c), -1) if y[i] == 1 else -1 for i, c in enumerate(y_c_all)], dtype=np.int64)

    j_r995 = v4d["feat_names"].index("r_p995")
    hard_neg = (y == 0) & (v4d["F_tr"][:, j_r995] > 3.2)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    oof_z = np.zeros(len(y), dtype=np.float32)
    oof_z_cal = np.zeros(len(y), dtype=np.float32)
    oof_c = np.zeros((len(y), len(gc.IR_CAUSES)), dtype=np.float32)
    te_z = np.zeros(len(tensors_te), dtype=np.float32)
    te_z_cal = np.zeros(len(tensors_te), dtype=np.float32)
    te_c = np.zeros((len(tensors_te), len(gc.IR_CAUSES)), dtype=np.float32)

    te_ds = V5MaxViTDataset(tensors_te, np.zeros(len(tensors_te), dtype=np.float32), np.full(len(tensors_te), -1, dtype=np.int64), np.arange(len(tensors_te)), augment=False)
    te_loader = DataLoader(te_ds, batch_size=batch_size * 2, num_workers=0, pin_memory=(device == "cuda"))

    epochs = 9
    samples_per_epoch = 4400

    for fold in range(4):
        ckpt_path = ART5 / f"maxvit_fold{fold}.pt"
        tr_idx = np.flatnonzero(fold_logo != fold)
        va_idx = np.flatnonzero(fold_logo == fold)
        va_ds = V5MaxViTDataset(tensors_tr, y, cause_local, va_idx, augment=False)
        va_loader = DataLoader(va_ds, batch_size=batch_size * 2, num_workers=0, pin_memory=(device == "cuda"))

        if ckpt_path.exists() and not refresh:
            gc.log(f"[V5-MaxViT] Reusing {ckpt_path.name}")
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            net = V5MaxViTNet(pretrained=False, dropout=0.30).to(device)
            net.load_state_dict(ck["state"])
        else:
            seed_all(SEED + fold * 83)
            weights = build_group_balanced_weights(tr_idx, y, grp, hard_neg)
            tr_ds = V5MaxViTDataset(tensors_tr, y, cause_local, tr_idx, augment=True)
            net = V5MaxViTNet(pretrained=True, dropout=0.30).to(device)
            opt = torch.optim.AdamW(
                [
                    {"params": net.backbone.parameters(), "lr": 8e-5},
                    {"params": list(net.binary.parameters()) + list(net.cause.parameters()), "lr": 4e-4},
                ],
                weight_decay=1e-2,
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=4e-6)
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
                    generator=torch.Generator().manual_seed(SEED + fold * 211 + ep),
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
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                    scaler.step(opt)
                    scaler.update()
                    ep_loss += float(loss.detach())

                sched.step()
                va_z, _ = infer_loader(net, va_loader, device)
                ap = float(average_precision_score(y[va_idx], va_z))
                pos_gs = [g for g in ("G01", "G02", "G03", "G04") if np.any(grp[va_idx] == g)]
                pg_str = " ".join(f"{g}={average_precision_score(y[va_idx][grp[va_idx]==g], va_z[grp[va_idx]==g]):.4f}" for g in pos_gs)
                gc.log(f"[V5-MaxViT F{fold}] ep={ep+1:2d}/{epochs} loss={ep_loss/len(tr_loader):.4f} val_AP={ap:.4f} ({pg_str})")
                if ap > best_ap:
                    best_ap = ap
                    best_ep = ep + 1
                    best_state = {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for k, v in net.state_dict().items()}

            assert best_state is not None
            net.load_state_dict({k: v.float() for k, v in best_state.items()})
            tmp = ckpt_path.with_suffix(".tmp")
            torch.save({"state": best_state, "best_ap": best_ap, "best_ep": best_ep, "fold": fold}, tmp)
            os.replace(tmp, ckpt_path)
            gc.log(f"[V5-MaxViT F{fold}] Saved {ckpt_path.name} (best_ep={best_ep}, val_AP={best_ap:.4f}, {time.time()-t_f:.1f}s)")

        # Leak-free negative-tail quantile calibration on 4,000 train negatives
        tr_neg_idx = tr_idx[y[tr_idx] < 0.5]
        rng = np.random.RandomState(SEED + fold)
        cal_idx = rng.choice(tr_neg_idx, size=min(4000, len(tr_neg_idx)), replace=False)
        cal_ds = V5MaxViTDataset(tensors_tr, y, cause_local, cal_idx, augment=False)
        cal_loader = DataLoader(cal_ds, batch_size=batch_size * 2, num_workers=0, pin_memory=(device == "cuda"))
        z_tr_neg, _ = infer_loader(net, cal_loader, device)
        q50 = float(np.median(z_tr_neg))
        q99 = float(np.percentile(z_tr_neg, 99.0))
        scale = max(q99 - q50, 0.5)

        fz, fc = infer_loader(net, va_loader, device)
        oof_z[va_idx] = fz
        oof_z_cal[va_idx] = (fz - q50) / scale
        oof_c[va_idx] = fc

        tz, tc = infer_loader(net, te_loader, device)
        te_z += tz / 4.0
        te_z_cal += ((tz - q50) / scale) / 4.0
        te_c += tc / 4.0
        gc.log(f"[V5-MaxViT F{fold}] cal: q50={q50:.2f}, q99={q99:.2f}, scale={scale:.2f} | fold_AP={average_precision_score(y[va_idx], fz):.4f}")

        del net
        torch.cuda.empty_cache()

    logo_ap = float(average_precision_score(y, oof_z_cal))
    per_group_ap = {g: round(float(average_precision_score(y[grp == g], oof_z_cal[grp == g])), 4) for g in ("G01", "G02", "G03", "G04")}
    gc.log(f"\n[V5-MaxViT] STRICT 4-FOLD LOGO AP (cal) = {logo_ap:.4f} | per_group = {per_group_ap}")

    res = {
        "oof_z": oof_z,
        "oof_z_cal": oof_z_cal,
        "oof_cause": oof_c,
        "te_z": te_z,
        "te_z_cal": te_z_cal,
        "te_cause": te_c,
        "logo_ap": logo_ap,
        "per_group_ap": per_group_ap,
    }
    tmp = out_path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(res, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, out_path)
    gc.log(f"Saved {out_path} in {time.time()-t0:.1f}s")
    return res


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--batch-size", type=int, default=24)
    args = parser.parse_args()
    main(refresh=args.refresh, batch_size=args.batch_size)
