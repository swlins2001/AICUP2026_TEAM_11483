"""V6 Step 2: Train 3-Family Strict 4-Fold LOGO Ensemble (ConvNeXt-Tiny 4ch, MaxViT-Tiny 4ch, Tabular-64) with Physics Ironbow & Hard-Neg Augmentation."""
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
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.preprocessing import RobustScaler
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

CODE_DIR = Path(__file__).resolve().parents[1]
V4_DIR = CODE_DIR / "v4_hotspot"
for _p in (str(CODE_DIR), str(V4_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

import gemini_common as gc
import v4_train_cnn as v4cnn

ART4 = CODE_DIR / "artifacts_v4"
ART6 = CODE_DIR / "artifacts_v6"
ART6.mkdir(parents=True, exist_ok=True)

SEED = 20261129
LOGO_FOLD = v4cnn.LOGO_FOLD  # G04/06/09->0, G01/05/08->1, G02/11/12->2, G03/07/10->3
IN_SZ = 112
NEUTRAL_U8 = (64, 0, 0, 71)


def build_v6_balanced_weights(tr_idx: np.ndarray, y: np.ndarray, grp: np.ndarray, hard_neg: np.ndarray) -> np.ndarray:
    """35% positive (1/sqrt(cnt) balanced across positive groups), 65% negative (balanced across groups, 2.5x hard neg)."""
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
            weights[k_i] = 0.35 / max(pos_denom * math.sqrt(pos_counts[g]), 1.0)
        else:
            weights[k_i] = 0.65 * (raw_neg[k_i] / max(n_neg_grps * neg_group_w_sum[g], 1.0))
    return weights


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


class V6VisionNet(nn.Module):
    def __init__(self, timm_name: str, out_sz: int, dropout: float = 0.30, pretrained: bool = True):
        super().__init__()
        self.out_sz = out_sz
        self.backbone = timm.create_model(
            timm_name,
            pretrained=pretrained,
            num_classes=0,
            in_chans=4,
        )
        dim = self.backbone.num_features
        self.dropout = nn.Dropout(dropout)
        self.binary = nn.Linear(dim, 1)
        self.cause = nn.Linear(dim, len(gc.IR_CAUSES))
        nn.init.zeros_(self.binary.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.shape[-2:] != (self.out_sz, self.out_sz):
            x = F.interpolate(x, size=(self.out_sz, self.out_sz), mode="bilinear", align_corners=False)
        feat = self.dropout(self.backbone(x))
        return self.binary(feat).squeeze(1), self.cause(feat)


class V6TensorDataset(Dataset):
    def __init__(
        self,
        tensors_u8: np.ndarray,
        y: np.ndarray,
        cause_local: np.ndarray,
        ids: np.ndarray,
        log_n: np.ndarray,
        augment: bool = False,
    ):
        self.tensors = tensors_u8
        self.y = y
        self.cause = cause_local
        self.ids = ids
        self.log_n = log_n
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
                M = cv2.getRotationMatrix2D(
                    (IN_SZ * 0.5, IN_SZ * 0.5),
                    random.uniform(-4.5, 4.5),
                    random.uniform(0.94, 1.06),
                )
                M[0, 2] += random.uniform(-0.04 * IN_SZ, 0.04 * IN_SZ)
                M[1, 2] += random.uniform(-0.04 * IN_SZ, 0.04 * IN_SZ)
                arr = cv2.warpAffine(arr, M, (IN_SZ, IN_SZ), borderMode=cv2.BORDER_CONSTANT, borderValue=NEUTRAL_U8)

        x = arr.astype(np.float32) / 255.0

        if self.augment:
            # Top-end clipping / bright-yellow compression on Ch0 & Ch3
            if random.random() < 0.50:
                scale_y = random.uniform(0.35, 0.75)
                shift_y = random.uniform(0.0, 0.14)
                x[:, :, 0] = np.clip(0.25 + (x[:, :, 0] - 0.25) * scale_y + shift_y, 0.0, 1.0)
                x[:, :, 3] = np.clip(0.28 + (x[:, :, 3] - 0.28) * scale_y + shift_y, 0.0, 1.0)
            # Mild intensity jitter
            if random.random() < 0.70:
                gain = random.uniform(0.82, 1.22)
                x[:, :, 1:3] = np.clip(x[:, :, 1:3] * gain, 0.0, 1.0)
            sig = random.uniform(0.0, 0.025)
            if sig > 0.005:
                x = np.clip(x + np.random.normal(0.0, sig, size=x.shape).astype(np.float32), 0.0, 1.0)

        # Center roughly to [-1, 3]
        x_norm = ((x - 0.25) / 0.25).transpose(2, 0, 1).astype(np.float32)
        return (
            torch.from_numpy(x_norm),
            float(self.y[idx]),
            int(self.cause[idx]),
            float(self.log_n[idx]),
        )


def _apply_v6_batch_physics_aug(
    xb: torch.Tensor,
    yb: torch.Tensor,
    cb: torch.Tensor,
    lnb: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    On normalized tensor xb shape (B, 4, 112, 112) where original [0,1] -> (v - 0.25) / 0.25:
      Ch0/Ch3 neutral ~ 0.0, high ~ +2.0..+3.0
      Ch1/Ch2 neutral = -1.0, strong hotspot ~ +1.0..+3.0
    Apply:
      1. Hard-Negative Border-Bleed Injection (p=0.35 on negs): sliver on inner edge + bright neighbor outside [25..87] in Ch3!
      2. Hard-Negative Junction-Box Injection (p=0.25 on negs): bright dot at (0.50, 0.94) in Ch0/Ch3 + tiny leak in Ch1/Ch2.
      3. Synthetic Bright-Background Hotspot Paste (p=0.30 on wide negs log_n>=3.0): paste interior hotspot (real or Gaussian) -> y_soft=0.96, cb=-1!
    """
    B, _, H, W = xb.shape
    neg_idx = torch.nonzero(yb < 0.5, as_tuple=False).squeeze(1)
    if len(neg_idx) == 0:
        return xb, yb, cb, torch.ones_like(yb)

    pos_idx = torch.nonzero(yb > 0.5, as_tuple=False).squeeze(1)
    xb = xb.clone()
    yb_out = yb.clone()
    cb_out = cb.clone()
    w_out = torch.ones_like(yb)

    yy = torch.linspace(0.0, 1.0, H, device=xb.device).view(H, 1)
    xx = torch.linspace(0.0, 1.0, W, device=xb.device).view(1, W)
    c_lo, c_hi = 25, 87

    perm = neg_idx[torch.randperm(len(neg_idx), device=xb.device)]
    n_neg = len(perm)
    n_bleed = int(round(0.32 * n_neg))
    n_jbox = int(round(0.22 * n_neg))
    bleed_ids = perm[:n_bleed]
    jbox_ids = perm[n_bleed : n_bleed + n_jbox]
    cand_paste = [int(i) for i in perm[n_bleed + n_jbox :] if float(lnb[i]) >= 2.8]
    if not cand_paste and len(perm) > (n_bleed + n_jbox):
        cand_paste = [int(i) for i in perm[n_bleed + n_jbox :]][: max(1, n_neg // 5)]
    n_paste = min(len(cand_paste), max(1, int(round(0.28 * n_neg))))
    paste_ids = cand_paste[:n_paste]

    # 1. Hard-Negative Border-Bleed Injection (label remains 0!)
    for idx_t in bleed_ids:
        i = int(idx_t)
        yc = random.uniform(0.15, 0.85)
        sy = random.uniform(0.05, 0.14)
        amp = random.uniform(1.4, 3.0)
        v_prof = torch.exp(-0.5 * ((yy - yc) / sy) ** 2)
        if random.random() < 0.70:
            # Right border sliver
            h_in = torch.sigmoid((xx - random.uniform(0.91, 0.95)) / 0.015)
            h_out = torch.exp(-0.5 * ((xx - 0.81) / 0.04) ** 2)  # outside right box boundary at x=87/112=0.777
            yc_ctx = (c_lo + yc * (c_hi - c_lo)) / float(H)
            v_ctx = torch.exp(-0.5 * ((yy - yc_ctx) / (sy * 0.6)) ** 2)
        else:
            # Left border sliver
            h_in = torch.sigmoid((random.uniform(0.05, 0.09) - xx) / 0.015)
            h_out = torch.exp(-0.5 * ((xx - 0.19) / 0.04) ** 2)  # outside left box boundary at x=25/112=0.223
            yc_ctx = (c_lo + yc * (c_hi - c_lo)) / float(H)
            v_ctx = torch.exp(-0.5 * ((yy - yc_ctx) / (sy * 0.6)) ** 2)

        sliver = amp * v_prof * h_in
        xb[i, 0] = (xb[i, 0] + sliver * 0.6).clamp(-1.0, 3.0)
        xb[i, 1] = (xb[i, 1] + sliver).clamp(-1.0, 3.0)
        xb[i, 2] = (xb[i, 2] + sliver).clamp(-1.0, 3.0)
        # Bright neighbor outside seam in Ch3!
        xb[i, 3] = (xb[i, 3] + (amp * 0.9) * v_ctx * h_out).clamp(-1.0, 3.0)

    # 2. Hard-Negative Junction-Box Injection (label remains 0!)
    for idx_t in jbox_ids:
        i = int(idx_t)
        cy_j = 0.93 if random.random() < 0.75 else 0.07
        cx_j = random.uniform(0.46, 0.54)
        blob = torch.exp(-0.5 * (((yy - cy_j) / 0.035) ** 2 + ((xx - cx_j) / 0.045) ** 2))
        xb[i, 0] = (xb[i, 0] + random.uniform(1.0, 2.0) * blob).clamp(-1.0, 3.0)
        xb[i, 1] = (xb[i, 1] + random.uniform(0.3, 0.8) * blob).clamp(-1.0, 3.0)
        xb[i, 2] = (xb[i, 2] + random.uniform(0.3, 0.9) * blob).clamp(-1.0, 3.0)
        cy_c = (c_lo + cy_j * (c_hi - c_lo)) / float(H)
        cx_c = (c_lo + cx_j * (c_hi - c_lo)) / float(W)
        blob_c = torch.exp(-0.5 * (((yy - cy_c) / 0.025) ** 2 + ((xx - cx_c) / 0.03) ** 2))
        xb[i, 3] = (xb[i, 3] + random.uniform(1.0, 2.0) * blob_c).clamp(-1.0, 3.0)

    # 3. Synthetic Bright-Background Hotspot Paste (label -> 1, cb -> -1)
    for i in paste_ids:
        # Pick random interior location inside panel (could be near edge x in [0.12, 0.88] as long as outside seam stays dark!)
        while True:
            cx_h = random.uniform(0.14, 0.86)
            cy_h = random.uniform(0.12, 0.88)
            if not (abs(cx_h - 0.50) < 0.14 and (cy_h > 0.82 or cy_h < 0.18)):
                break

        if len(pos_idx) > 0 and random.random() < 0.50:
            src_i = int(pos_idx[random.randrange(len(pos_idx))])
            # Extract positive delta above -1.0 in Ch1/Ch2, localize around its peak, and recenter
            ch1_src = (xb[src_i, 1] + 1.0).clamp(min=0.0)
            ch2_src = (xb[src_i, 2] + 1.0).clamp(min=0.0)
            pk_y, pk_x = divmod(int(ch1_src.argmax()), W)
            ry = random.randint(10, 22)
            rx = random.randint(10, 22)
            y0s, y1s = max(0, pk_y - ry), min(H, pk_y + ry)
            x0s, x1s = max(0, pk_x - rx), min(W, pk_x + rx)
            patch1 = ch1_src[y0s:y1s, x0s:x1s]
            patch2 = ch2_src[y0s:y1s, x0s:x1s]
            ty = int(round(cy_h * (H - 1)))
            tx = int(round(cx_h * (W - 1)))
            ph, pw = patch1.shape
            if ph >= 4 and pw >= 4:
                th = max(6, int(round(ph * random.uniform(0.65, 1.15))))
                tw = max(6, int(round(pw * random.uniform(0.65, 1.15))))
                p1r = F.interpolate(patch1.view(1, 1, ph, pw), size=(th, tw), mode="bilinear", align_corners=False)[0, 0]
                p2r = F.interpolate(patch2.view(1, 1, ph, pw), size=(th, tw), mode="bilinear", align_corners=False)[0, 0]
                # Soft radial taper so patch blends smoothly
                gy_p = torch.linspace(-1.0, 1.0, th, device=xb.device).view(th, 1)
                gx_p = torch.linspace(-1.0, 1.0, tw, device=xb.device).view(1, tw)
                win = (1.0 - (gy_p ** 2 + gx_p ** 2).clamp(max=1.0)).pow(0.7)
                p1r = p1r * win
                p2r = p2r * win
                y0d = max(0, ty - th // 2); y1d = min(H, y0d + th)
                x0d = max(0, tx - tw // 2); x1d = min(W, x0d + tw)
                p1_c = p1r[: y1d - y0d, : x1d - x0d]
                p2_c = p2r[: y1d - y0d, : x1d - x0d]
                sc_a = random.uniform(0.85, 1.35)
                xb[i, 0, y0d:y1d, x0d:x1d] = (xb[i, 0, y0d:y1d, x0d:x1d] + sc_a * 0.55 * p1_c).clamp(-1.0, 3.0)
                xb[i, 1, y0d:y1d, x0d:x1d] = (xb[i, 1, y0d:y1d, x0d:x1d] + sc_a * p1_c).clamp(-1.0, 3.0)
                xb[i, 2, y0d:y1d, x0d:x1d] = (xb[i, 2, y0d:y1d, x0d:x1d] + sc_a * p2_c).clamp(-1.0, 3.0)
                # Also project smaller dot into Ch3 inner box [25..87]!
                tc_y = int(round(c_lo + cy_h * (c_hi - c_lo)))
                tc_x = int(round(c_lo + cx_h * (c_hi - c_lo)))
                cth, ctw = max(4, int(round(th / 1.8))), max(4, int(round(tw / 1.8)))
                p3r = F.interpolate(p1_c.view(1, 1, *p1_c.shape), size=(cth, ctw), mode="bilinear", align_corners=False)[0, 0]
                yc0 = max(c_lo, tc_y - cth // 2); yc1 = min(c_hi, yc0 + cth)
                xc0 = max(c_lo, tc_x - ctw // 2); xc1 = min(c_hi, xc0 + ctw)
                xb[i, 3, yc0:yc1, xc0:xc1] = (xb[i, 3, yc0:yc1, xc0:xc1] + sc_a * 0.55 * p3r[: yc1 - yc0, : xc1 - xc0]).clamp(-1.0, 3.0)
            else:
                sy_h, sx_h = random.uniform(0.03, 0.08), random.uniform(0.04, 0.10)
                amp_h = random.uniform(1.8, 3.2)
                b_h = torch.exp(-0.5 * (((yy - cy_h) / sy_h) ** 2 + ((xx - cx_h) / sx_h) ** 2))
                xb[i, 1] = (xb[i, 1] + amp_h * b_h).clamp(-1.0, 3.0)
                xb[i, 2] = (xb[i, 2] + amp_h * b_h).clamp(-1.0, 3.0)
        else:
            sy_h = random.uniform(0.035, 0.085)
            sx_h = random.uniform(0.045, 0.110)
            amp_h = random.uniform(1.8, 3.2)
            b_h = torch.exp(-0.5 * (((yy - cy_h) / sy_h) ** 2 + ((xx - cx_h) / sx_h) ** 2))
            xb[i, 0] = (xb[i, 0] + 0.55 * amp_h * b_h).clamp(-1.0, 3.0)
            xb[i, 1] = (xb[i, 1] + amp_h * b_h).clamp(-1.0, 3.0)
            xb[i, 2] = (xb[i, 2] + amp_h * b_h).clamp(-1.0, 3.0)
            cy_c = (c_lo + cy_h * (c_hi - c_lo)) / float(H)
            cx_c = (c_lo + cx_h * (c_hi - c_lo)) / float(W)
            b_c = torch.exp(-0.5 * (((yy - cy_c) / (sy_h / 1.8)) ** 2 + ((xx - cx_c) / (sx_h / 1.8)) ** 2))
            xb[i, 3] = (xb[i, 3] + 0.55 * amp_h * b_c).clamp(-1.0, 3.0)

        yb_out[i] = 1.0
        cb_out[i] = -1
        w_out[i] = 0.85

    return xb, yb_out, cb_out, w_out


@torch.no_grad()
def infer_loader_tta(net: nn.Module, loader: DataLoader, device: str, tta_4x: bool = True) -> tuple[np.ndarray, np.ndarray]:
    net.eval()
    zs, cs = [], []
    for xb, _, _, _ in loader:
        xt = xb.to(device, non_blocking=True)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
            z0, c0 = net(xt)
            z1, c1 = net(torch.flip(xt, dims=[-1]))
            if tta_4x:
                z2, c2 = net(torch.flip(xt, dims=[-2]))
                z3, c3 = net(torch.flip(xt, dims=[-1, -2]))
                zm = 0.25 * (z0.float() + z1.float() + z2.float() + z3.float())
                cm = 0.25 * (c0.float() + c1.float() + c2.float() + c3.float())
            else:
                zm = 0.5 * (z0.float() + z1.float())
                cm = 0.5 * (c0.float() + c1.float())
        zs.append(zm.cpu().numpy())
        cs.append(cm.cpu().numpy())
    return np.concatenate(zs, axis=0), np.concatenate(cs, axis=0)


def _train_vision_family(
    tag: str,
    timm_name: str,
    out_sz: int,
    batch_size: int,
    epochs: int,
    samples_per_epoch: int,
    lr_bb: float,
    tta_4x: bool,
    tensors_tr: np.ndarray,
    tensors_te: np.ndarray,
    val_tensors: np.ndarray,
    y: np.ndarray,
    cause_local: np.ndarray,
    grp: np.ndarray,
    fold_logo: np.ndarray,
    hard_neg: np.ndarray,
    log_n_tr: np.ndarray,
    log_n_te: np.ndarray,
    val_fold_logo: np.ndarray,
    y_val: np.ndarray,
    log_n_val: np.ndarray,
    refresh: bool,
) -> dict[str, Any]:
    out_path = ART6 / f"v6_{tag}_preds.pkl"
    if out_path.exists() and not refresh:
        gc.log(f"[V6-{tag}] Reusing cached {out_path.name}")
        with out_path.open("rb") as f:
            return pickle.load(f)

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    oof_z = np.zeros(len(y), dtype=np.float32)
    oof_z_cal = np.zeros(len(y), dtype=np.float32)
    oof_c = np.zeros((len(y), len(gc.IR_CAUSES)), dtype=np.float32)
    te_z = np.zeros(len(tensors_te), dtype=np.float32)
    te_z_cal = np.zeros(len(tensors_te), dtype=np.float32)
    te_c = np.zeros((len(tensors_te), len(gc.IR_CAUSES)), dtype=np.float32)
    val_z = np.zeros(len(y_val), dtype=np.float32)
    val_z_cal = np.zeros(len(y_val), dtype=np.float32)

    te_ds = V6TensorDataset(tensors_te, np.zeros(len(tensors_te), np.float32), np.full(len(tensors_te), -1, np.int64), np.arange(len(tensors_te)), log_n_te, augment=False)
    te_loader = DataLoader(te_ds, batch_size=batch_size * 2, num_workers=0, pin_memory=(device == "cuda"))

    for fold in range(4):
        ckpt_path = ART6 / f"v6_{tag}_fold{fold}.pt"
        tr_idx = np.flatnonzero(fold_logo != fold)
        va_idx = np.flatnonzero(fold_logo == fold)
        va_ds = V6TensorDataset(tensors_tr, y, cause_local, va_idx, log_n_tr, augment=False)
        va_loader = DataLoader(va_ds, batch_size=batch_size * 2, num_workers=0, pin_memory=(device == "cuda"))

        if ckpt_path.exists() and not refresh:
            gc.log(f"[V6-{tag}] Reusing {ckpt_path.name}")
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            net = V6VisionNet(timm_name, out_sz=out_sz, dropout=0.30, pretrained=False).to(device)
            net.load_state_dict(ck["state"])
        else:
            seed_all(SEED + fold * 97 + (0 if "cnx" in tag else 1000))
            weights = build_v6_balanced_weights(tr_idx, y, grp, hard_neg)
            tr_ds = V6TensorDataset(tensors_tr, y, cause_local, tr_idx, log_n_tr, augment=True)
            net = V6VisionNet(timm_name, out_sz=out_sz, dropout=0.30, pretrained=True).to(device)
            opt = torch.optim.AdamW(
                [
                    {"params": net.backbone.parameters(), "lr": lr_bb},
                    {"params": list(net.binary.parameters()) + list(net.cause.parameters()), "lr": lr_bb * 4.0},
                ],
                weight_decay=2e-2,
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr_bb * 0.05)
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
                    generator=torch.Generator().manual_seed(SEED + fold * 313 + ep),
                )
                tr_loader = DataLoader(tr_ds, batch_size=batch_size, sampler=sampler, num_workers=0, pin_memory=(device == "cuda"), drop_last=True)
                net.train()
                ep_loss = 0.0
                for xb, yb, cb, lnb in tr_loader:
                    xb = xb.to(device, non_blocking=True)
                    yb = yb.float().to(device, non_blocking=True)
                    cb = cb.to(device, non_blocking=True)
                    lnb = lnb.float().to(device, non_blocking=True)

                    xb, yb, cb, wb = _apply_v6_batch_physics_aug(xb, yb, cb, lnb)
                    opt.zero_grad(set_to_none=True)

                    with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
                        z, c_log = net(xb)
                        soft_y = yb * 0.96 + 0.02
                        bce = F.binary_cross_entropy_with_logits(z, soft_y, reduction="none")
                        pt = torch.where(yb > 0.5, z.sigmoid(), 1.0 - z.sigmoid())
                        loss_bin = (bce * (1.0 - pt).pow(1.5) * wb).mean()
                        vc = (yb > 0.5) & (cb >= 0)
                        loss = loss_bin
                        if vc.any():
                            loss = loss + 0.18 * F.cross_entropy(c_log[vc], cb[vc], label_smoothing=0.03)

                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    ep_loss += float(loss.detach())

                sched.step()
                va_z, _ = infer_loader_tta(net, va_loader, device, tta_4x=False)
                ap = float(average_precision_score(y[va_idx], va_z))
                pos_gs = [g for g in ("G01", "G02", "G03", "G04") if np.any(grp[va_idx] == g)]
                pg_str = " ".join(f"{g}={average_precision_score(y[va_idx][grp[va_idx]==g], va_z[grp[va_idx]==g]):.4f}" for g in pos_gs)
                gc.log(f"[V6-{tag} F{fold}] ep={ep+1:2d}/{epochs} loss={ep_loss/len(tr_loader):.4f} val_AP={ap:.4f} ({pg_str})")
                if ap > best_ap:
                    best_ap = ap
                    best_ep = ep + 1
                    best_state = {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for k, v in net.state_dict().items()}

            assert best_state is not None
            net.load_state_dict({k: v.float() for k, v in best_state.items()})
            tmp = ckpt_path.with_suffix(".tmp")
            torch.save({"state": best_state, "best_ap": best_ap, "best_ep": best_ep, "fold": fold}, tmp)
            os.replace(tmp, ckpt_path)
            gc.log(f"[V6-{tag} F{fold}] Saved {ckpt_path.name} (best_ep={best_ep}, val_AP={best_ap:.4f}, {time.time()-t_f:.1f}s)")

        # Leak-free negative-tail quantile calibration on 4,000 train negatives
        tr_neg_idx = tr_idx[y[tr_idx] < 0.5]
        rng = np.random.RandomState(SEED + fold)
        cal_idx = rng.choice(tr_neg_idx, size=min(4000, len(tr_neg_idx)), replace=False)
        cal_ds = V6TensorDataset(tensors_tr, y, cause_local, cal_idx, log_n_tr, augment=False)
        cal_loader = DataLoader(cal_ds, batch_size=batch_size * 2, num_workers=0, pin_memory=(device == "cuda"))
        z_tr_neg, _ = infer_loader_tta(net, cal_loader, device, tta_4x=tta_4x)
        q50 = float(np.median(z_tr_neg))
        q99 = float(np.percentile(z_tr_neg, 99.0))
        scale = max(q99 - q50, 0.5)

        fz, fc = infer_loader_tta(net, va_loader, device, tta_4x=tta_4x)
        oof_z[va_idx] = fz
        oof_z_cal[va_idx] = (fz - q50) / scale
        oof_c[va_idx] = fc

        # Strict LOGO OOF inference on Synthetic Ironbow Holdout panels belonging to this fold (fold 0 for G06/G09, fold 2 for G02/G12)
        v_mask = np.flatnonzero(val_fold_logo == fold)
        if len(v_mask) > 0:
            v_ds = V6TensorDataset(val_tensors, y_val, np.full(len(y_val), -1, np.int64), v_mask, log_n_val, augment=False)
            v_loader = DataLoader(v_ds, batch_size=batch_size * 2, num_workers=0, pin_memory=(device == "cuda"))
            vz, _ = infer_loader_tta(net, v_loader, device, tta_4x=tta_4x)
            val_z[v_mask] = vz
            val_z_cal[v_mask] = (vz - q50) / scale

        tz, tc = infer_loader_tta(net, te_loader, device, tta_4x=tta_4x)
        te_z += tz / 4.0
        te_z_cal += ((tz - q50) / scale) / 4.0
        te_c += tc / 4.0
        gc.log(f"[V6-{tag} F{fold}] cal q50={q50:.2f} q99={q99:.2f} sc={scale:.2f} | fold_AP={average_precision_score(y[va_idx], fz):.4f}")

        del net
        torch.cuda.empty_cache()

    logo_ap = float(average_precision_score(y, oof_z_cal))
    per_group_ap = {g: round(float(average_precision_score(y[grp == g], oof_z_cal[grp == g])), 4) for g in ("G01", "G02", "G03", "G04")}
    ib_f1, ib_p, ib_r, ib_ap = _best_f1(y_val, val_z_cal)
    gc.log(f"\n[V6-{tag}] STRICT 4-FOLD LOGO AP (cal) = {logo_ap:.4f} | per_group = {per_group_ap}")
    gc.log(f"[V6-{tag}] SYNTHETIC IRONBOW HOLDOUT (strict F0/F2 OOF, n={len(y_val)}): AP={ib_ap:.4f} bestF1={ib_f1:.4f} (P={ib_p:.4f}, R={ib_r:.4f}) in {time.time()-t0:.1f}s")

    res = {
        "oof_z": oof_z,
        "oof_z_cal": oof_z_cal,
        "oof_cause": oof_c,
        "te_z": te_z,
        "te_z_cal": te_z_cal,
        "te_cause": te_c,
        "val_z": val_z,
        "val_z_cal": val_z_cal,
        "logo_ap": logo_ap,
        "per_group_ap": per_group_ap,
        "ironbow_val_ap": ib_ap,
        "ironbow_val_f1": ib_f1,
    }
    tmp = out_path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(res, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, out_path)
    return res


def train_tabular_v6_logo(
    F6_tr: np.ndarray,
    F6_te: np.ndarray,
    F6_val: np.ndarray,
    y: np.ndarray,
    grp: np.ndarray,
    fold_logo: np.ndarray,
    val_fold_logo: np.ndarray,
    y_val: np.ndarray,
    feat_names: list[str],
    refresh: bool,
) -> dict[str, Any]:
    out_path = ART6 / "v6_tab_preds.pkl"
    if out_path.exists() and not refresh:
        gc.log(f"[V6-Tab] Reusing cached {out_path.name}")
        with out_path.open("rb") as f:
            return pickle.load(f)

    t0 = time.time()
    # Drop is_color_f, log_n_panels, frame_T_iqr so tabular does NOT rely on raw domain/scale shortcuts during LOGO!
    drop_cols = {"is_color_f", "log_n_panels", "frame_T_iqr", "eo_frame_sat_frac", "eo_frame_max_sat_cc_frac", "eo_partner_sat_frac", "eo_partner_p99"}
    keep = [i for i, nm in enumerate(feat_names) if nm not in drop_cols]
    X_tr = np.nan_to_num(F6_tr[:, keep], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_te = np.nan_to_num(F6_te[:, keep], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_va = np.nan_to_num(F6_val[:, keep], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    oof_p = np.zeros(len(y), dtype=np.float32)
    te_p = np.zeros(len(X_te), dtype=np.float32)
    val_p = np.zeros(len(y_val), dtype=np.float32)

    for fold in range(4):
        tr_m = fold_logo != fold
        va_m = fold_logo == fold
        tr_idx = np.flatnonzero(tr_m)

        # Balance positive groups (sqrt-inverse) and negative groups uniformly
        pos_c = collections.Counter(str(grp[i]) for i in tr_idx if y[i] == 1)
        neg_c = collections.Counter(str(grp[i]) for i in tr_idx if y[i] == 0)
        sw = np.ones(len(tr_idx), dtype=np.float64)
        n_pos_g = max(len(pos_c), 1)
        n_neg_g = max(len(neg_c), 1)
        for k_i, ri in enumerate(tr_idx):
            g = str(grp[ri])
            if y[ri] == 1:
                sw[k_i] = (0.35 / n_pos_g) / max(pos_c[g], 1)
            else:
                sw[k_i] = (0.65 / n_neg_g) / max(neg_c[g], 1)
        sw *= len(tr_idx) / sw.sum()

        hgb = HistGradientBoostingClassifier(
            max_iter=240, learning_rate=0.04, max_depth=4, max_leaf_nodes=15,
            min_samples_leaf=25, l2_regularization=4.0, max_features=0.55,
            random_state=SEED + fold,
        )
        et = ExtraTreesClassifier(
            n_estimators=260, max_features=0.35, min_samples_leaf=4,
            class_weight="balanced_subsample", n_jobs=-1, random_state=SEED + 100 + fold,
        )
        sc = RobustScaler()
        Xs_tr = np.clip(np.nan_to_num(sc.fit_transform(X_tr[tr_m]), 0.0, 8.0, -8.0), -8.0, 8.0)
        Xs_va = np.clip(np.nan_to_num(sc.transform(X_tr[va_m]), 0.0, 8.0, -8.0), -8.0, 8.0)
        Xs_te = np.clip(np.nan_to_num(sc.transform(X_te), 0.0, 8.0, -8.0), -8.0, 8.0)
        Xs_vb = np.clip(np.nan_to_num(sc.transform(X_va), 0.0, 8.0, -8.0), -8.0, 8.0)
        lr = LogisticRegression(C=0.05, max_iter=1500, class_weight="balanced", random_state=SEED + 200 + fold)

        hgb.fit(X_tr[tr_m], y[tr_m], sample_weight=sw)
        et.fit(X_tr[tr_m], y[tr_m])
        lr.fit(Xs_tr, y[tr_m])

        def _blend(Xm, Xsm):
            return (
                0.45 * hgb.predict_proba(Xm)[:, 1]
                + 0.35 * et.predict_proba(Xm)[:, 1]
                + 0.20 * lr.predict_proba(Xsm)[:, 1]
            ).astype(np.float32)

        oof_p[va_m] = _blend(X_tr[va_m], Xs_va)
        te_p += _blend(X_te, Xs_te) / 4.0
        vm = val_fold_logo == fold
        if np.any(vm):
            val_p[vm] = _blend(X_va[vm], Xs_vb[vm])

    def _logit(p):
        pc = np.clip(p, 1e-5, 1.0 - 1e-5)
        return np.log(pc / (1.0 - pc)).astype(np.float32)

    oof_z = _logit(oof_p)
    te_z = _logit(te_p)
    val_z = _logit(val_p)

    # Calibrate on wide/overall negative tail consistently per fold
    oof_z_cal = np.zeros_like(oof_z)
    te_z_cal = np.zeros_like(te_z)
    val_z_cal = np.zeros_like(val_z)
    for fold in range(4):
        tr_neg = oof_z[(fold_logo != fold) & (y == 0)]
        q50 = float(np.median(tr_neg))
        sc_t = max(float(np.percentile(tr_neg, 99.0)) - q50, 0.5)
        va_m = fold_logo == fold
        oof_z_cal[va_m] = (oof_z[va_m] - q50) / sc_t
        te_z_cal += ((te_z - q50) / sc_t) / 4.0
        vm = val_fold_logo == fold
        if np.any(vm):
            val_z_cal[vm] = (val_z[vm] - q50) / sc_t

    logo_ap = float(average_precision_score(y, oof_p))
    per_group_ap = {g: round(float(average_precision_score(y[grp == g], oof_p[grp == g])), 4) for g in ("G01", "G02", "G03", "G04")}
    ib_f1, ib_p, ib_r, ib_ap = _best_f1(y_val, val_p)
    gc.log(f"\n[V6-Tab64] STRICT 4-FOLD LOGO AP = {logo_ap:.4f} | per_group = {per_group_ap}")
    gc.log(f"[V6-Tab64] SYNTHETIC IRONBOW HOLDOUT (strict F0/F2 OOF): AP={ib_ap:.4f} bestF1={ib_f1:.4f} (P={ib_p:.4f}, R={ib_r:.4f}) in {time.time()-t0:.1f}s")

    res = {
        "oof_p": oof_p, "te_p": te_p, "val_p": val_p,
        "oof_z": oof_z, "te_z": te_z, "val_z": val_z,
        "oof_z_cal": oof_z_cal, "te_z_cal": te_z_cal, "val_z_cal": val_z_cal,
        "logo_ap": logo_ap, "per_group_ap": per_group_ap,
        "ironbow_val_ap": ib_ap, "ironbow_val_f1": ib_f1,
    }
    tmp = out_path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(res, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, out_path)
    return res


def main(refresh: bool = False) -> None:
    t0 = time.time()
    with (gc.ART_DIR / "features_IR_v1.pkl").open("rb") as f:
        pack_ir = pickle.load(f)
    with (ART4 / "v4_ir_data.pkl").open("rb") as f:
        v4d = pickle.load(f)
    with (ART6 / "v6_features.pkl").open("rb") as f:
        v6f = pickle.load(f)
    with (ART6 / "v6_ironbow_val.pkl").open("rb") as f:
        v6val = pickle.load(f)

    tensors_tr = np.load(ART6 / "v6_tensors_tr.npy", mmap_mode="r")
    tensors_te = np.load(ART6 / "v6_tensors_te.npy", mmap_mode="r")
    val_tensors = np.load(ART6 / "v6_ironbow_val_tensors.npy", mmap_mode="r")

    y = pack_ir["y_anom"].astype(np.int32)
    grp = pack_ir["row_groups"]
    fold_logo = np.array([LOGO_FOLD[str(g)] for g in grp], dtype=np.int32)
    ir_cause_map = {gc.CAUSES.index(c): i for i, c in enumerate(gc.IR_CAUSES)}
    y_c_all = pack_ir["matched_cause"]
    cause_local = np.array([ir_cause_map.get(int(c), -1) if y[i] == 1 else -1 for i, c in enumerate(y_c_all)], dtype=np.int64)

    fn6 = v6f["feat_names"]
    F6_tr, F6_te, F6_val = v6f["F6_tr"], v6f["F6_te"], v6val["F6_val"]
    log_n_tr = F6_tr[:, fn6.index("log_n_panels")].astype(np.float32)
    log_n_te = F6_te[:, fn6.index("log_n_panels")].astype(np.float32)
    log_n_val = F6_val[:, fn6.index("log_n_panels")].astype(np.float32)

    j_r995 = v4d["feat_names"].index("r_p995")
    j_rt = fn6.index("rt_top16")
    j_rt4 = fn6.index("rt_er4_top16")
    hard_neg = (y == 0) & ((F6_tr[:, j_rt] > 28.0) | (F6_tr[:, j_rt4] > 18.0) | (v4d["F_tr"][:, j_r995] > 3.2))

    y_val = v6val["y_val"].astype(np.int32)
    val_fold_logo = np.array([LOGO_FOLD[str(g)] for g in v6val["groups_val"]], dtype=np.int32)

    # Family 1: ConvNeXt-Tiny (160x160, 4-ch, 4x flip TTA)
    res_cnx = _train_vision_family(
        tag="cnx",
        timm_name="convnext_tiny.in12k_ft_in1k",
        out_sz=160,
        batch_size=48,
        epochs=10,
        samples_per_epoch=4800,
        lr_bb=1.5e-4,
        tta_4x=True,
        tensors_tr=tensors_tr, tensors_te=tensors_te, val_tensors=val_tensors,
        y=y, cause_local=cause_local, grp=grp, fold_logo=fold_logo,
        hard_neg=hard_neg, log_n_tr=log_n_tr, log_n_te=log_n_te,
        val_fold_logo=val_fold_logo, y_val=y_val, log_n_val=log_n_val,
        refresh=refresh,
    )

    # Family 2: MaxViT-Tiny (224x224, 4-ch, 2x flip TTA)
    res_mv = _train_vision_family(
        tag="maxvit",
        timm_name="maxvit_tiny_tf_224.in1k",
        out_sz=224,
        batch_size=24,
        epochs=8,
        samples_per_epoch=3600,
        lr_bb=1.0e-4,
        tta_4x=False,
        tensors_tr=tensors_tr, tensors_te=tensors_te, val_tensors=val_tensors,
        y=y, cause_local=cause_local, grp=grp, fold_logo=fold_logo,
        hard_neg=hard_neg, log_n_tr=log_n_tr, log_n_te=log_n_te,
        val_fold_logo=val_fold_logo, y_val=y_val, log_n_val=log_n_val,
        refresh=refresh,
    )

    # Family 3: V6 Tabular 64-Dim Morphology Ensemble
    res_tab = train_tabular_v6_logo(
        F6_tr=F6_tr, F6_te=F6_te, F6_val=F6_val,
        y=y, grp=grp, fold_logo=fold_logo,
        val_fold_logo=val_fold_logo, y_val=y_val,
        feat_names=fn6, refresh=refresh,
    )

    gc.log(f"\n=== ALL 3 V6 MODEL FAMILIES COMPLETE in {time.time()-t0:.1f}s ===")
    gc.log(f"  ConvNeXt-4ch : LOGO_AP={res_cnx['logo_ap']:.4f} | Ironbow_Val_AP={res_cnx['ironbow_val_ap']:.4f} F1={res_cnx['ironbow_val_f1']:.4f}")
    gc.log(f"  MaxViT-4ch   : LOGO_AP={res_mv['logo_ap']:.4f} | Ironbow_Val_AP={res_mv['ironbow_val_ap']:.4f} F1={res_mv['ironbow_val_f1']:.4f}")
    gc.log(f"  Tabular-64   : LOGO_AP={res_tab['logo_ap']:.4f} | Ironbow_Val_AP={res_tab['ironbow_val_ap']:.4f} F1={res_tab['ironbow_val_f1']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    main(refresh=args.refresh)
