"""V11 Step B2 (Revised): 4-Fold Strict LOGO Training of Zoom150-ConvNeXt & Stride-8+16 Mask-Aware 2.40x RoI Models."""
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
import timm
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

CODE_DIR = Path(__file__).resolve().parents[1]
V4_DIR = CODE_DIR / "v4_hotspot"
V6_DIR = CODE_DIR / "v6_hotspot"
V8_DIR = CODE_DIR / "v8_hotspot"
V11_DIR = Path(__file__).resolve().parent
for _p in (str(CODE_DIR), str(V4_DIR), str(V6_DIR), str(V8_DIR), str(V11_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

import gemini_common as gc
import v4_train_cnn as v4cnn
import v6_score_and_train as v6st
import v8_train_ctx_models as v8t
import v11_build_widectx240 as v11w

ART4 = CODE_DIR / "artifacts_v4"
ART8 = CODE_DIR / "artifacts_v8"
ART11 = CODE_DIR / "artifacts_v11"
ART11.mkdir(parents=True, exist_ok=True)

LOGO_FOLD = v4cnn.LOGO_FOLD
H_W, W_W = v11w.H_W, v11w.W_W  # 192, 144
H_Z, W_Z = v8t.H8, v8t.W8      # 160, 112
C0_LO, C0_HI = v11w.C0_LO, v11w.C0_HI
C12_LO, C12_HI = v11w.C12_LO, v11w.C12_HI
NEUTRAL_C0 = int(round((0.0 - C0_LO) / (C0_HI - C0_LO) * 255.0))     # 64
NEUTRAL_C12 = int(round((0.0 - C12_LO) / (C12_HI - C12_LO) * 255.0))  # 51

YY_G, XX_G = np.mgrid[0:H_W, 0:W_W].astype(np.float32)
GX_NORM = np.linspace(-1.0, 1.0, W_W, dtype=np.float32)[None, :]
GY_NORM = np.linspace(-1.0, 1.0, H_W, dtype=np.float32)[:, None]

YY_Z, XX_Z = np.mgrid[0:H_Z, 0:W_Z].astype(np.float32)
GX_Z = np.linspace(-1.0, 1.0, W_Z, dtype=np.float32)[None, :]
GY_Z = np.linspace(-1.0, 1.0, H_Z, dtype=np.float32)[:, None]
K11 = np.ones((11, 11), dtype=np.uint8)
K21 = np.ones((21, 21), dtype=np.uint8)


# =============================================================================
# 1. Stride-8+16 Mask-Aware RoI Network (Zero-Leakage Thermal-Only Backbone!)
# =============================================================================
class MaskAwareWctxNet(nn.Module):
    """Thermal-only 3-ch backbone + Stride-8+16 Mask-Aware 5-way RoI pooling [tgt_avg, tgt_max, nbr_avg, nbr_max, diff]."""

    def __init__(self, timm_name: str, pretrained: bool = True, drop_path_rate: float = 0.12):
        super().__init__()
        kw = {"pretrained": pretrained, "in_chans": 3, "features_only": True}
        if "convnext" in timm_name:
            kw["drop_path_rate"] = drop_path_rate
        self.enc = timm.create_model(timm_name, **kw)
        chs = self.enc.feature_info.channels()
        c8, c16 = chs[-3], chs[-2]  # stride-8 and stride-16 for both ResNet34 and ConvNeXt-Tiny!
        self.proj = nn.Sequential(
            nn.Conv2d(c8 + c16, 256, 1, bias=False),
            nn.GroupNorm(8, 256),
            nn.SiLU(inplace=True),
        )
        self.head_mlp = nn.Sequential(
            nn.Dropout(0.30),
            nn.Linear(256 * 5, 256),
            nn.SiLU(inplace=True),
            nn.Dropout(0.20),
        )
        self.binary = nn.Linear(256, 1)
        self.cause = nn.Linear(256, len(gc.IR_CAUSES))
        nn.init.zeros_(self.binary.bias)

    def forward(self, x5: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x3 = x5[:, :3]      # Thermal only: masks NEVER enter conv1!
        m_tgt = x5[:, 3:4]
        m_nbr = x5[:, 4:5]

        feats = self.enc(x3)
        f8 = feats[-3]
        f16 = F.interpolate(feats[-2], size=f8.shape[-2:], mode="bilinear", align_corners=False)
        fm = self.proj(torch.cat([f8, f16], dim=1))

        mt = F.interpolate(m_tgt, size=fm.shape[-2:], mode="area")
        mn = F.interpolate(m_nbr, size=fm.shape[-2:], mode="area")
        mt_sum = mt.sum(dim=(2, 3)).clamp(min=1e-4)
        tgt_avg = (fm * mt).sum(dim=(2, 3)) / mt_sum

        mt_hi = mt > 0.25
        # Fallback if very thin panel at stride 8
        has_mt = mt_hi.any(dim=2, keepdim=True).any(dim=3, keepdim=True)
        mt_mask = torch.where(has_mt, mt_hi, mt > 0.05)
        tgt_max = torch.where(mt_mask, fm, -1e4).amax(dim=(2, 3))
        tgt_max = torch.where(tgt_max < -1e3, tgt_avg, tgt_max)

        mn_sum = mn.sum(dim=(2, 3))
        has_nbr = (mn_sum > 0.15).float()
        nbr_avg = torch.where(has_nbr > 0.5, (fm * mn).sum(dim=(2, 3)) / mn_sum.clamp(min=1e-4), torch.zeros_like(tgt_avg))

        mn_hi = mn > 0.25
        nbr_raw_max = torch.where(mn_hi, fm, -1e4).amax(dim=(2, 3))
        has_mn_hi = mn_hi.any(dim=(2, 3)) & (mn_sum > 0.15)
        nbr_max = torch.where(has_mn_hi, nbr_raw_max, torch.zeros_like(tgt_avg))

        diff = torch.where(has_mn_hi, tgt_max - nbr_max, tgt_max - tgt_avg)
        rep = torch.cat([tgt_avg, tgt_max, nbr_avg, nbr_max, diff], dim=1)
        h = self.head_mlp(rep)
        return self.binary(h).squeeze(1), self.cause(h)


def to_ma240_batch(arr_u8: np.ndarray) -> np.ndarray:
    ch0 = arr_u8[..., 0:1].astype(np.float32) / 255.0 * (C0_HI - C0_LO) + C0_LO
    ch12 = arr_u8[..., 1:3].astype(np.float32) / 255.0 * (C12_HI - C12_LO) + C12_LO
    ch012 = np.clip(np.concatenate([ch0, ch12], axis=-1), -5.0, 12.0) / 3.0
    ch34 = arr_u8[..., 3:5].astype(np.float32) / 255.0
    return np.concatenate([ch012, ch34], axis=-1).transpose(0, 3, 1, 2).copy()


class MaskAware240Dataset(Dataset):
    """Balanced, non-leaking 5-ch dataset with symmetric shadows and neighbor bleed."""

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
            if random.random() < 0.50:
                M = cv2.getRotationMatrix2D((W_W * 0.5, H_W * 0.5), random.uniform(-3.0, 3.0), random.uniform(0.95, 1.05))
                M[0, 2] += random.uniform(-0.025 * W_W, 0.025 * W_W)
                M[1, 2] += random.uniform(-0.025 * H_W, 0.025 * H_W)
                ch012_u8 = cv2.warpAffine(
                    arr[:, :, :3], M, (W_W, H_W),
                    flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(NEUTRAL_C0, NEUTRAL_C12, NEUTRAL_C12),
                )
                ch34_u8 = cv2.warpAffine(
                    arr[:, :, 3:], M, (W_W, H_W),
                    flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0),
                )
                arr = np.dstack([ch012_u8, ch34_u8])

        ch0 = arr[:, :, 0:1].astype(np.float32) / 255.0 * (C0_HI - C0_LO) + C0_LO
        ch12 = arr[:, :, 1:3].astype(np.float32) / 255.0 * (C12_HI - C12_LO) + C12_LO
        ch012 = np.concatenate([ch0, ch12], axis=-1)
        m_tgt = arr[:, :, 3].astype(np.float32) / 255.0
        m_nbr = arr[:, :, 4].astype(np.float32) / 255.0
        y_val = float(self.y[idx])

        if self.augment:
            # 1. Mild Neighbor-Bleed Hard-Negative (p=0.25 on y=0, strictly inside m_nbr)
            if y_val < 0.5 and random.random() < 0.25:
                ny, nx = np.where((m_nbr > 0.5) & (m_tgt < 0.5))
                if len(ny) > 0:
                    p = random.randrange(len(ny))
                    cy, cx = float(ny[p]), float(nx[p])
                    sy, sx = random.uniform(5.0, 11.0), random.uniform(5.0, 11.0)
                    amp = random.uniform(4.0, 8.5)
                    blob = amp * np.exp(-0.5 * (((YY_G - cy) / sy) ** 2 + ((XX_G - cx) / sx) ** 2))
                    blob = np.where(m_tgt > 0.5, 0.0, blob)
                    ch012[:, :, 0] += blob * random.uniform(0.85, 1.10)
                    ch012[:, :, 1] += blob * random.uniform(0.90, 1.15)
                    ch012[:, :, 2] += blob * random.uniform(0.85, 1.15)

            # 2. Symmetric Cold Shadow (p=0.20 on y=0 fg, AND p=0.15 on y=1 neighbor-only!)
            if (y_val < 0.5 and random.random() < 0.20) or (y_val > 0.5 and random.random() < 0.15):
                ang = random.uniform(0, 2.0 * np.pi)
                proj = np.cos(ang) * GX_NORM + np.sin(ang) * GY_NORM - random.uniform(-0.2, 0.4)
                sh_w = np.clip(proj * random.uniform(3.0, 6.0), 0.0, 1.0)
                drop = random.uniform(2.5, 5.0) * sh_w
                sh_mask = ((m_tgt > 0.5) | (m_nbr > 0.5)) if y_val < 0.5 else (m_nbr > 0.5)
                for c in (0, 1, 2):
                    ch012[:, :, c] -= drop * sh_mask.astype(np.float32)

            # 3. Proven V8 Bright-Column Saturation Clipping & Jitter
            if random.random() < 0.35:
                c_cap = random.uniform(2.6, 6.5)
                ch012 = np.minimum(ch012, c_cap)
                ramp = (random.gauss(0.0, 0.20) * GX_NORM + random.gauss(0.0, 0.20) * GY_NORM)[:, :, None]
                ch012 = ch012 + ramp
            elif random.random() < 0.60:
                ch012 = ch012 * random.uniform(0.82, 1.18)

        ch012 = np.clip(ch012, -5.0, 12.0) / 3.0
        x = np.concatenate([ch012, m_tgt[:, :, None], m_nbr[:, :, None]], axis=-1).transpose(2, 0, 1).astype(np.float32)
        return torch.from_numpy(x), y_val, int(self.cause[idx])


# =============================================================================
# 2. Un-Shrunk 1.50x Center-Zoom Network ([Ch1_Pln1.0, Ch2_8NN, Ch3_Tgt1.0] -> 160x112)
# =============================================================================
def slice_zoom150_batch(arr_u8: np.ndarray) -> np.ndarray:
    """Slice [36:156, 27:117] (1.50x center) channels [1, 2, 3], resize to (160, 112), normalize identically to V8."""
    sub = arr_u8[:, 36:156, 27:117][:, :, :, [1, 2, 3]]
    b = len(sub)
    out = np.empty((b, 3, H_Z, W_Z), dtype=np.float32)
    for i in range(b):
        rs = cv2.resize(sub[i], (W_Z, H_Z), interpolation=cv2.INTER_LINEAR)
        ch01 = rs[:, :, :2].astype(np.float32) / 255.0 * (C12_HI - C12_LO) + C12_LO
        ch01 = np.clip(ch01, -4.0, 12.0) / 3.0
        ch2 = (rs[:, :, 2:3] > 127).astype(np.float32)
        out[i] = np.concatenate([ch01, ch2], axis=-1).transpose(2, 0, 1)
    return out


class Zoom150Dataset(Dataset):
    """Un-shrunk 1.50x Center-Zoom dataset matching V8Ctx135Dataset's proven augmentation recipe."""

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
        sub = self.tensors[idx, 36:156, 27:117][:, :, [1, 2, 3]]
        arr = cv2.resize(sub, (W_Z, H_Z), interpolation=cv2.INTER_LINEAR)
        arr[:, :, 2] = np.where(arr[:, :, 2] > 127, 255, 0).astype(np.uint8)

        if self.augment:
            if random.random() < 0.5:
                arr = arr[:, ::-1].copy()
            if random.random() < 0.5:
                arr = arr[::-1, :].copy()
            if random.random() < 0.55:
                M = cv2.getRotationMatrix2D((W_Z * 0.5, H_Z * 0.5), random.uniform(-3.0, 3.0), random.uniform(0.95, 1.05))
                M[0, 2] += random.uniform(-0.03 * W_Z, 0.03 * W_Z)
                M[1, 2] += random.uniform(-0.03 * H_Z, 0.03 * H_Z)
                ch01_u8 = cv2.warpAffine(arr[:, :, :2], M, (W_Z, H_Z), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(NEUTRAL_C12, NEUTRAL_C12))
                ch2_u8 = cv2.warpAffine(arr[:, :, 2], M, (W_Z, H_Z), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                arr = np.dstack([ch01_u8, ch2_u8])

        ch01 = arr[:, :, :2].astype(np.float32) / 255.0 * (C12_HI - C12_LO) + C12_LO
        m_f = arr[:, :, 2].astype(np.float32) / 255.0
        y_val = float(self.y[idx])

        if self.augment:
            m_u8 = (m_f > 0.5).astype(np.uint8)
            if y_val < 0.5 and random.random() < 0.20 and np.any(m_u8):
                dil_far = cv2.dilate(m_u8, K21)
                dil_near = cv2.dilate(m_u8, K11)
                cand_y, cand_x = np.where((dil_far > 0) & (dil_near == 0))
                if len(cand_y) > 0:
                    p = random.randrange(len(cand_y))
                    cy, cx = float(cand_y[p]), float(cand_x[p])
                    sy, sx = random.uniform(3.0, 6.0), random.uniform(3.0, 6.0)
                    amp = random.uniform(4.0, 9.0)
                    blob = amp * np.exp(-0.5 * (((YY_Z - cy) / sy) ** 2 + ((XX_Z - cx) / sx) ** 2))
                    ch01[:, :, 0] += blob
                    ch01[:, :, 1] += blob * random.uniform(0.85, 1.15)

            if random.random() < 0.35:
                c_cap = random.uniform(2.4, 6.0)
                ch01 = np.minimum(ch01, c_cap)
                ramp = (random.gauss(0.0, 0.22) * GX_Z + random.gauss(0.0, 0.22) * GY_Z)[:, :, None]
                ch01 = ch01 + ramp
                if y_val > 0.5 and random.random() < 0.15 and np.any(m_u8):
                    in_max = float(ch01[m_u8 > 0].max())
                    if in_max > 0.5:
                        ch01 = np.where(ch01 > 0.70 * in_max, ch01 * 1.35, ch01)
            else:
                if random.random() < 0.65:
                    ch01 = ch01 * random.uniform(0.85, 1.18)
                if random.random() < 0.45:
                    for ch in (0, 1):
                        ch01[:, :, ch] += random.uniform(-0.4, 0.4) * GX_Z + random.uniform(-0.4, 0.4) * GY_Z

        ch01 = np.clip(ch01, -4.0, 12.0) / 3.0
        x = np.concatenate([ch01, m_f[:, :, None]], axis=-1).transpose(2, 0, 1).astype(np.float32)
        return torch.from_numpy(x), y_val, int(self.cause[idx])


@torch.no_grad()
def infer_4x_loader(net: nn.Module, loader: DataLoader, device: str) -> tuple[np.ndarray, np.ndarray]:
    net.eval()
    zs, cs = [], []
    with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
        for xb, _, _ in loader:
            xt = xb.to(device, non_blocking=True)
            z0, c0 = net(xt)
            z1, c1 = net(torch.flip(xt, dims=[-1]))
            z2, c2 = net(torch.flip(xt, dims=[-2]))
            z3, c3 = net(torch.flip(xt, dims=[-2, -1]))
            zs.append((0.25 * (z0 + z1 + z2 + z3).float()).cpu().numpy())
            cs.append((0.25 * (c0 + c1 + c2 + c3).float()).cpu().numpy())
    return np.concatenate(zs, axis=0), np.concatenate(cs, axis=0)


@torch.no_grad()
def infer_4x_array(net: nn.Module, tens_u8: np.ndarray, batch_fn: Any, device: str, batch_size: int = 96) -> tuple[np.ndarray, np.ndarray]:
    net.eval()
    zs, cs = [], []
    with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
        for i in range(0, len(tens_u8), batch_size):
            x = batch_fn(tens_u8[i : i + batch_size])
            xt = torch.from_numpy(x).to(device)
            z0, c0 = net(xt)
            z1, c1 = net(torch.flip(xt, dims=[-1]))
            z2, c2 = net(torch.flip(xt, dims=[-2]))
            z3, c3 = net(torch.flip(xt, dims=[-2, -1]))
            zs.append((0.25 * (z0 + z1 + z2 + z3).float()).cpu().numpy())
            cs.append((0.25 * (c0 + c1 + c2 + c3).float()).cpu().numpy())
    return np.concatenate(zs, axis=0), np.concatenate(cs, axis=0)


def train_and_eval_model(
    mode: str,  # "zoom150" | "ma240"
    tag: str,
    backbone_name: str,
    ckpt_prefix: str,
    epochs: int,
    lr_backbone: float,
    lr_head: float,
    batch_size: int,
    samples_per_epoch: int,
    seed_base: int,
    tensors_tr: np.ndarray,
    tensors_te: np.ndarray,
    val_tens: np.ndarray,
    y: np.ndarray,
    cause_local: np.ndarray,
    grp: np.ndarray,
    fold_logo: np.ndarray,
    hard_neg_all: np.ndarray,
    adj_to_pos: np.ndarray,
    y_val: np.ndarray,
    val_fold_logo: np.ndarray,
    col_idx: np.ndarray,
    g_med_col: np.ndarray,
    strict_tracks: list[list[int]],
    wide_tracks: list[list[int]],
    pdiag_te: dict[str, np.ndarray],
    v8_col_z: np.ndarray,
    device: str,
    refresh: bool,
) -> dict[str, Any]:
    t0 = time.time()
    oof_z = np.zeros(len(y), dtype=np.float32)
    oof_z_cal = np.zeros(len(y), dtype=np.float32)
    oof_c = np.zeros((len(y), len(gc.IR_CAUSES)), dtype=np.float32)
    te_z = np.zeros(len(tensors_te), dtype=np.float32)
    te_z_cal = np.zeros(len(tensors_te), dtype=np.float32)
    te_c = np.zeros((len(tensors_te), len(gc.IR_CAUSES)), dtype=np.float32)
    val_z = np.zeros(len(val_tens), dtype=np.float32)

    ds_cls = Zoom150Dataset if mode == "zoom150" else MaskAware240Dataset
    batch_fn = slice_zoom150_batch if mode == "zoom150" else to_ma240_batch

    def _make_net(pretrained: bool) -> nn.Module:
        if mode == "zoom150":
            return v4cnn.V4VisionNet(backbone_name, pretrained=pretrained).to(device)
        return MaskAwareWctxNet(backbone_name, pretrained=pretrained).to(device)

    for fold in range(4):
        ckpt_path = ART11 / f"{ckpt_prefix}_fold{fold}.pt"
        tr_idx = np.flatnonzero(fold_logo != fold)
        va_idx = np.flatnonzero(fold_logo == fold)
        va_ds = ds_cls(tensors_tr, y, cause_local, va_idx, augment=False)
        va_loader = DataLoader(va_ds, batch_size=96, num_workers=0, pin_memory=(device == "cuda"))

        sv_f2_mask = np.flatnonzero(val_fold_logo == 2)
        if fold == 2 and len(sv_f2_mask) > 0:
            sv_f2_loader = DataLoader(ds_cls(val_tens, y_val, np.full(len(y_val), -1, np.int64), sv_f2_mask, augment=False), batch_size=96, num_workers=0)

        if ckpt_path.exists() and not refresh:
            gc.log(f"[{tag}] Reusing {ckpt_path.name}")
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            net = _make_net(pretrained=False)
            net.load_state_dict({k: v.float() for k, v in ck["state"].items()})
        else:
            v6st.seed_all(seed_base + fold * 71)
            weights = v4cnn.build_group_balanced_weights(tr_idx, y, grp, hard_neg_all)
            tr_ds = ds_cls(tensors_tr, y, cause_local, tr_idx, augment=True)
            net = _make_net(pretrained=True)

            if mode == "zoom150":
                bb_params = list(net.backbone.parameters())
                hd_params = list(net.binary.parameters()) + list(net.cause.parameters())
            else:
                bb_params = list(net.enc.parameters())
                hd_params = list(net.proj.parameters()) + list(net.head_mlp.parameters()) + list(net.binary.parameters()) + list(net.cause.parameters())

            opt = torch.optim.AdamW(
                [{"params": bb_params, "lr": lr_backbone}, {"params": hd_params, "lr": lr_head}],
                weight_decay=2e-2 if mode == "ma240" else 1e-2,
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-6)
            scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

            best_sel = -1.0
            best_ap = -1.0
            best_state = None
            best_ep = 0
            t_f = time.time()

            for ep in range(epochs):
                sampler = WeightedRandomSampler(
                    torch.from_numpy(weights),
                    num_samples=samples_per_epoch,
                    replacement=True,
                    generator=torch.Generator().manual_seed(seed_base + fold * 199 + ep),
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

                va_z, _ = v8t.infer_ctx135_loader(net, va_loader, device)
                ap = float(average_precision_score(y[va_idx], va_z))
                sel = ap
                extra = ""
                if fold == 2 and len(sv_f2_mask) > 0:
                    sv_z, _ = v8t.infer_ctx135_loader(net, sv_f2_loader, device)
                    sv_ap = float(average_precision_score(y_val[sv_f2_mask], sv_z))
                    sel = 0.60 * ap + 0.40 * sv_ap
                    extra = f" SynValF2={sv_ap:.4f}"

                pos_gs = [g for g in ("G01", "G02", "G03", "G04") if np.any(grp[va_idx] == g)]
                pg_str = " ".join(f"{g}={average_precision_score(y[va_idx][grp[va_idx]==g], va_z[grp[va_idx]==g]):.4f}" for g in pos_gs)
                mark = " *" if sel > best_sel else ""
                gc.log(f"[{tag} F{fold}] ep={ep+1:02d}/{epochs} loss={ep_loss/len(tr_loader):.4f} val_AP={ap:.4f} ({pg_str}){extra}{mark}")
                if sel > best_sel:
                    best_sel = sel
                    best_ap = ap
                    best_ep = ep + 1
                    best_state = {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for k, v in net.state_dict().items()}

            assert best_state is not None
            net.load_state_dict({k: v.float() for k, v in best_state.items()})
            tmp = ckpt_path.with_suffix(".tmp")
            torch.save({"state": best_state, "best_ap": best_ap, "best_ep": best_ep, "fold": fold, "backbone": backbone_name}, tmp)
            os.replace(tmp, ckpt_path)
            gc.log(f"[{tag} F{fold}] Saved {ckpt_path.name} (best_ep={best_ep}, val_AP={best_ap:.4f}, {time.time()-t_f:.1f}s)")

        tr_neg_idx = tr_idx[y[tr_idx] < 0.5]
        rng = np.random.RandomState(seed_base + fold)
        cal_idx = rng.choice(tr_neg_idx, size=min(4000, len(tr_neg_idx)), replace=False)
        cal_ds = ds_cls(tensors_tr, y, cause_local, cal_idx, augment=False)
        cal_loader = DataLoader(cal_ds, batch_size=96, num_workers=0, pin_memory=(device == "cuda"))
        z_tr_neg, _ = infer_4x_loader(net, cal_loader, device)
        q50 = float(np.median(z_tr_neg))
        q99 = float(np.percentile(z_tr_neg, 99.0))
        scale = max(q99 - q50, 0.5)

        fz, fc = infer_4x_loader(net, va_loader, device)
        oof_z[va_idx] = fz
        oof_z_cal[va_idx] = (fz - q50) / scale
        oof_c[va_idx] = fc

        tz, tc = infer_4x_array(net, tensors_te, batch_fn, device, batch_size=96)
        te_z += tz / 4.0
        te_z_cal += ((tz - q50) / scale) / 4.0
        te_c += tc / 4.0

        vm = np.flatnonzero(val_fold_logo == fold)
        if len(vm) > 0:
            vz, _ = infer_4x_array(net, val_tens[vm], batch_fn, device, batch_size=96)
            val_z[vm] = vz

        gc.log(f"[{tag} F{fold}] cal q50={q50:.2f}, q99={q99:.2f}, sc={scale:.2f} | fold_AP_4x={average_precision_score(y[va_idx], fz):.4f}")
        del net
        torch.cuda.empty_cache()

    val_z_cal = v6st._calibrate_val_per_fold(val_z, y_val, val_fold_logo)
    logo_ap = float(average_precision_score(y, oof_z_cal))
    per_group_ap = {g: round(float(average_precision_score(y[grp == g], oof_z_cal[grp == g])), 4) for g in ("G01", "G02", "G03", "G04")}
    per_fold_ap = {f: round(float(average_precision_score(y[fold_logo == f], oof_z_cal[fold_logo == f])), 4) for f in range(4)}
    f1, pr, rc, ib_ap = v6st._best_f1(y_val, val_z_cal)

    adj_neg_z = oof_z_cal[adj_to_pos & (y == 0)]
    pos_z = oof_z_cal[y == 1]
    col_z = te_z[col_idx]
    col_c = te_c[col_idx]
    cdiag = v8t._compute_color_diagnostics(col_z, col_idx, g_med_col, len(tensors_te), strict_tracks, wide_tracks)

    c_ha4 = float(np.corrcoef(col_z, pdiag_te["hot_a4"][col_idx])[0, 1])
    c_cp95 = float(np.corrcoef(col_z, pdiag_te["ch0_p95"][col_idx])[0, 1])
    c_v8 = float(np.corrcoef(col_z, v8_col_z)[0, 1])

    gc.log(f"\n[{tag}] STRICT 4-FOLD LOGO AP = {logo_ap:.4f} | folds={per_fold_ap} | groups={per_group_ap}")
    gc.log(
        f"[{tag}] adj_neg(n={len(adj_neg_z)}) mean={adj_neg_z.mean():.2f} p95={np.percentile(adj_neg_z, 95):.2f} | "
        f"POS(n={len(pos_z)}) mean={pos_z.mean():.2f} p10={np.percentile(pos_z, 10):.2f} p50={np.median(pos_z):.2f}"
    )
    gc.log(
        f"[{tag}] SynVal AP={ib_ap:.4f} bestF1={f1:.4f} (P={pr:.4f}, R={rc:.4f}) | "
        f"COLOR trk_corr={cdiag['trk_corr']:.4f} agree={cdiag['strict_trk_agree']:.4f} | "
        f"ROSETTA: hot_a4={c_ha4:+.3f} ch0_p95={c_cp95:+.3f} vs_V8={c_v8:+.3f} ({time.time()-t0:.1f}s)\n"
    )

    return {
        "oof_z": oof_z, "oof_z_cal": oof_z_cal, "oof_cause": oof_c,
        "te_z": te_z, "te_z_cal": te_z_cal, "te_cause": te_c,
        "val_z": val_z, "val_z_cal": val_z_cal,
        "col_z": col_z, "col_c": col_c,
        "logo_ap": logo_ap, "per_fold_ap": per_fold_ap, "per_group_ap": per_group_ap,
        "ironbow_val_ap": ib_ap, "ironbow_val_f1": f1,
        "col_diag": cdiag,
        "rosetta": {"corr_hot_a4": c_ha4, "corr_ch0_p95": c_cp95, "corr_v8": c_v8},
    }


def main(refresh: bool = False, which: str = "all") -> dict[str, Any]:
    out_path = ART11 / "v11_wctx_preds.pkl"
    results: dict[str, Any] = {}
    if out_path.exists() and not refresh:
        with out_path.open("rb") as f:
            results = pickle.load(f)

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with (gc.ART_DIR / "features_IR_v1.pkl").open("rb") as f:
        pack_ir = pickle.load(f)
    with (gc.ART_DIR / "flight_graphs_v1.pkl").open("rb") as f:
        graphs = pickle.load(f)
    with (ART4 / "v4_ir_data.pkl").open("rb") as f:
        v4d = pickle.load(f)
    with (ART8 / "v8_ctx135_meta.pkl").open("rb") as f:
        meta = pickle.load(f)
    with (ART8 / "v8_model_preds.pkl").open("rb") as f:
        v8p = pickle.load(f)
    with (ART11 / "v11_phys_diag.pkl").open("rb") as f:
        pdiag = pickle.load(f)
    with (ART11 / "v11_color_tracks.pkl").open("rb") as f:
        ctrk = pickle.load(f)

    tensors_tr = np.load(ART11 / "v11_wctx_tr.npy", mmap_mode="r")
    tensors_te = np.load(ART11 / "v11_wctx_te.npy", mmap_mode="r")
    val_tens = np.load(ART11 / "v11_wctx_val.npy", mmap_mode="r")

    y = pack_ir["y_anom"].astype(np.int32)
    grp = pack_ir["row_groups"]
    fold_logo = np.array([LOGO_FOLD[str(g)] for g in grp], dtype=np.int32)
    ir_cause_map = {gc.CAUSES.index(c): i for i, c in enumerate(gc.IR_CAUSES)}
    y_c_all = pack_ir["matched_cause"]
    cause_local = np.array([ir_cause_map.get(int(c), -1) if y[i] == 1 else -1 for i, c in enumerate(y_c_all)], dtype=np.int64)
    j_r995 = v4d["feat_names"].index("r_p995")
    hard_neg = (y == 0) & (v4d["F_tr"][:, j_r995] > 3.2)
    adj_to_pos = meta["adj_to_pos"].astype(bool)
    hard_neg_all = hard_neg | adj_to_pos

    y_val = meta["y_val"].astype(np.int32)
    val_fold_logo = np.array([LOGO_FOLD[str(g)] for g in meta["groups_val"]], dtype=np.int32)
    col_idx = meta["col_idx"]
    g_med_col = meta["te_diag"]["g_med"][col_idx]
    g_ir = graphs["IR"]
    strict_trks_all = ctrk["tracks_color_v11"] + [t for t in g_ir["te_tracks_strict"] if len(t) > 1]

    specs = [
        ("v11_zoom150_cnx", "zoom150", "V11-Zoom150-Cnx", "convnext_tiny.in12k_ft_in1k", "v11_zoom150_cnx", 8, 1.2e-4, 5.0e-4, 48, 5600, 20261130),
        ("v11_ma240_cnx",   "ma240",   "V11-MA240-Cnx",   "convnext_tiny.in12k_ft_in1k", "v11_ma240_cnx",   8, 1.0e-4, 5.0e-4, 48, 4800, 20261231),
        ("v11_ma240_r34",   "ma240",   "V11-MA240-R34",   "resnet34.a1_in1k",            "v11_ma240_r34",   8, 1.5e-4, 5.0e-4, 64, 4800, 20261332),
    ]

    for mkey, mode, tag, bb, pfx, ep, lrb, lrh, bs, spe, sb in specs:
        if which != "all" and mkey != which:
            continue
        if mkey in results and not refresh:
            gc.log(f"Reusing {mkey} from {out_path.name}")
            continue
        gc.log(f"\n=== Training {tag} ({bb}, mode={mode}) ===")
        results[mkey] = train_and_eval_model(
            mode=mode, tag=tag, backbone_name=bb, ckpt_prefix=pfx,
            epochs=ep, lr_backbone=lrb, lr_head=lrh, batch_size=bs,
            samples_per_epoch=spe, seed_base=sb,
            tensors_tr=tensors_tr, tensors_te=tensors_te, val_tens=val_tens,
            y=y, cause_local=cause_local, grp=grp, fold_logo=fold_logo,
            hard_neg_all=hard_neg_all, adj_to_pos=adj_to_pos,
            y_val=y_val, val_fold_logo=val_fold_logo,
            col_idx=col_idx, g_med_col=g_med_col,
            strict_tracks=strict_trks_all, wide_tracks=g_ir["te_tracks_wide"],
            pdiag_te=pdiag["te_diag"], v8_col_z=v8p["v8_ctx135_cnx"]["col_z"],
            device=device, refresh=refresh,
        )
        # Incremental atomic save after each model finishes!
        tmp = out_path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            pickle.dump(results, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, out_path)

    gc.log(f"[Step B2 DONE in {time.time()-t0:.1f}s] Saved {list(results.keys())} -> {out_path}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--which", default="all")
    args = parser.parse_args()
    main(refresh=args.refresh, which=args.which)
