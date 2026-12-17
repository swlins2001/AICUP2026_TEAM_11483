"""V10 Step 1: Zero-Domain-Gap Self-Supervised COLOR Domain-Adapted 4-Fold Strict LOGO 1.35x Context Models."""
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
from torch.utils.data import DataLoader, Dataset

CODE_DIR = Path(__file__).resolve().parents[1]
V4_DIR = CODE_DIR / "v4_hotspot"
V6_DIR = CODE_DIR / "v6_hotspot"
V7_DIR = CODE_DIR / "v7_hotspot"
V8_DIR = CODE_DIR / "v8_hotspot"
for _p in (str(CODE_DIR), str(V4_DIR), str(V6_DIR), str(V7_DIR), str(V8_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

import gemini_common as gc
import gemini_models as gm
import v4_train_cnn as v4cnn
import v6_score_and_train as v6st
import v8_build_ctx135 as v8b
import v8_train_ctx_models as v8tm

ART4 = CODE_DIR / "artifacts_v4"
ART7 = CODE_DIR / "artifacts_v7"
ART8 = CODE_DIR / "artifacts_v8"
ART10 = CODE_DIR / "artifacts_v10"
ART10.mkdir(parents=True, exist_ok=True)

LOGO_FOLD = v4cnn.LOGO_FOLD
H8, W8 = v8b.H8, v8b.W8
C_LO, C_HI = v8b.C_LO, v8b.C_HI
NEUTRAL_C_U8 = v8tm.NEUTRAL_C_U8

K3 = np.ones((3, 3), dtype=np.uint8)
K19 = np.ones((19, 19), dtype=np.uint8)
K21 = np.ones((21, 21), dtype=np.uint8)
YY_GRID = v8tm.YY_GRID
XX_GRID = v8tm.XX_GRID
GX_NORM = v8tm.GX_NORM
GY_NORM = v8tm.GY_NORM


def _decode_ch01(arr_u8: np.ndarray) -> np.ndarray:
    return arr_u8[:, :, :2].astype(np.float32) / 255.0 * (C_HI - C_LO) + C_LO


class V10Ctx135Net(nn.Module):
    """V8 Ctx135Net architecture supporting native 160x112 ConvNeXt-Tiny & warm-started fine-tuning."""

    def __init__(self, timm_name: str, input_224: bool = False, dropout: float = 0.30, pretrained: bool = True):
        super().__init__()
        self.input_224 = input_224
        self.backbone = timm.create_model(timm_name, pretrained=pretrained, num_classes=0)
        dim = self.backbone.num_features
        self.dropout = nn.Dropout(dropout)
        self.binary = nn.Linear(dim, 1)
        self.cause = nn.Linear(dim, len(gc.IR_CAUSES))
        nn.init.zeros_(self.binary.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.input_224 and (x.shape[-2] != 224 or x.shape[-1] != 224):
            ch01 = F.interpolate(x[:, :2], size=(224, 224), mode="bilinear", align_corners=False)
            ch2 = F.interpolate(x[:, 2:3], size=(224, 224), mode="nearest")
            x = torch.cat([ch01, ch2], dim=1)
        feat = self.dropout(self.backbone(x))
        return self.binary(feat).squeeze(1), self.cause(feat)


def build_color_banks(
    tensors_te: np.ndarray,
    col_idx: np.ndarray,
    v8p: dict[str, Any],
    v7p: dict[str, Any],
    meta8: dict[str, Any],
    strict_tracks: list[list[int]],
    wide_tracks: list[list[int]],
    pct_thr: float = 68.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build zero-leakage clean COLOR background pool (< pct_thr) + real COLOR consensus hotspot delta stamps."""
    n_te = len(tensors_te)
    z8c = v8p["v8_ctx135_cnx"]["col_z"]
    z6c = v7p["existing"]["v6_clean_cnx"]["col_z"]
    z7c = v7p["v7_tarc_cnx"]["col_z"]

    full8 = np.zeros(n_te, dtype=np.float32)
    full8[col_idx] = z8c
    ts8_full, _ = gm._compute_loo_track_means(full8, strict_tracks, wide_tracks)
    ts8c = ts8_full[col_idx]

    ring_any = meta8["te_diag"]["ring_any"][col_idx].astype(bool)
    r_pk = meta8["te_diag"]["r_pk_top16"][col_idx]
    g_med_col = meta8["te_diag"]["g_med"][col_idx]
    pg_col = meta8["poly_geom_te"][col_idx]

    clean_m = (
        (z8c < np.percentile(z8c, pct_thr))
        & (z6c < np.percentile(z6c, pct_thr))
        & (z7c < np.percentile(z7c, pct_thr))
        & (~ring_any)
        & (r_pk < np.percentile(r_pk, pct_thr))
        & (ts8c < np.percentile(ts8c, pct_thr))
    )
    clean_pos = np.flatnonzero(clean_m)
    clean_col_pool = col_idx[clean_pos]

    w_clean = np.ones(len(clean_col_pool), dtype=np.float64)
    bright_or_narrow = (g_med_col[clean_pos] >= 200.0) | (pg_col[clean_pos, 1] < 0.72) | (pg_col[clean_pos, 2] > 2.2)
    w_clean[bright_or_narrow] = 2.0
    w_clean /= w_clean.sum()

    r8 = np.argsort(np.argsort(-z8c))
    r6 = np.argsort(np.argsort(-z6c))
    r7 = np.argsort(np.argsort(-z7c))
    cons_m = (r8 < 400) & (r6 < 500) & (r7 < 500) & (r_pk >= np.percentile(r_pk, 92.0))
    cand_pos = np.flatnonzero(cons_m)
    if len(cand_pos) < 60:
        cand_pos = np.argsort(r8 + r6 + r7)[:160]
    else:
        cand_pos = cand_pos[np.argsort((r8 + r6 + r7)[cand_pos])[:180]]

    stamps = []
    half = 12
    sz = 2 * half + 1
    for p in cand_pos:
        gi = int(col_idx[p])
        ch01 = _decode_ch01(tensors_te[gi])
        m = tensors_te[gi, :, :, 2] > 127
        if int(m.sum()) < 25:
            continue
        med0 = float(np.median(ch01[:, :, 0][m]))
        med1 = float(np.median(ch01[:, :, 1][m]))
        delta = np.maximum(ch01 - np.array([med0, med1], dtype=np.float32), 0.0)
        delta[~m] = 0.0
        idx_max = int(np.argmax(delta[:, :, 0]))
        py, px = divmod(idx_max, W8)
        if delta[py, px, 0] <= 2.0:
            continue
        patch = np.zeros((sz, sz, 2), dtype=np.float32)
        y0, y1 = max(0, py - half), min(H8, py + half + 1)
        x0, x1 = max(0, px - half), min(W8, px + half + 1)
        py0, px0 = y0 - (py - half), x0 - (px - half)
        patch[py0 : py0 + (y1 - y0), px0 : px0 + (x1 - x0)] = delta[y0:y1, x0:x1]
        stamps.append(patch)
        if len(stamps) >= 160:
            break

    stamp_bank = np.stack(stamps, axis=0)
    gc.log(
        f"[V10 DA Banks p<{pct_thr:.0f}] clean_col_pool={len(clean_col_pool)}/{len(col_idx)} "
        f"(bright_or_narrow={int(bright_or_narrow.sum())}), stamp_bank={stamp_bank.shape}"
    )
    return clean_col_pool, w_clean, stamp_bank


def _inject_hotspot_pattern(
    ch01: np.ndarray,
    cy: float,
    cx: float,
    g_med: float,
    stamp_bank: np.ndarray,
    amp_range: tuple[float, float] = (3.8, 10.5),
) -> np.ndarray:
    """Inject one of 3 identical realistic hotspot patterns at (cy, cx) — symmetric across inside-pos & outside-bleed-neg."""
    u = random.random()
    delta = np.zeros((H8, W8, 2), dtype=np.float32)
    a_lo, a_hi = amp_range

    if u < 0.45 or len(stamp_bank) == 0:
        sy = random.uniform(2.2, 6.2)
        sx = random.uniform(2.2, 6.2)
        amp = random.uniform(a_lo, a_hi)
        if g_med >= 200.0 and random.random() < 0.45:
            amp = min(amp, random.uniform(max(a_lo, 4.0), 6.8))
        dist2 = ((YY_GRID - cy) / sy) ** 2 + ((XX_GRID - cx) / sx) ** 2
        blob = np.exp(-0.5 * dist2)
        delta[:, :, 0] = amp * blob
        delta[:, :, 1] = amp * random.uniform(0.85, 1.15) * blob
    elif u < 0.75:
        st = stamp_bank[random.randrange(len(stamp_bank))].copy()
        k_rot = random.randrange(4)
        if k_rot > 0:
            st = np.rot90(st, k=k_rot, axes=(0, 1))
        if random.random() < 0.5:
            st = st[:, ::-1]
        st = st * random.uniform(0.80, 1.25)
        half = st.shape[0] // 2
        icy, icx = int(round(cy)), int(round(cx))
        y0, y1 = max(0, icy - half), min(H8, icy + half + 1)
        x0, x1 = max(0, icx - half), min(W8, icx + half + 1)
        if y1 > y0 and x1 > x0:
            sy0, sx0 = y0 - (icy - half), x0 - (icx - half)
            delta[y0:y1, x0:x1] = st[sy0 : sy0 + (y1 - y0), sx0 : sx0 + (x1 - x0)]
    else:
        sy = random.uniform(3.5, 7.5)
        sx = random.uniform(3.5, 7.5)
        amp = random.uniform(max(4.0, a_lo), max(a_hi, 10.5))
        d2 = ((YY_GRID - cy) / sy) ** 2 + ((XX_GRID - cx) / sx) ** 2
        core = np.exp(-0.5 * (d2 ** 1.25))
        shoulder = np.exp(-0.5 * (d2 * 0.45)) - np.exp(-0.5 * d2)
        sig = amp * core - random.uniform(0.4, 1.2) * np.maximum(shoulder, 0.0)
        delta[:, :, 0] = sig
        delta[:, :, 1] = sig * random.uniform(0.88, 1.12)

    out = ch01 + delta
    if g_med >= 200.0 and random.random() < 0.30:
        cap = random.uniform(4.5, 8.2)
        out = np.minimum(out, cap)
    return out


class V10EpochDataset(Dataset):
    """Per-epoch dataset mixing strict LOGO real Train samples + self-supervised COLOR DA."""

    def __init__(
        self,
        items: list[tuple[str, int]],
        tensors_tr: np.ndarray,
        tensors_te: np.ndarray,
        y_tr: np.ndarray,
        cause_tr: np.ndarray,
        g_med_te: np.ndarray,
        stamp_bank: np.ndarray,
        amp_range: tuple[float, float] = (3.8, 10.5),
        augment: bool = True,
    ):
        self.items = items
        self.tensors_tr = tensors_tr
        self.tensors_te = tensors_te
        self.y_tr = y_tr
        self.cause_tr = cause_tr
        self.g_med_te = g_med_te
        self.stamp_bank = stamp_bank
        self.amp_range = amp_range
        self.augment = augment

    def __len__(self) -> int:
        return len(self.items)

    def _geom_aug(self, arr: np.ndarray, mild_affine: bool = True) -> np.ndarray:
        if random.random() < 0.5:
            arr = arr[:, ::-1].copy()
        if random.random() < 0.5:
            arr = arr[::-1, :].copy()
        if mild_affine and random.random() < 0.50:
            M = cv2.getRotationMatrix2D((W8 * 0.5, H8 * 0.5), random.uniform(-3.0, 3.0), random.uniform(0.95, 1.05))
            M[0, 2] += random.uniform(-0.03 * W8, 0.03 * W8)
            M[1, 2] += random.uniform(-0.03 * H8, 0.03 * H8)
            c01 = cv2.warpAffine(arr[:, :, :2], M, (W8, H8), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(NEUTRAL_C_U8, NEUTRAL_C_U8))
            c2 = cv2.warpAffine(arr[:, :, 2], M, (W8, H8), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            arr = np.dstack([c01, c2])
        return arr

    def __getitem__(self, i: int):
        mode, idx = self.items[i]

        if mode == "real":
            arr = np.array(self.tensors_tr[idx], copy=True)
            if self.augment:
                arr = self._geom_aug(arr, mild_affine=True)
            ch01 = _decode_ch01(arr)
            m_f = arr[:, :, 2].astype(np.float32) / 255.0
            y_val = float(self.y_tr[idx])
            c_val = int(self.cause_tr[idx])

            if self.augment:
                m_u8 = (m_f > 0.5).astype(np.uint8)
                if y_val < 0.5 and random.random() < 0.15 and np.any(m_u8):
                    outer = (cv2.dilate(m_u8, K21) > 0) & (cv2.dilate(m_u8, K3) == 0)
                    cy_s, cx_s = np.where(outer)
                    if len(cy_s) > 0:
                        p = random.randrange(len(cy_s))
                        ch01 = _inject_hotspot_pattern(ch01, float(cy_s[p]), float(cx_s[p]), 140.0, self.stamp_bank, self.amp_range)

                if random.random() < 0.18:
                    ch01 = np.minimum(ch01, random.uniform(2.8, 6.2))
                else:
                    if random.random() < 0.55:
                        ch01 = ch01 * random.uniform(0.88, 1.15)
                    if random.random() < 0.35:
                        for ch in (0, 1):
                            ch01[:, :, ch] += random.uniform(-0.35, 0.35) * GX_NORM + random.uniform(-0.35, 0.35) * GY_NORM

        else:
            arr = np.array(self.tensors_te[idx], copy=True)
            arr = self._geom_aug(arr, mild_affine=False)
            ch01 = _decode_ch01(arr)
            m_f = arr[:, :, 2].astype(np.float32) / 255.0
            m_u8 = (m_f > 0.5).astype(np.uint8)
            g_m = float(self.g_med_te[idx])
            c_val = -1

            if mode == "col_pos":
                y_val = 1.0
                if np.any(m_u8):
                    er1 = cv2.erode(m_u8, K3) > 0
                    er9 = cv2.erode(m_u8, K19) > 0
                    edge_in = er1 & (~er9)
                    if random.random() < 0.45 and np.any(edge_in):
                        cand_y, cand_x = np.where(edge_in)
                    elif np.any(er9):
                        cand_y, cand_x = np.where(er9)
                    elif np.any(er1):
                        cand_y, cand_x = np.where(er1)
                    else:
                        cand_y, cand_x = np.where(m_u8 > 0)
                    p = random.randrange(len(cand_y))
                    ch01 = _inject_hotspot_pattern(ch01, float(cand_y[p]), float(cand_x[p]), g_m, self.stamp_bank, self.amp_range)

            elif mode == "col_bleed":
                y_val = 0.0
                if np.any(m_u8):
                    outer = (cv2.dilate(m_u8, K21) > 0) & (cv2.dilate(m_u8, K3) == 0)
                    cand_y, cand_x = np.where(outer)
                    if len(cand_y) > 0:
                        p = random.randrange(len(cand_y))
                        ch01 = _inject_hotspot_pattern(ch01, float(cand_y[p]), float(cand_x[p]), g_m, self.stamp_bank, self.amp_range)

            else:
                y_val = 0.0
                if random.random() < 0.35:
                    ch01 = ch01 * random.uniform(0.90, 1.12)

        ch01 = np.clip(ch01, -4.0, 12.0) / 3.0
        x = np.concatenate([ch01, m_f[:, :, None]], axis=-1).transpose(2, 0, 1).astype(np.float32)
        return torch.from_numpy(x), y_val, c_val


def _sample_epoch_items(
    rng: random.Random,
    np_rng: np.random.RandomState,
    tr_idx: np.ndarray,
    real_probs: np.ndarray,
    clean_col_pool: np.ndarray,
    w_clean: np.ndarray,
    samples_per_epoch: int,
    real_frac: float = 0.68,
) -> list[tuple[str, int]]:
    n_real = int(round(real_frac * samples_per_epoch))
    n_col = samples_per_epoch - n_real
    n_col_pos = int(round(n_col * 0.36))
    n_col_bld = int(round(n_col * 0.24))
    n_col_cln = n_col - n_col_pos - n_col_bld

    pick_real = np_rng.choice(tr_idx, size=n_real, replace=True, p=real_probs)
    pick_pos = np_rng.choice(clean_col_pool, size=n_col_pos, replace=True)
    pick_bld = np_rng.choice(clean_col_pool, size=n_col_bld, replace=True)
    pick_cln = np_rng.choice(clean_col_pool, size=n_col_cln, replace=True, p=w_clean)

    items = (
        [("real", int(i)) for i in pick_real]
        + [("col_pos", int(i)) for i in pick_pos]
        + [("col_bleed", int(i)) for i in pick_bld]
        + [("col_clean", int(i)) for i in pick_cln]
    )
    rng.shuffle(items)
    return items


def train_v10_model(
    tag: str,
    backbone_name: str,
    input_224: bool,
    ckpt_prefix: str,
    epochs: int,
    samples_per_epoch: int,
    lr_backbone: float,
    lr_head: float,
    weight_decay: float,
    batch_size: int,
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
    clean_col_pool: np.ndarray,
    w_clean: np.ndarray,
    stamp_bank: np.ndarray,
    y_val: np.ndarray,
    val_fold_logo: np.ndarray,
    col_idx: np.ndarray,
    g_med_col: np.ndarray,
    g_med_te: np.ndarray,
    te_slices: dict[str, tuple[int, int]],
    strict_tracks: list[list[int]],
    wide_tracks: list[list[int]],
    device: str,
    refresh: bool,
    warm_start_prefix: str | None = None,
    real_frac: float = 0.68,
    amp_range: tuple[float, float] = (3.8, 10.5),
) -> dict[str, Any]:
    t0 = time.time()
    oof_z = np.zeros(len(y), dtype=np.float32)
    oof_z_cal = np.zeros(len(y), dtype=np.float32)
    oof_c = np.zeros((len(y), len(gc.IR_CAUSES)), dtype=np.float32)
    te_z = np.zeros(len(tensors_te), dtype=np.float32)
    te_z_cal = np.zeros(len(tensors_te), dtype=np.float32)
    te_c = np.zeros((len(tensors_te), len(gc.IR_CAUSES)), dtype=np.float32)
    val_z = np.zeros(len(val_tens), dtype=np.float32)

    for fold in range(4):
        ckpt_path = ART10 / f"{ckpt_prefix}_fold{fold}.pt"
        tr_idx = np.flatnonzero(fold_logo != fold)
        va_idx = np.flatnonzero(fold_logo == fold)

        va_ds = v8tm.V8Ctx135Dataset(tensors_tr, y, cause_local, va_idx, augment=False)
        va_loader = DataLoader(va_ds, batch_size=96, num_workers=0, pin_memory=(device == "cuda"))

        if ckpt_path.exists() and not refresh:
            gc.log(f"[{tag}] Reusing {ckpt_path.name}")
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            net = V10Ctx135Net(ck.get("backbone", backbone_name), input_224=ck.get("input_224", input_224), pretrained=False).to(device)
            net.load_state_dict({k: v.float() for k, v in ck["state"].items()})
        else:
            v6st.seed_all(seed_base + fold * 71)
            raw_w = v4cnn.build_group_balanced_weights(tr_idx, y, grp, hard_neg_all)
            real_probs = raw_w / raw_w.sum()

            if warm_start_prefix is not None:
                ws_path = ART8 / f"{warm_start_prefix}_fold{fold}.pt"
                net = V10Ctx135Net(backbone_name, input_224=input_224, pretrained=False).to(device)
                ck_ws = torch.load(ws_path, map_location="cpu", weights_only=False)
                net.load_state_dict({k: v.float() for k, v in ck_ws["state"].items()}, strict=True)
                gc.log(f"[{tag} F{fold}] Warm-started from {ws_path.name}")
            else:
                net = V10Ctx135Net(backbone_name, input_224=input_224, pretrained=True).to(device)

            opt = torch.optim.AdamW(
                [
                    {"params": net.backbone.parameters(), "lr": lr_backbone},
                    {"params": list(net.binary.parameters()) + list(net.cause.parameters()), "lr": lr_head},
                ],
                weight_decay=weight_decay,
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=4e-6)
            scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
            best_ap, best_state, best_ep = -1.0, None, 0
            t_f = time.time()

            # Check initial baseline validation AP if warm-started
            if warm_start_prefix is not None:
                init_z, _ = v8tm.infer_ctx135_loader(net, va_loader, device)
                init_ap = float(average_precision_score(y[va_idx], init_z))
                gc.log(f"[{tag} F{fold}] ep=0/{epochs} init_val_AP={init_ap:.4f}")

            for ep in range(epochs):
                ep_items = _sample_epoch_items(
                    random.Random(seed_base + fold * 313 + ep),
                    np.random.RandomState(seed_base + fold * 313 + ep),
                    tr_idx, real_probs, clean_col_pool, w_clean, samples_per_epoch, real_frac=real_frac,
                )
                ep_ds = V10EpochDataset(
                    ep_items, tensors_tr, tensors_te, y, cause_local, g_med_te, stamp_bank, amp_range=amp_range, augment=True,
                )
                tr_loader = DataLoader(ep_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=(device == "cuda"), drop_last=True)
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
                            loss = loss + 0.25 * F.cross_entropy(c_log[vc], cb[vc], label_smoothing=0.03)

                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    scaler.step(opt)
                    scaler.update()
                    ep_loss += float(loss.detach())

                sched.step()
                va_z, _ = v8tm.infer_ctx135_loader(net, va_loader, device)
                if not np.all(np.isfinite(va_z)):
                    raise RuntimeError(f"Non-finite validation logits detected at ep {ep+1}!")
                ap = float(average_precision_score(y[va_idx], va_z))
                pos_gs = [g for g in ("G01", "G02", "G03", "G04") if np.any(grp[va_idx] == g)]
                pg_str = " ".join(f"{g}={average_precision_score(y[va_idx][grp[va_idx]==g], va_z[grp[va_idx]==g]):.4f}" for g in pos_gs)
                gc.log(f"[{tag} F{fold}] ep={ep+1}/{epochs} loss={ep_loss/len(tr_loader):.4f} val_AP={ap:.4f} ({pg_str})")
                if ap > best_ap:
                    best_ap, best_ep = ap, ep + 1
                    best_state = {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for k, v in net.state_dict().items()}

            assert best_state is not None
            net.load_state_dict({k: v.float() for k, v in best_state.items()})
            tmp = ckpt_path.with_suffix(".tmp")
            torch.save({"state": best_state, "best_ap": best_ap, "best_ep": best_ep, "fold": fold, "backbone": backbone_name, "input_224": input_224}, tmp)
            os.replace(tmp, ckpt_path)
            gc.log(f"[{tag} F{fold}] Saved {ckpt_path.name} (best_ep={best_ep}, val_AP={best_ap:.4f}, {time.time()-t_f:.1f}s)")

        tr_neg_idx = tr_idx[y[tr_idx] < 0.5]
        rng_c = np.random.RandomState(seed_base + fold)
        cal_idx = rng_c.choice(tr_neg_idx, size=min(4000, len(tr_neg_idx)), replace=False)
        cal_ds = v8tm.V8Ctx135Dataset(tensors_tr, y, cause_local, cal_idx, augment=False)
        cal_loader = DataLoader(cal_ds, batch_size=96, num_workers=0, pin_memory=(device == "cuda"))
        z_tr_neg, _ = v8tm.infer_ctx135_loader(net, cal_loader, device)
        q50 = float(np.median(z_tr_neg))
        q99 = float(np.percentile(z_tr_neg, 99.0))
        scale = max(q99 - q50, 0.5)

        fz, fc = v8tm.infer_ctx135_loader(net, va_loader, device)
        oof_z[va_idx] = fz
        oof_z_cal[va_idx] = (fz - q50) / scale
        oof_c[va_idx] = fc

        tz, tc = v8tm.infer_ctx135_array(net, tensors_te, device, batch_size=128)
        te_z += tz / 4.0
        te_z_cal += ((tz - q50) / scale) / 4.0
        te_c += tc / 4.0

        vm = np.flatnonzero(val_fold_logo == fold)
        if len(vm) > 0:
            vz, _ = v8tm.infer_ctx135_array(net, val_tens[vm], device, batch_size=128)
            val_z[vm] = vz

        gc.log(f"[{tag} F{fold}] cal q50={q50:.2f}, q99={q99:.2f}, sc={scale:.2f} | fold_AP={average_precision_score(y[va_idx], fz):.4f}")
        del net
        torch.cuda.empty_cache()

    val_z_cal = v6st._calibrate_val_per_fold(val_z, y_val, val_fold_logo)
    logo_ap = float(average_precision_score(y, oof_z_cal))
    per_group_ap = {g: round(float(average_precision_score(y[grp == g], oof_z_cal[grp == g])), 4) for g in ("G01", "G02", "G03", "G04")}
    f1, pr, rc, ib_ap = v6st._best_f1(y_val, val_z_cal)
    ib_raw_ap = float(average_precision_score(y_val, val_z))

    adj_neg_z = oof_z_cal[adj_to_pos & (y == 0)]
    pos_z = oof_z_cal[y == 1]
    col_z = te_z[col_idx]
    col_c = te_c[col_idx]
    cdiag = v8tm._compute_color_diagnostics(col_z, col_idx, g_med_col, len(tensors_te), strict_tracks, wide_tracks)

    gc.log(f"\n[{tag}] STRICT 4-FOLD CLEAN LOGO AP = {logo_ap:.4f} | per_group = {per_group_ap}")
    gc.log(
        f"[{tag}] adj_to_pos_neg(n={len(adj_neg_z)}) mean={adj_neg_z.mean():.2f} p95={np.percentile(adj_neg_z, 95):.2f} "
        f"| POS mean={pos_z.mean():.2f} p10={np.percentile(pos_z, 10):.2f} p50={np.median(pos_z):.2f}"
    )
    gc.log(
        f"[{tag}] SynVal rawAP={ib_raw_ap:.4f} calAP={ib_ap:.4f} bestF1={f1:.4f} | "
        f"Test_COL q50={np.median(col_z):.2f} q92={np.percentile(col_z,92):.2f} | "
        f"trk_corr={cdiag['trk_corr']:.4f}, Top1200_agree={cdiag['strict_trk_agree']:.4f}, g_bins%={cdiag['g_dens_top1200']}"
    )

    s228, _ = te_slices["test/IR/image/test_228.jpg"]
    d228 = {j: round(float(te_z[s228 + j]), 2) for j in (11, 77, 23, 30, 43, 66, 34, 26, 59)}
    gc.log(f"[{tag}] test_228 raw logits: {d228}")
    gc.log(f"[{tag}] Completed in {time.time()-t0:.1f}s\n")

    return {
        "oof_z": oof_z, "oof_z_cal": oof_z_cal, "oof_cause": oof_c,
        "te_z": te_z, "te_z_cal": te_z_cal, "te_cause": te_c,
        "val_z": val_z, "val_z_cal": val_z_cal,
        "col_z": col_z, "col_c": col_c,
        "logo_ap": logo_ap, "per_group_ap": per_group_ap,
        "ironbow_raw_ap": ib_raw_ap, "ironbow_val_ap": ib_ap, "ironbow_val_f1": f1,
        "col_diag": cdiag,
    }


def main(refresh_ft: bool = False) -> dict[str, Any]:
    out_path = ART10 / "v10_model_preds.pkl"
    if out_path.exists() and not refresh_ft:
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
    with (ART7 / "v7_model_preds.pkl").open("rb") as f:
        v7p = pickle.load(f)
    with (ART8 / "v8_model_preds.pkl").open("rb") as f:
        v8p = pickle.load(f)
    with (ART8 / "v8_ctx135_meta.pkl").open("rb") as f:
        meta8 = pickle.load(f)

    tensors_tr = np.load(ART8 / "v8_ctx135_tr.npy", mmap_mode="r")
    tensors_te = np.load(ART8 / "v8_ctx135_te.npy", mmap_mode="r")
    val_tens = np.load(ART8 / "v8_ctx135_val.npy", mmap_mode="r")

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

    y_val = meta8["y_val"].astype(np.int32)
    val_fold_logo = np.array([LOGO_FOLD[str(g)] for g in meta8["groups_val"]], dtype=np.int32)
    col_idx = meta8["col_idx"]
    g_med_te = meta8["te_diag"]["g_med"]
    g_med_col = g_med_te[col_idx]
    g_ir = graphs["IR"]

    clean_pool_68, w_clean_68, stamp_bank = build_color_banks(
        tensors_te, col_idx, v8p, v7p, meta8, g_ir["te_tracks_strict"], g_ir["te_tracks_wide"], pct_thr=68.0,
    )
    clean_pool_55, w_clean_55, _ = build_color_banks(
        tensors_te, col_idx, v8p, v7p, meta8, g_ir["te_tracks_strict"], g_ir["te_tracks_wide"], pct_thr=55.0,
    )

    gc.log("=== Model 1: Reuse Proven V10-DA-Ctx135-ConvNeXt-Tiny (v10_da_cnx_fold{0..3}.pt) ===")
    m_cnx = train_v10_model(
        tag="V10-DA-Cnx",
        backbone_name="convnext_tiny.in12k_ft_in1k",
        input_224=False,
        ckpt_prefix="v10_da_cnx",
        epochs=10,
        samples_per_epoch=4800,
        lr_backbone=1.2e-4,
        lr_head=6.0e-4,
        weight_decay=1e-4,
        batch_size=64,
        seed_base=20261301,
        tensors_tr=tensors_tr, tensors_te=tensors_te, val_tens=val_tens,
        y=y, cause_local=cause_local, grp=grp, fold_logo=fold_logo,
        hard_neg_all=hard_neg_all, adj_to_pos=adj_to_pos,
        clean_col_pool=clean_pool_68, w_clean=w_clean_68, stamp_bank=stamp_bank,
        y_val=y_val, val_fold_logo=val_fold_logo,
        col_idx=col_idx, g_med_col=g_med_col, g_med_te=g_med_te,
        te_slices=pack_ir["te_slices"],
        strict_tracks=g_ir["te_tracks_strict"], wide_tracks=g_ir["te_tracks_wide"],
        device=device, refresh=False,
        warm_start_prefix=None, real_frac=0.55, amp_range=(2.2, 9.0),
    )

    gc.log("=== Model 2: Fast Warm-Started V10-DA-Ctx135-FT (from V8-Ctx135 checkpoints, 5 epochs) ===")
    m_ft = train_v10_model(
        tag="V10-DA-Cnx-FT",
        backbone_name="convnext_tiny.in12k_ft_in1k",
        input_224=False,
        ckpt_prefix="v10_da_cnx_ft",
        epochs=5,
        samples_per_epoch=4000,
        lr_backbone=4.0e-5,
        lr_head=2.0e-4,
        weight_decay=1e-4,
        batch_size=64,
        seed_base=20261409,
        tensors_tr=tensors_tr, tensors_te=tensors_te, val_tens=val_tens,
        y=y, cause_local=cause_local, grp=grp, fold_logo=fold_logo,
        hard_neg_all=hard_neg_all, adj_to_pos=adj_to_pos,
        clean_col_pool=clean_pool_55, w_clean=w_clean_55, stamp_bank=stamp_bank,
        y_val=y_val, val_fold_logo=val_fold_logo,
        col_idx=col_idx, g_med_col=g_med_col, g_med_te=g_med_te,
        te_slices=pack_ir["te_slices"],
        strict_tracks=g_ir["te_tracks_strict"], wide_tracks=g_ir["te_tracks_wide"],
        device=device, refresh=refresh_ft,
        warm_start_prefix="v8_ctx135_cnx", real_frac=0.68, amp_range=(3.8, 10.5),
    )

    out = {
        "v10_da_cnx": m_cnx,
        "v10_da_cnx_ft": m_ft,
        "clean_pool_68": clean_pool_68,
        "clean_pool_55": clean_pool_55,
        "stamp_bank_count": len(stamp_bank),
    }
    tmp = out_path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, out_path)
    gc.log(f"V10 Step 1 finished cleanly in {time.time()-t0:.1f}s -> {out_path}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh-ft", action="store_true")
    args = parser.parse_args()
    main(refresh_ft=args.refresh_ft)
