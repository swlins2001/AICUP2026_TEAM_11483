"""V11 Step 2: 4-Fold Strict LOGO Full-Frame 512x640 Dual-Head 2D Hotspot Detectors (ResNet34-UNet & ConvNeXt-Tiny-UNet)."""
from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCH_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache", "torch"))
os.environ.setdefault("YOLO_CONFIG_DIR", r"D:\太陽能板\程式\Gemini\.cache\yolo")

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
V11_DIR = Path(__file__).resolve().parent
for _p in (str(CODE_DIR), str(V11_DIR), str(CODE_DIR / "v7_hotspot")):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

import gemini_common as gc
import v7_build_tarc as v7bt
import v11_build_fullframe_data as v11d

ART11 = CODE_DIR / "artifacts_v11"
SCRATCH_DIR = (Path(__file__).resolve().parents[3] / "產出" / "gemini" / "audit_scratch")
SEED = 20261127
H_IR, W_IR = v11d.H_IR, v11d.W_IR
K3 = v11d.K3
K5 = v11d.K5
K15 = np.ones((15, 15), dtype=np.uint8)
SRC_TPL = v11d.DST_TPL  # (4, 2) for 128x80


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_4ch_fast_train(T_rep: np.ndarray, precomp: dict[str, Any]) -> np.ndarray:
    """Fast 0.5x GaussianBlur variant of build_4ch_fullframe for online training augmentation."""
    H, W = precomp["H"], precomp["W"]
    fg = precomp["fg"]
    fg_f = precomp["fg_f"]
    T_f = T_rep.astype(np.float32)

    fg_vals = T_f[fg]
    if fg_vals.size >= 16:
        q25, fg_med, q75 = np.quantile(fg_vals, [0.25, 0.50, 0.75])
        fg_iqr = max(float(q75 - q25) / 1.35, 10.0)
    else:
        fg_med, fg_iqr = float(T_f.mean()), 15.0

    ch0 = np.clip((T_f - fg_med) / fg_iqr, -4.0, 10.0) * fg_f
    num_sm = cv2.GaussianBlur(cv2.resize(T_f * fg_f, (W // 2, H // 2), interpolation=cv2.INTER_AREA), (0, 0), 17.5)
    den_sm = np.maximum(cv2.GaussianBlur(cv2.resize(fg_f, (W // 2, H // 2), interpolation=cv2.INTER_AREA), (0, 0), 17.5), 1e-4)
    bg_35 = cv2.resize(num_sm / den_sm, (W, H), interpolation=cv2.INTER_LINEAR)
    ch1 = np.clip((T_f - bg_35) / fg_iqr, -5.0, 10.0) * fg_f

    ch2 = np.zeros((H, W), dtype=np.float32)
    iqrs_loc = []
    cache = []
    for pe in precomp["polys"]:
        y0, y1, x0, x1 = pe["bbox"]
        vals = T_f[y0:y1, x0:x1][pe["m"]]
        pl = v11d._fit_trimmed_plane_fast(vals, pe["design"])
        dt = vals - pl
        if vals.size >= 12:
            lq1, lq3 = np.quantile(dt, [0.25, 0.75])
            iqrs_loc.append(float(lq3 - lq1))
        cache.append((pe, dt))
    loc_sig = max(float(np.median(iqrs_loc)) / 1.35 if iqrs_loc else fg_iqr, 8.0)
    for pe, dt in cache:
        y0, y1, x0, x1 = pe["bbox"]
        ch2[y0:y1, x0:x1][pe["m"]] = np.clip(dt / loc_sig, -4.0, 10.0)

    out = np.empty((4, H, W), dtype=np.float32)
    out[0] = ch0 * 0.25
    out[1] = ch1 * 0.25
    out[2] = ch2 * 0.25
    out[3] = precomp["ch3_seam"]
    return out


class ConvGN(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
            nn.GroupNorm(8, c_out),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.GroupNorm(8, c_out),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResNet34FF2DUNet(nn.Module):
    """4-ch Full-Frame 512x640 Dual-Head ResNet34-UNet ([panel_logit, core_logit])."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.enc = timm.create_model("resnet34.a1_in1k", pretrained=pretrained, in_chans=4, features_only=True)
        # Channels: [64(s2), 64(s4), 128(s8), 256(s16), 512(s32)]
        self.dec4 = ConvGN(512 + 256, 256)
        self.dec3 = ConvGN(256 + 128, 128)
        self.dec2 = ConvGN(128 + 64, 64)
        self.dec1 = ConvGN(64 + 64, 64)
        self.head = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f0, f1, f2, f3, f4 = self.enc(x)
        d4 = self.dec4(torch.cat([F.interpolate(f4, size=f3.shape[-2:], mode="bilinear", align_corners=False), f3], dim=1))
        d3 = self.dec3(torch.cat([F.interpolate(d4, size=f2.shape[-2:], mode="bilinear", align_corners=False), f2], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=f1.shape[-2:], mode="bilinear", align_corners=False), f1], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=f0.shape[-2:], mode="bilinear", align_corners=False), f0], dim=1))
        up = F.interpolate(d1, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(up)


class ConvNeXtFF2DUNet(nn.Module):
    """4-ch Full-Frame 512x640 Dual-Head ConvNeXt-Tiny-UNet with crisp stride-2 stem skip."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.enc = timm.create_model("convnext_tiny.in12k_ft_in1k", pretrained=pretrained, in_chans=4, features_only=True)
        # Channels: [96(s4), 192(s8), 384(s16), 768(s32)]
        self.stem_s2 = nn.Sequential(
            nn.Conv2d(4, 32, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
        )
        self.dec3 = ConvGN(768 + 384, 256)
        self.dec2 = ConvGN(256 + 192, 128)
        self.dec1 = ConvGN(128 + 96, 64)
        self.dec0 = ConvGN(64 + 32, 48)
        self.head = nn.Sequential(
            nn.Conv2d(48, 32, 3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s2 = self.stem_s2(x)
        f1, f2, f3, f4 = self.enc(x)
        d3 = self.dec3(torch.cat([F.interpolate(f4, size=f3.shape[-2:], mode="bilinear", align_corners=False), f3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=f2.shape[-2:], mode="bilinear", align_corners=False), f2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=f1.shape[-2:], mode="bilinear", align_corners=False), f1], dim=1))
        d0 = self.dec0(torch.cat([F.interpolate(d1, size=s2.shape[-2:], mode="bilinear", align_corners=False), s2], dim=1))
        up = F.interpolate(d0, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(up)


def build_model(arch: str, pretrained: bool = True) -> nn.Module:
    if arch == "resnet34":
        return ResNet34FF2DUNet(pretrained=pretrained)
    if arch == "convnext":
        return ConvNeXtFF2DUNet(pretrained=pretrained)
    raise ValueError(f"Unknown arch: {arch}")


class FF2DTrainDataset(Dataset):
    """Physically faithful online 512x640 full-frame domain randomization with strict-LOGO real-GT copy-paste."""

    def __init__(
        self,
        tr_t_rep: np.ndarray,
        tr_targets: np.ndarray,
        tr_precomp: list[dict[str, Any]],
        tr_folds: list[int],
        tr_groups: list[str],
        real_gt_bank: list[dict[str, Any]],
        t_tbl: np.ndarray,
        pal_bgr: np.ndarray,
        val_fold: int,
        samples_per_epoch: int = 480,
        seed: int = SEED,
    ):
        self.tr_t_rep = tr_t_rep
        self.tr_targets = tr_targets
        self.tr_precomp = tr_precomp
        self.t_tbl = t_tbl
        self.pal_bgr = pal_bgr
        self.val_fold = val_fold
        self.rng = np.random.default_rng(seed)

        # Filter strict-LOGO Real-GT templates (zero leakage from val_fold, strong peak >= 40 only!)
        self.bank = [tpl for tpl in real_gt_bank if tpl["fold_logo"] != val_fold and tpl["peak_dT"] >= 40.0]
        if not self.bank:
            self.bank = [tpl for tpl in real_gt_bank if tpl["fold_logo"] != val_fold]
        assert len(self.bank) > 0, f"Empty GT bank for fold {val_fold}"

        # Balanced frame sampling pool for fold != val_fold
        tr_idx = [i for i, f in enumerate(tr_folds) if f != val_fold and tr_precomp[i]["n_polys"] > 0]
        weights = np.zeros(len(tr_idx), dtype=np.float64)
        for ii, fi in enumerate(tr_idx):
            g = tr_groups[fi]
            has_pos = int(tr_targets[fi, 0].max()) > 0
            n_p = tr_precomp[fi]["n_polys"]
            if g in ("G06", "G09", "G12"):
                weights[ii] = 4.5  # precious wide arrays!
            elif g == "G03":
                weights[ii] = 3.0 if has_pos else 1.5
            elif g == "G02":
                weights[ii] = 1.6 if has_pos else 1.0
            elif has_pos:
                weights[ii] = 1.4
            elif n_p >= 12:
                weights[ii] = 1.2
            else:
                weights[ii] = 0.45
        weights /= weights.sum()
        self.tr_idx = np.array(tr_idx, dtype=np.int32)
        self.weights = weights
        self.samples_per_epoch = samples_per_epoch
        self.epoch_indices = self.rng.choice(self.tr_idx, size=self.samples_per_epoch, replace=True, p=self.weights)

    def resample_epoch(self, epoch: int) -> None:
        self.epoch_indices = self.rng.choice(self.tr_idx, size=self.samples_per_epoch, replace=True, p=self.weights)

    def __len__(self) -> int:
        return len(self.epoch_indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        fi = int(self.epoch_indices[idx])
        pc = self.tr_precomp[fi]
        T_aug = self.tr_t_rep[fi].astype(np.float32).copy()
        pmask = self.tr_targets[fi, 0].copy()
        cmask = self.tr_targets[fi, 1].copy()
        fg = pc["fg"]
        polys = pc["polys"]
        n_p = len(polys)
        rng = self.rng

        has_orig_pos = int(pmask.max()) > 0
        p_paste = 0.25 if not has_orig_pos else 0.55

        # Recurring v6rp-style per-panel edge-strip + bottom junction-box artifact (p=0.45)
        # Painted identically on ALL panels of a frame so FF2D learns to ignore recurring jboxes!
        if rng.random() < 0.45 and n_p > 0:
            strip = np.zeros((128, 80), dtype=np.float32)
            sw = int(rng.integers(5, 9))
            strip[3:-3, :sw] = float(rng.uniform(16.0, 32.0))
            cv2.circle(strip, (40, 118), 3, float(rng.uniform(15.0, 28.0)), -1)
            for pe in polys:
                y0, y1, x0, x1 = pe["bbox"]
                box_loc = pe["box"] - np.array([x0, y0], dtype=np.float32)
                M_jb = cv2.getPerspectiveTransform(SRC_TPL, box_loc)
                bh, bw = y1 - y0, x1 - x0
                jb = cv2.warpPerspective(strip, M_jb, (bw, bh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
                m = pe["m"]
                T_aug[y0:y1, x0:x1][m] = np.clip(T_aug[y0:y1, x0:x1][m] + jb[m], 0.0, 245.0)

        # A. Strict-LOGO Real-GT Multi-Hotspot Copy-Paste
        has_r8_ring = False
        if rng.random() < p_paste and n_p > 0:
            # Find clean candidate polygons (pmask == 0 inside polygon)
            clean_pes = [
                pe for pe in polys
                if int(pmask[pe["bbox"][0]:pe["bbox"][1], pe["bbox"][2]:pe["bbox"][3]][pe["m"]].max()) == 0
            ]
            if clean_pes:
                k_max = min(10 if n_p >= 28 else 4, len(clean_pes))
                k = int(rng.integers(1, max(2, k_max + 1)))
                chosen = rng.choice(len(clean_pes), size=min(k, len(clean_pes)), replace=False)
                for ci in chosen:
                    pe = clean_pes[int(ci)]
                    tpl = self.bank[int(rng.integers(0, len(self.bank)))]
                    dT = tpl["delta_T"].astype(np.float32)
                    cT = tpl["core"].astype(np.float32)
                    if rng.random() < 0.5:
                        dT = dT[:, ::-1]
                        cT = cT[:, ::-1]
                    if rng.random() < 0.5:
                        dT = dT[::-1, :]
                        cT = cT[::-1, :]
                    amp = float(rng.uniform(0.75, 1.40))
                    M_inv = cv2.getPerspectiveTransform(SRC_TPL, pe["box"])
                    y0, y1, x0, x1 = pe["bbox"]
                    box_loc = pe["box"] - np.array([x0, y0], dtype=np.float32)
                    M_loc = cv2.getPerspectiveTransform(SRC_TPL, box_loc)
                    bh, bw = y1 - y0, x1 - x0
                    flag = cv2.INTER_AREA if (bh * bw) < (128 * 80) else cv2.INTER_LINEAR
                    w_dT = cv2.warpPerspective(dT * amp, M_loc, (bw, bh), flags=flag, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
                    w_cT = cv2.warpPerspective(cT, M_loc, (bw, bh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

                    m = pe["m"]
                    loc_t = T_aug[y0:y1, x0:x1]
                    loc_t[m] = np.clip(loc_t[m] + w_dT[m], 0.0, 270.0)
                    pmask[y0:y1, x0:x1][m] = 1
                    c_hit = m & ((w_cT > 0.35) | (w_dT >= max(0.45 * float(w_dT[m].max()), 14.0)))
                    cmask[y0:y1, x0:x1][c_hit] = 1

                    # Occasional realistic R8 over-exposed peak repair boost (>230 -> 275)
                    if rng.random() < 0.22 and float(loc_t[m].max()) >= 225.0:
                        has_r8_ring = True
                        r_hit = pe["m_ring"] & (loc_t >= 228.0)
                        if r_hit.any():
                            loc_t[r_hit] = np.maximum(loc_t[r_hit], 275.0)

        # B. Radial Ironbow Vignetting + X/Y gradient (p=0.65)
        if rng.random() < 0.65:
            cx = W_IR * 0.5 + float(rng.uniform(-110.0, 110.0))
            cy = H_IR * 0.5 + float(rng.uniform(-90.0, 90.0))
            yy, xx = np.mgrid[0:H_IR, 0:W_IR].astype(np.float32)
            r2 = ((xx - cx) / (W_IR * 0.55)) ** 2 + ((yy - cy) / (H_IR * 0.55)) ** 2
            vig = float(rng.uniform(25.0, 75.0)) * (1.0 - np.clip(r2, 0.0, 2.0))
            gx = float(rng.uniform(-22.0, 22.0)) * ((xx - W_IR * 0.5) / W_IR)
            gy = float(rng.uniform(-22.0, 22.0)) * ((yy - H_IR * 0.5) / H_IR)
            T_aug[fg] = np.where(T_aug[fg] > 256.0, T_aug[fg], np.clip(T_aug[fg] + (vig + gx + gy)[fg], 5.0, 255.0))

        # C. Cold Shadow Hard-Negative Injection (p=0.55) -> NEVER touch GT hotspots!
        if rng.random() < 0.55:
            safe_neg = (cv2.dilate(pmask, K15, iterations=1) == 0)
            sh = np.zeros((H_IR, W_IR), dtype=np.float32)
            for _ in range(int(rng.integers(1, 3))):
                # Draw corner/edge tilted block or ellipse shadow
                pts_sh = np.array([
                    [int(rng.integers(-40, W_IR + 40)), int(rng.integers(-40, H_IR + 40))]
                    for _ in range(4)
                ], dtype=np.int32)
                # Keep shadow moderate size near a quadrant
                qx = int(rng.choice([0, W_IR]))
                qy = int(rng.choice([0, H_IR]))
                cx_s = int(np.clip(qx + rng.integers(-220, 220), 0, W_IR))
                cy_s = int(np.clip(qy + rng.integers(-180, 180), 0, H_IR))
                ax1 = int(rng.integers(55, 165))
                ax2 = int(rng.integers(45, 145))
                ang = float(rng.uniform(0, 180))
                cv2.ellipse(sh, (cx_s, cy_s), (ax1, ax2), ang, 0, 360, 1.0, -1)
            sh = cv2.GaussianBlur(sh, (0, 0), float(rng.uniform(3.0, 6.5)))
            drop = float(rng.uniform(50.0, 125.0))
            sh_mask = fg & safe_neg & (sh > 0.05)
            if sh_mask.any():
                T_aug[sh_mask] = np.clip(T_aug[sh_mask] - drop * sh[sh_mask], 8.0, 255.0)

        # D. Smooth Multi-Column / Array-Row Gain Wave (p=0.45) — preserves local single-panel contrast
        if rng.random() < 0.45:
            yy_w, xx_w = np.mgrid[0:H_IR, 0:W_IR].astype(np.float32)
            freq_x = float(rng.uniform(0.010, 0.024))
            ph = float(rng.uniform(0.0, 2.0 * np.pi))
            amp_w = float(rng.uniform(12.0, 26.0))
            wave = amp_w * np.sin(freq_x * xx_w + ph + 0.3 * freq_x * yy_w)
            safe_w = fg & (T_aug <= 255.0) & (pmask == 0)
            T_aug[safe_w] = np.clip(T_aug[safe_w] + wave[safe_w], 8.0, 245.0)

        # E. Ironbow pal_bgr LUT quantization + mild RGB noise (p=0.45)
        if rng.random() < 0.45:
            ring_px = T_aug > 255.5
            u8 = np.clip(np.round(T_aug), 0, 255).astype(np.uint8)
            bgr = self.pal_bgr[u8]
            if rng.random() < 0.7:
                noise = rng.integers(-2, 3, size=bgr.shape, dtype=np.int16)
                bgr = np.clip(bgr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            bgr[~fg] = 0
            T_aug = v7bt.to_tarc_map(bgr, self.t_tbl)
            if has_r8_ring and ring_px.any():
                T_aug[ring_px] = 275.0

        # Fast 0.5x GaussianBlur Ch1 for training throughput (exact blur used on val/OOF/test)
        ch4 = build_4ch_fast_train(T_aug, pc)
        tgt = np.stack([pmask.astype(np.float32), cmask.astype(np.float32)], axis=0)

        # F. Exact equivariant geometric flip augs
        if rng.random() < 0.5:
            ch4 = ch4[:, :, ::-1].copy()
            tgt = tgt[:, :, ::-1].copy()
            fg_m = fg[:, ::-1].copy()
        else:
            fg_m = fg
        if rng.random() < 0.5:
            ch4 = ch4[:, ::-1, :].copy()
            tgt = tgt[:, ::-1, :].copy()
            fg_m = fg_m[::-1, :].copy()

        return torch.from_numpy(ch4), torch.from_numpy(tgt), torch.from_numpy(fg_m.astype(np.float32))


def compute_dual_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    fg_mask: torch.Tensor,
) -> tuple[torch.Tensor, float, float]:
    """Dual-head Weighted Focal BCE + Positive-Frame Soft Dice Loss."""
    p_log, c_log = logits[:, 0], logits[:, 1]
    p_tgt, c_tgt = targets[:, 0], targets[:, 1]

    def _head_loss(log_h: torch.Tensor, tgt_h: torch.Tensor, bg_w: float, pos_w: float, bce_ratio: float) -> torch.Tensor:
        w = torch.where(fg_mask > 0.5, torch.where(tgt_h > 0.5, pos_w, 1.0), bg_w)
        bce = F.binary_cross_entropy_with_logits(log_h, tgt_h, reduction="none")
        prob = torch.sigmoid(log_h)
        pt = torch.where(tgt_h > 0.5, prob, 1.0 - prob)
        focal = ((1.0 - pt) ** 1.5) * bce
        l_bce = (focal * w).sum() / torch.clamp(w.sum(), min=1.0)

        # Soft Dice ONLY on frames that contain actual foreground targets (pure Focal-BCE on clean negative frames!)
        p_fg = prob * fg_mask
        t_fg = tgt_h * fg_mask
        has_t = (t_fg.sum(dim=(1, 2)) > 0.5)
        if has_t.any():
            inter = (p_fg[has_t] * t_fg[has_t]).sum(dim=(1, 2))
            denom = p_fg[has_t].sum(dim=(1, 2)) + t_fg[has_t].sum(dim=(1, 2)) + 1.0
            l_dice = (1.0 - (2.0 * inter + 1.0) / denom).mean()
            return bce_ratio * l_bce + (1.0 - bce_ratio) * l_dice
        return l_bce

    lp = _head_loss(p_log, p_tgt, bg_w=0.20, pos_w=1.8, bce_ratio=0.55)
    lc = _head_loss(c_log, c_tgt, bg_w=0.10, pos_w=3.0, bce_ratio=0.65)
    return lp + 0.70 * lc, float(lp.detach()), float(lc.detach())


@torch.no_grad()
def predict_frame_4x_tta(model: nn.Module, ch4: np.ndarray, device: str = "cuda") -> tuple[np.ndarray, np.ndarray]:
    """Run 4x Flip TTA (orig, H, V, HV) on a single (4, 512, 640) tensor, returning (2, 512, 640) float32 logits."""
    x0 = torch.from_numpy(ch4).unsqueeze(0).to(device)
    x_h = torch.flip(x0, dims=[3])
    x_v = torch.flip(x0, dims=[2])
    x_hv = torch.flip(x0, dims=[2, 3])
    xb = torch.cat([x0, x_h, x_v, x_hv], dim=0)
    with torch.amp.autocast("cuda"):
        out = model(xb).float()
    o0 = out[0]
    o1 = torch.flip(out[1], dims=[2])
    o2 = torch.flip(out[2], dims=[1])
    o3 = torch.flip(out[3], dims=[1, 2])
    avg = (0.25 * (o0 + o1 + o2 + o3)).cpu().numpy()
    return avg[0], avg[1]


@torch.no_grad()
def predict_batch_single(model: nn.Module, ch4_list: list[np.ndarray], device: str = "cuda", batch_size: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Fast single-view batched inference for validation checkpoint selection."""
    n = len(ch4_list)
    p_out = np.empty((n, H_IR, W_IR), dtype=np.float32)
    c_out = np.empty((n, H_IR, W_IR), dtype=np.float32)
    for s in range(0, n, batch_size):
        xb = torch.from_numpy(np.stack(ch4_list[s : s + batch_size], axis=0)).to(device)
        with torch.amp.autocast("cuda"):
            out = model(xb).float().cpu().numpy()
        p_out[s : s + len(out)] = out[:, 0]
        c_out[s : s + len(out)] = out[:, 1]
    return p_out, c_out


def pool_poly_stats_frame(
    p_logit: np.ndarray,
    c_logit: np.ndarray,
    precomp: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Pool rich per-polygon panel & thermal core probabilities, logits + cross-seam bleed ownership ratio."""
    n = precomp["n_polys"]
    keys = (
        "p_mean", "p_p90", "p_max", "p_logit_mean", "p_logit_p90",
        "c_max", "c_p95", "c_logit_p95", "c_top16", "c_in_core", "c_out_ring", "core_ratio",
    )
    out = {k: np.zeros(n, dtype=np.float32) for k in keys}
    if n == 0:
        return out

    p_prob = (1.0 / (1.0 + np.exp(-np.clip(p_logit, -20.0, 20.0)))).astype(np.float32)
    c_prob = (1.0 / (1.0 + np.exp(-np.clip(c_logit, -20.0, 20.0)))).astype(np.float32)
    fg = precomp["fg"]
    H, W = precomp["H"], precomp["W"]

    for pe in precomp["polys"]:
        j = pe["idx"]
        y0, y1, x0, x1 = pe["bbox"]
        m = pe["m"]
        pv = p_prob[y0:y1, x0:x1][m]
        plv = p_logit[y0:y1, x0:x1][m]
        cv = c_prob[y0:y1, x0:x1][m]
        clv = c_logit[y0:y1, x0:x1][m]
        if pv.size == 0:
            continue

        out["p_mean"][j] = float(pv.mean())
        out["p_p90"][j] = float(np.percentile(pv, 90.0))
        out["p_max"][j] = float(pv.max())
        out["p_logit_mean"][j] = float(plv.mean())
        out["p_logit_p90"][j] = float(np.percentile(plv, 90.0))
        out["c_max"][j] = float(cv.max())
        out["c_p95"][j] = float(np.percentile(cv, 95.0))
        out["c_logit_p95"][j] = float(np.percentile(clv, 95.0))
        k16 = min(16, cv.size)
        out["c_top16"][j] = float(np.mean(np.sort(cv)[-k16:]))

        # Inner 0.85 core vs 1..5px exterior adjacent-panel ring
        m_in = pe["m_ring"] if min(y1 - y0, x1 - x0) >= 16 else pe["m_er"]
        c_in = float(c_prob[y0:y1, x0:x1][m_in].max()) if m_in.any() else float(cv.max())

        y0p, y1p = max(0, y0 - 6), min(H, y1 + 6)
        x0p, x1p = max(0, x0 - 6), min(W, x1 + 6)
        m_pad = np.zeros((y1p - y0p, x1p - x0p), dtype=np.uint8)
        m_pad[y0 - y0p : y1 - y0p, x0 - x0p : x1 - x0p] = m.astype(np.uint8)
        m_dil = cv2.dilate(m_pad, K5, iterations=2) > 0
        m_ext = m_dil & (m_pad == 0) & fg[y0p:y1p, x0p:x1p]
        c_out = float(c_prob[y0p:y1p, x0p:x1p][m_ext].max()) if m_ext.any() else 0.0

        out["c_in_core"][j] = c_in
        out["c_out_ring"][j] = c_out
        out["core_ratio"][j] = float((c_in + 0.02) / (c_out + 0.02))
    return out


def train_arch(arch: str, idx: dict[str, Any], tr_t_rep: np.ndarray, tr_targets: np.ndarray, synval_t_rep: np.ndarray, real_gt_bank: list[dict[str, Any]], folds_to_run: list[int]) -> None:
    epochs = 12 if arch == "resnet34" else 14
    batch_size = 8 if arch == "resnet34" else 6
    lr = 3e-4 if arch == "resnet34" else 2e-4
    wd = 1e-4 if arch == "resnet34" else 2e-4

    tr_precomp = idx["tr_precomp"]
    tr_folds = idx["tr_folds"]
    tr_groups = idx["tr_groups"]
    tr_keys = idx["tr_keys"]
    tr_slices = idx["tr_slices"]
    y_anom = idx["y_anom"]
    val_keys = idx["val_keys"]
    synval_fi = idx["synval_frame_idx"]
    t_tbl, pal_bgr = idx["t_tbl"], idx["pal_bgr"]

    gc.log(f"\n==============================================================")
    gc.log(f"[Step 2] Training {arch.upper()} (epochs={epochs}, bs={batch_size}, lr={lr:.1e})")
    gc.log(f"==============================================================")

    for fold in folds_to_run:
        seed_all(SEED + fold * 101 + (0 if arch == "resnet34" else 1000))
        t_f = time.time()
        val_fi_list = [i for i, f in enumerate(tr_folds) if f == fold and tr_precomp[i]["n_polys"] > 0]
        # Prebuild clean val 4ch frames once per fold for ultra-fast evaluation
        val_ch4_list = [v11d.build_4ch_fullframe(tr_t_rep[fi], tr_precomp[fi]) for fi in val_fi_list]
        y_val_fold = np.concatenate([y_anom[tr_slices[tr_keys[fi]][0] : tr_slices[tr_keys[fi]][1]] for fi in val_fi_list])

        # For Fold 2, evaluate ALL Fold 2 SynVal frames (G02 + G12) so G12 FPs are explicitly penalized!
        if fold == 2:
            sv_rows = [vi for vi, k in enumerate(val_keys) if tr_folds[synval_fi[vi]] == 2]
            sv_ch4_list = [v11d.build_4ch_fullframe(synval_t_rep[vi], tr_precomp[synval_fi[vi]]) for vi in sv_rows]
            y_sv_g02 = np.concatenate([y_anom[tr_slices[val_keys[vi]][0] : tr_slices[val_keys[vi]][1]] for vi in sv_rows])

        ds_tr = FF2DTrainDataset(
            tr_t_rep, tr_targets, tr_precomp, tr_folds, tr_groups,
            real_gt_bank, t_tbl, pal_bgr, val_fold=fold, samples_per_epoch=420, seed=SEED + fold * 77,
        )
        dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=False)

        model = build_model(arch, pretrained=True).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        scaler = torch.amp.GradScaler("cuda")

        ckpt_path = ART11 / f"v11_ff2d_{arch}_fold{fold}.pt"
        best_score = -1.0
        best_ap = 0.0
        best_ep = 0

        for ep in range(1, epochs + 1):
            te_ep = time.time()
            ds_tr.resample_epoch(ep)
            model.train()
            tot_l, tot_lp, tot_lc, n_steps = 0.0, 0.0, 0.0, 0
            for xb, yb, fgb in dl_tr:
                xb = xb.cuda(non_blocking=True)
                yb = yb.cuda(non_blocking=True)
                fgb = fgb.cuda(non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda"):
                    logits = model(xb)
                    loss, lp, lc = compute_dual_loss(logits, yb, fgb)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                tot_l += float(loss.detach())
                tot_lp += lp
                tot_lc += lc
                n_steps += 1
            sched.step()

            do_eval = (ep % 2 == 0) or (ep >= epochs - 4)
            msg = f"  [{arch} F{fold}] Ep {ep:02d}/{epochs} ({time.time()-te_ep:4.1f}s) L={tot_l/n_steps:.4f}(p={tot_lp/n_steps:.4f},c={tot_lc/n_steps:.4f})"
            if do_eval:
                model.eval()
                p_logs, c_logs = predict_batch_single(model, val_ch4_list, batch_size=batch_size)
                sc_list = []
                for idx_v, fi in enumerate(val_fi_list):
                    st = pool_poly_stats_frame(p_logs[idx_v], c_logs[idx_v], tr_precomp[fi])
                    sc_list.append(0.25 * st["p_mean"] + 0.35 * st["c_p95"] + 0.40 * st["c_max"])
                preds_val = np.concatenate(sc_list)
                ap_val = float(average_precision_score(y_val_fold, preds_val))
                sel_metric = ap_val

                extra = ""
                if fold == 2:
                    sp_logs, sc_logs = predict_batch_single(model, sv_ch4_list, batch_size=batch_size)
                    sv_scores = np.concatenate([
                        (lambda s_: 0.25 * s_["p_mean"] + 0.35 * s_["c_p95"] + 0.40 * s_["c_max"])(pool_poly_stats_frame(sp_logs[ii], sc_logs[ii], tr_precomp[synval_fi[vi]]))
                        for ii, vi in enumerate(sv_rows)
                    ])
                    ap_sv = float(average_precision_score(y_sv_g02, sv_scores))
                    sel_metric = 0.50 * ap_val + 0.50 * ap_sv
                    extra = f" | SynVal_F2_AP={ap_sv:.4f}"

                mark = ""
                if sel_metric > best_score:
                    best_score = sel_metric
                    best_ap = ap_val
                    best_ep = ep
                    torch.save({"model": model.state_dict(), "arch": arch, "fold": fold, "ep": ep, "ap_val": ap_val}, ckpt_path)
                    mark = " *"
                msg += f" | OOF_AP={ap_val:.4f}{extra}{mark}"
            gc.log(msg)

        del model, opt, sched, scaler, val_ch4_list
        torch.cuda.empty_cache()
        gc.log(f"  => Finished {arch} Fold {fold} in {time.time()-t_f:.1f}s | Best Ep {best_ep:02d} (OOF_AP={best_ap:.4f}) -> {ckpt_path.name}")


def run_inference(arches: list[str], idx: dict[str, Any], tr_t_rep: np.ndarray, synval_t_rep: np.ndarray, te_t_rep: np.ndarray) -> dict[str, Any]:
    """Run 4x Flip TTA OOF, SynVal (strict zero-leakage holdout), and 4-Fold Ensemble Test inference."""
    t0 = time.time()
    out_path = ART11 / "v11_ff2d_preds.pkl"
    results: dict[str, Any] = {}
    if out_path.exists():
        with out_path.open("rb") as f:
            results = pickle.load(f)

    tr_keys = idx["tr_keys"]
    te_keys = idx["te_keys"]
    tr_slices = idx["tr_slices"]
    te_slices = idx["te_slices"]
    tr_precomp = idx["tr_precomp"]
    te_precomp = idx["te_precomp"]
    tr_folds = idx["tr_folds"]
    y_anom = idx["y_anom"]
    row_groups = idx["row_groups"]
    val_keys = idx["val_keys"]
    synval_fi = idx["synval_frame_idx"]
    y_val = idx["y_val"]
    groups_val = idx["groups_val"]
    N_tr = len(y_anom)
    N_te = sum(te_slices[k][1] - te_slices[k][0] for k in te_keys)
    N_sv = len(y_val)

    stat_keys = (
        "p_mean", "p_p90", "p_max", "p_logit_mean", "p_logit_p90",
        "c_max", "c_p95", "c_logit_p95", "c_top16", "c_in_core", "c_out_ring", "core_ratio",
    )

    # Precompute SynVal slice offsets matching val_keys order
    sv_slices = {}
    cur = 0
    for k in val_keys:
        cnt = tr_slices[k][1] - tr_slices[k][0]
        sv_slices[k] = (cur, cur + cnt)
        cur += cnt
    assert cur == N_sv

    for arch in arches:
        models = {}
        for fold in range(4):
            ckpt = ART11 / f"v11_ff2d_{arch}_fold{fold}.pt"
            if not ckpt.exists():
                raise FileNotFoundError(f"Missing checkpoint {ckpt}")
            m = build_model(arch, pretrained=False).cuda().eval()
            state = torch.load(ckpt, map_location="cuda", weights_only=True)
            m.load_state_dict(state["model"])
            models[fold] = m

        gc.log(f"\n[Inference 4x TTA] Running {arch.upper()} on Train OOF (1046f), SynVal (242f), Test (696f)...")
        oof_d = {sk: np.zeros(N_tr, dtype=np.float32) for sk in stat_keys}
        sv_d = {sk: np.zeros(N_sv, dtype=np.float32) for sk in stat_keys}
        te_d = {sk: np.zeros(N_te, dtype=np.float32) for sk in stat_keys}

        # 1. Train OOF (strict holdout fold per frame)
        for fi, k in enumerate(tr_keys):
            s, e = tr_slices[k]
            if e <= s:
                continue
            f_id = int(tr_folds[fi])
            ch4 = v11d.build_4ch_fullframe(tr_t_rep[fi], tr_precomp[fi])
            plog, clog = predict_frame_4x_tta(models[f_id], ch4)
            st = pool_poly_stats_frame(plog, clog, tr_precomp[fi])
            for sk in stat_keys:
                oof_d[sk][s:e] = st[sk]

        # 2. SynVal (strict zero-leakage holdout fold per frame)
        for vi, k in enumerate(val_keys):
            fi = int(synval_fi[vi])
            s, e = sv_slices[k]
            f_id = int(tr_folds[fi])
            ch4 = v11d.build_4ch_fullframe(synval_t_rep[vi], tr_precomp[fi])
            plog, clog = predict_frame_4x_tta(models[f_id], ch4)
            st = pool_poly_stats_frame(plog, clog, tr_precomp[fi])
            for sk in stat_keys:
                sv_d[sk][s:e] = st[sk]

        # 3. Test IR (4-fold ensemble average logits BEFORE pooling for cleanest consensus!)
        for fi, k in enumerate(te_keys):
            s, e = te_slices[k]
            if e <= s:
                continue
            ch4 = v11d.build_4ch_fullframe(te_t_rep[fi], te_precomp[fi])
            pl_sum = np.zeros((H_IR, W_IR), dtype=np.float32)
            cl_sum = np.zeros((H_IR, W_IR), dtype=np.float32)
            for fold in range(4):
                pl_f, cl_f = predict_frame_4x_tta(models[fold], ch4)
                pl_sum += 0.25 * pl_f
                cl_sum += 0.25 * cl_f
            st = pool_poly_stats_frame(pl_sum, cl_sum, te_precomp[fi])
            for sk in stat_keys:
                te_d[sk][s:e] = st[sk]

        for m in models.values():
            del m
        torch.cuda.empty_cache()

        comb_oof = 0.45 * oof_d["p_mean"] + 0.55 * oof_d["c_p95"]
        comb_sv = 0.45 * sv_d["p_mean"] + 0.55 * sv_d["c_p95"]
        per_g = {g: round(float(average_precision_score(y_anom[row_groups == g], comb_oof[row_groups == g])), 4) for g in ("G01", "G02", "G03", "G04")}
        ap_all = float(average_precision_score(y_anom, comb_oof))
        ap_sv = float(average_precision_score(y_val, comb_sv))
        ap_sv_g2 = float(average_precision_score(y_val[groups_val == "G02"], comb_sv[groups_val == "G02"]))
        gc.log(
            f"  [{arch.upper()} STRICT 4-FOLD TTA] OOF_AP={ap_all:.4f} (c_p95={average_precision_score(y_anom, oof_d['c_p95']):.4f}) | groups={per_g} | "
            f"SynVal_AP={ap_sv:.4f} (G02={ap_sv_g2:.4f})"
        )

        # Verify Test COLOR Rosetta Stone correlation!
        with (ART11 / "v11_phys_diag.pkl").open("rb") as f:
            pdiag = pickle.load(f)
        te_pd = pdiag["te_diag"]
        col_mask = idx["col_te"].astype(bool)
        te_sc = (0.45 * te_d["p_mean"] + 0.55 * te_d["c_p95"])[col_mask]
        c_ha4 = float(np.corrcoef(te_sc, te_pd["hot_a4"][col_mask])[0, 1])
        c_cp95 = float(np.corrcoef(te_sc, te_pd["ch0_p95"][col_mask])[0, 1])
        c_tmax = float(np.corrcoef(te_sc, te_pd["T_max"][col_mask])[0, 1])
        c_rmax = float(np.corrcoef(te_sc, te_pd["rmax"][col_mask])[0, 1])
        n_gt50 = int((te_sc >= 0.50).sum())
        n_gt30 = int((te_sc >= 0.30).sum())
        gc.log(
            f"  [{arch.upper()} TEST COLOR ROSETTA CHECK] >=0.50: {n_gt50}, >=0.30: {n_gt30} | "
            f"corr(hot_a4)={c_ha4:+.3f}, corr(ch0_p95)={c_cp95:+.3f}, corr(T_max)={c_tmax:+.3f}, corr(rmax)={c_rmax:+.3f}"
        )

        results[arch] = {
            "oof": oof_d,
            "synval": sv_d,
            "test": te_d,
            "oof_ap": ap_all,
            "per_group_ap": per_g,
            "synval_ap": ap_sv,
            "synval_g02_ap": ap_sv_g2,
        }

    tmp = out_path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(results, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, out_path)
    gc.log(f"[Step 2 Inference DONE in {time.time()-t0:.1f}s] Saved -> {out_path}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["resnet34", "convnext", "both", "infer"], default="resnet34")
    parser.add_argument("--folds", default="0,1,2,3")
    parser.add_argument("--infer-only", action="store_true")
    args = parser.parse_args()

    with (ART11 / "v11_frame_index.pkl").open("rb") as f:
        idx = pickle.load(f)
    with (ART11 / "v11_real_gt_bank.pkl").open("rb") as f:
        real_gt_bank = pickle.load(f)
    tr_t_rep = np.load(ART11 / "tr_t_rep_512x640.npy", mmap_mode="r")
    synval_t_rep = np.load(ART11 / "synval_t_rep_512x640.npy", mmap_mode="r")
    te_t_rep = np.load(ART11 / "te_t_rep_512x640.npy", mmap_mode="r")
    tr_targets = np.load(ART11 / "tr_targets_512x640.npy", mmap_mode="r")
    folds_to_run = [int(x) for x in args.folds.split(",") if x.strip()]

    if args.model == "infer" or args.infer_only:
        arches = [a for a in ("resnet34", "convnext") if all((ART11 / f"v11_ff2d_{a}_fold{f}.pt").exists() for f in range(4))]
        run_inference(arches, idx, tr_t_rep, synval_t_rep, te_t_rep)
        return

    arches = ["resnet34", "convnext"] if args.model == "both" else [args.model]
    for arch in arches:
        train_arch(arch, idx, tr_t_rep, tr_targets, synval_t_rep, real_gt_bank, folds_to_run)
    ready_arches = [a for a in arches if all((ART11 / f"v11_ff2d_{a}_fold{f}.pt").exists() for f in range(4))]
    if ready_arches:
        run_inference(ready_arches, idx, tr_t_rep, synval_t_rep, te_t_rep)


if __name__ == "__main__":
    main()
