"""V5 Step 1: Full-Frame 512x640 ConvNeXt-Tiny FPN with Ironbow Vignetting & Multi-Hotspot Copy-Paste Augmentation."""
from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCH_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache", "torch"))

import argparse
import collections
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

SEED = 20261125
FH, FW = 512, 640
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


def imread_u(path: str) -> np.ndarray:
    im = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(f"Missing image: {path}")
    return im


def build_palette_cube(pal: np.ndarray) -> np.ndarray:
    g = np.arange(32, dtype=np.float32) * 8.0 + 4.0
    B, G, R = np.meshgrid(g, g, g, indexing="ij")
    cols = np.stack([B, G, R], axis=-1).reshape(-1, 3)
    idx = np.empty(len(cols), dtype=np.uint8)
    for s in range(0, len(cols), 4096):
        d = ((cols[s : s + 4096, None, :] - pal[None]) ** 2).sum(-1)
        idx[s : s + 4096] = d.argmin(1)
    cube = idx.reshape(32, 32, 32)
    cube[0, 0, 0] = 0
    cube[31, 31, 31] = 255
    return cube


def unwrap_frame_t_and_fg(im: np.ndarray, is_color: bool, cube: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if is_color:
        t = cube[im[:, :, 0] >> 3, im[:, :, 1] >> 3, im[:, :, 2] >> 3]
    else:
        t = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    fg = (im.max(2) > 12).astype(np.uint8)
    if t.shape != (FH, FW):
        t = cv2.resize(t, (FW, FH), interpolation=cv2.INTER_LINEAR)
        fg = cv2.resize(fg, (FW, FH), interpolation=cv2.INTER_NEAREST)
    return t.astype(np.uint8), fg


def build_3ch_thermal(t: np.ndarray, fg: np.ndarray) -> np.ndarray:
    """Build domain-invariant 3-channel thermal tensor (3, FH, FW) float32 scaled by 1/4."""
    t_f = t.astype(np.float32)
    fg_f = fg.astype(np.float32)
    fg_mask = fg > 0
    if int(fg_mask.sum()) < 32:
        return np.zeros((3, FH, FW), dtype=np.float32)

    vals0 = t_f[fg_mask]
    med0 = float(np.median(vals0))
    q25, q75 = np.percentile(vals0, [25.0, 75.0])
    iqr0 = max(float(q75 - q25), 8.0)
    ch0 = np.clip((t_f - med0) / iqr0, -4.0, 8.0)

    # Half-resolution sigma=17.5 matches full-resolution sigma=35 smoothly and runs 4x faster
    t_half = cv2.resize(t_f * fg_f, (FW // 2, FH // 2), interpolation=cv2.INTER_AREA)
    fg_half = cv2.resize(fg_f, (FW // 2, FH // 2), interpolation=cv2.INTER_AREA)
    num35_h = cv2.GaussianBlur(t_half, (0, 0), 17.5)
    den35_h = cv2.GaussianBlur(fg_half, (0, 0), 17.5)
    bg35 = cv2.resize(num35_h / np.maximum(den35_h, 1e-3), (FW, FH), interpolation=cv2.INTER_LINEAR)
    raw1 = t_f - bg35
    v1 = raw1[fg_mask]
    iqr1 = max(float(np.percentile(v1, 75.0) - np.percentile(v1, 25.0)), 4.0)
    ch1 = np.clip(raw1 / iqr1, -4.0, 8.0)

    num7 = cv2.GaussianBlur(t_f * fg_f, (0, 0), 7.0)
    den7 = cv2.GaussianBlur(fg_f, (0, 0), 7.0)
    raw2 = t_f - num7 / np.maximum(den7, 1e-3)
    v2 = raw2[fg_mask]
    iqr2 = max(float(np.percentile(v2, 75.0) - np.percentile(v2, 25.0)), 3.0)
    ch2 = np.clip(raw2 / iqr2, -4.0, 8.0)

    out = np.stack([ch0, ch1, ch2], axis=0).astype(np.float32) * (1.0 / 4.0)
    out[:, ~fg_mask] = 0.0
    return out


class ConvBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        groups = min(8, out_c)
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_c),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FullFrameHotspotFPN(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.encoder = timm.create_model(
            "convnext_tiny.in12k_ft_in1k",
            pretrained=pretrained,
            features_only=True,
            in_chans=3,
        )
        dims = self.encoder.feature_info.channels()  # [96, 192, 384, 768]
        dim = 128
        self.lats = nn.ModuleList([nn.Conv2d(d, dim, 1) for d in dims])
        self.smooths = nn.ModuleList([ConvBlock(dim, dim) for _ in dims])
        self.fuse = nn.Sequential(
            ConvBlock(dim * 4, dim),
            ConvBlock(dim, dim // 2),
            nn.Dropout2d(0.10),
            nn.Conv2d(dim // 2, 1, 1),
        )
        nn.init.constant_(self.fuse[-1].bias, -2.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.encoder(x)
        p5 = self.lats[3](feats[3])
        p4 = self.lats[2](feats[2]) + F.interpolate(p5, size=feats[2].shape[-2:], mode="bilinear", align_corners=False)
        p3 = self.lats[1](feats[1]) + F.interpolate(p4, size=feats[1].shape[-2:], mode="bilinear", align_corners=False)
        p2 = self.lats[0](feats[0]) + F.interpolate(p3, size=feats[0].shape[-2:], mode="bilinear", align_corners=False)

        s2 = self.smooths[0](p2)
        s3 = F.interpolate(self.smooths[1](p3), size=s2.shape[-2:], mode="bilinear", align_corners=False)
        s4 = F.interpolate(self.smooths[2](p4), size=s2.shape[-2:], mode="bilinear", align_corners=False)
        s5 = F.interpolate(self.smooths[3](p5), size=s2.shape[-2:], mode="bilinear", align_corners=False)

        logits_s4 = self.fuse(torch.cat([s2, s3, s4, s5], dim=1))
        return F.interpolate(logits_s4, size=x.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)


def apply_synthetic_ironbow(t_f: np.ndarray, fg_mask: np.ndarray, rng: random.Random | np.random.Generator, deterministic: bool = False) -> np.ndarray:
    """Apply smooth 2D linear+radial vignetting + shift + 255 clipping to mimic Ironbow domain shift."""
    yy, xx = np.mgrid[0:FH, 0:FW].astype(np.float32)
    xn = (xx - FW * 0.5) / (FW * 0.5)
    yn = (yy - FH * 0.5) / (FH * 0.5)
    if deterministic:
        cx, cy = 0.15, -0.10
        gx, gy, gr = 28.0, -22.0, -35.0
        target_med = 202.0
    else:
        cx = rng.uniform(-0.5, 0.5)
        cy = rng.uniform(-0.5, 0.5)
        amp = rng.uniform(25.0, 110.0)
        ang = rng.uniform(0.0, 2.0 * np.pi)
        gx = amp * 0.55 * float(np.cos(ang))
        gy = amp * 0.55 * float(np.sin(ang))
        gr = -amp * 0.45
        target_med = rng.uniform(100.0, 225.0)

    vign = gx * xn + gy * yn + gr * ((xn - cx) ** 2 + (yn - cy) ** 2)
    cur_med = float(np.median(t_f[fg_mask])) if np.any(fg_mask) else 128.0
    out = t_f + vign + (target_med - cur_med)
    out = np.clip(out, 0.0, 255.0)
    out[~fg_mask] = 0.0
    return out


class FullFrameDataset(Dataset):
    def __init__(
        self,
        frame_indices: np.ndarray,
        t_all: np.ndarray,
        fg_all: np.ndarray,
        gt_all: np.ndarray,
        neg_quads: list[list[np.ndarray]],
        pos_templates: list[np.ndarray],
        augment: bool = False,
    ):
        self.frame_indices = frame_indices
        self.t_all = t_all
        self.fg_all = fg_all
        self.gt_all = gt_all
        self.neg_quads = neg_quads
        self.pos_templates = pos_templates
        self.augment = augment

    def __len__(self) -> int:
        return len(self.frame_indices)

    def __getitem__(self, i: int):
        fi = int(self.frame_indices[i])
        t_f = self.t_all[fi].astype(np.float32, copy=True)
        fg = self.fg_all[fi].copy()
        gt = self.gt_all[fi].astype(np.float32, copy=True)

        if self.augment:
            # 1. Copy-paste multi-hotspot augmentation onto random negative panels from SAME fold
            quads = self.neg_quads[fi]
            if len(quads) >= 4 and len(self.pos_templates) > 0 and random.random() < 0.50:
                k_paste = random.randint(1, min(5, len(quads)))
                chosen_q = random.sample(quads, k_paste)
                src_rect = np.array([[0, 0], [47, 0], [47, 71], [0, 71]], dtype=np.float32)
                for q in chosen_q:
                    tmpl = random.choice(self.pos_templates)
                    if random.random() < 0.5:
                        tmpl = tmpl[:, ::-1]
                    if random.random() < 0.5:
                        tmpl = tmpl[::-1, :]
                    M = cv2.getPerspectiveTransform(src_rect, q)
                    warped = cv2.warpPerspective(tmpl, M, (FW, FH), flags=cv2.INTER_LINEAR)
                    alpha = random.uniform(0.65, 1.25)
                    t_f = np.clip(t_f + alpha * warped, 0.0, 255.0)
                    cv2.fillPoly(gt, [np.round(q).astype(np.int32)], 1.0)

            # 2. Synthetic Ironbow vignetting + clipping
            if random.random() < 0.65:
                t_f = apply_synthetic_ironbow(t_f, fg > 0, random, deterministic=False)

            # 3. Joint geometric transforms
            if random.random() < 0.5:
                t_f = t_f[:, ::-1].copy()
                fg = fg[:, ::-1].copy()
                gt = gt[:, ::-1].copy()
            if random.random() < 0.5:
                t_f = t_f[::-1, :].copy()
                fg = fg[::-1, :].copy()
                gt = gt[::-1, :].copy()
            if random.random() < 0.50:
                M = cv2.getRotationMatrix2D((FW * 0.5, FH * 0.5), random.uniform(-4.0, 4.0), random.uniform(0.94, 1.06))
                M[0, 2] += random.uniform(-0.03 * FW, 0.03 * FW)
                M[1, 2] += random.uniform(-0.03 * FH, 0.03 * FH)
                t_f = cv2.warpAffine(t_f, M, (FW, FH), flags=cv2.INTER_LINEAR, borderValue=0)
                fg = cv2.warpAffine(fg, M, (FW, FH), flags=cv2.INTER_NEAREST, borderValue=0)
                gt = cv2.warpAffine(gt, M, (FW, FH), flags=cv2.INTER_NEAREST, borderValue=0)

        x = build_3ch_thermal(t_f, fg)
        return torch.from_numpy(x), torch.from_numpy(fg.astype(np.float32)), torch.from_numpy((gt > 0.5).astype(np.float32))


def pool_polygons_from_logits(
    lmap: np.ndarray,
    polys: list[list[list[float]]],
    orig_h: int,
    orig_w: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if len(polys) == 0:
        z0 = np.empty(0, dtype=np.float32)
        return z0, z0, z0, z0
    if lmap.shape != (orig_h, orig_w):
        lmap = cv2.resize(lmap, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

    n = len(polys)
    p_mean = np.zeros(n, dtype=np.float32)
    p_top20 = np.zeros(n, dtype=np.float32)
    p_p95 = np.zeros(n, dtype=np.float32)
    for i, pts in enumerate(polys):
        arr = np.array(pts, dtype=np.int32)
        x0 = max(0, int(arr[:, 0].min()))
        y0 = max(0, int(arr[:, 1].min()))
        x1 = min(orig_w, int(arr[:, 0].max()) + 1)
        y1 = min(orig_h, int(arr[:, 1].max()) + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        pm = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        cv2.fillPoly(pm, [arr - np.array([[x0, y0]], dtype=np.int32)], 1)
        er = cv2.erode(pm, np.ones((5, 5), np.uint8), iterations=1)
        mask = er if int(er.sum()) >= 10 else pm
        vals = lmap[y0:y1, x0:x1][mask > 0]
        if vals.size == 0:
            continue
        p_mean[i] = float(vals.mean())
        k_top = max(1, int(np.ceil(0.20 * vals.size)))
        p_top20[i] = float(np.partition(vals, -k_top)[-k_top:].mean())
        p_p95[i] = float(np.percentile(vals, 95.0))
    p_z = (0.55 * p_top20 + 0.45 * p_mean).astype(np.float32)
    return p_z, p_top20, p_mean, p_p95


@torch.no_grad()
def infer_frames_and_pool(
    net: nn.Module,
    frame_indices: np.ndarray,
    t_all: np.ndarray,
    fg_all: np.ndarray,
    keys: list[str],
    slices: dict[str, tuple[int, int]],
    polys_dict: dict[str, list[list[list[float]]]],
    orig_shapes: dict[str, tuple[int, int]],
    total_panels: int,
    device: str,
    batch_size: int = 12,
    ironbow_stress: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    net.eval()
    z_out = np.zeros(total_panels, dtype=np.float32)
    top_out = np.zeros(total_panels, dtype=np.float32)
    mean_out = np.zeros(total_panels, dtype=np.float32)
    p95_out = np.zeros(total_panels, dtype=np.float32)

    for b0 in range(0, len(frame_indices), batch_size):
        bfi = frame_indices[b0 : b0 + batch_size]
        xs = []
        for fi in bfi:
            t_f = t_all[int(fi)].astype(np.float32)
            fg = fg_all[int(fi)]
            if ironbow_stress:
                t_f = apply_synthetic_ironbow(t_f, fg > 0, random, deterministic=True)
            xs.append(build_3ch_thermal(t_f, fg))
        xb = torch.from_numpy(np.stack(xs, axis=0)).to(device, non_blocking=True)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
            l0 = net(xb).float()
            l1 = torch.flip(net(torch.flip(xb, dims=[-1])).float(), dims=[-1])
            lm = 0.5 * (l0 + l1)
        lm_np = lm.cpu().numpy()
        for j, fi in enumerate(bfi):
            k = keys[int(fi)]
            s, e = slices[k]
            if e <= s:
                continue
            oh, ow = orig_shapes[k]
            pz, pt, pm, pp95 = pool_polygons_from_logits(lm_np[j], polys_dict[k], oh, ow)
            z_out[s:e] = pz
            top_out[s:e] = pt
            mean_out[s:e] = pm
            p95_out[s:e] = pp95
    return z_out, top_out, mean_out, p95_out


def main(refresh: bool = False) -> dict[str, Any]:
    out_path = ART5 / "v5_fpn_preds.pkl"
    if out_path.exists() and not refresh:
        gc.log(f"Reusing cached {out_path.name}")
        with out_path.open("rb") as f:
            return pickle.load(f)

    t0 = time.time()
    ds = gc.load_dataset_index()
    with (gc.ART_DIR / "oof_polygons_v1.pkl").open("rb") as f:
        oof_polys = pickle.load(f)
    with (gc.ART_DIR / "test_polygons_v1.pkl").open("rb") as f:
        te_polys = pickle.load(f)
    with (gc.ART_DIR / "features_IR_v1.pkl").open("rb") as f:
        pack_ir = pickle.load(f)
    with (ART4 / "v4_ir_data.pkl").open("rb") as f:
        v4d = pickle.load(f)

    pal = v4d["pal"]
    cube = build_palette_cube(pal)
    col_te = v4d["col_te"].astype(bool)

    y = pack_ir["y_anom"].astype(np.int32)
    grp = pack_ir["row_groups"]
    tr_keys = pack_ir["tr_keys"]
    te_keys = pack_ir["te_keys"]
    tr_slices = pack_ir["tr_slices"]
    te_slices = pack_ir["te_slices"]

    ir_tr_map = {fr["key"]: fr for fr in ds["train_frames"] if fr["mod"] == "IR"}
    ir_te_map = {fr["key"]: fr for fr in ds["test_frames"] if fr["mod"] == "IR"}

    # Preload Train frames (1046) and build GT masks + negative panel quads + positive excess templates
    n_tr_frames = len(tr_keys)
    tr_t = np.zeros((n_tr_frames, FH, FW), dtype=np.uint8)
    tr_fg = np.zeros((n_tr_frames, FH, FW), dtype=np.uint8)
    tr_gt = np.zeros((n_tr_frames, FH, FW), dtype=np.uint8)
    tr_fold = np.zeros(n_tr_frames, dtype=np.int32)
    tr_grp = np.empty(n_tr_frames, dtype=object)
    tr_has_pos = np.zeros(n_tr_frames, dtype=bool)
    tr_orig_shapes: dict[str, tuple[int, int]] = {}
    neg_quads: list[list[np.ndarray]] = [[] for _ in range(n_tr_frames)]
    pos_templates_by_fold: dict[int, list[np.ndarray]] = collections.defaultdict(list)
    dst_rect = np.array([[0, 0], [47, 0], [47, 71], [0, 71]], dtype=np.float32)

    gc.log(f"Preloading {n_tr_frames} Train IR frames for Full-Frame FPN...")
    for fi, k in enumerate(tr_keys):
        fr = ir_tr_map[k]
        im = imread_u(fr["image"])
        oh, ow = im.shape[:2]
        tr_orig_shapes[k] = (oh, ow)
        t_u8, fg_u8 = unwrap_frame_t_and_fg(im, False, cube)
        tr_t[fi] = t_u8
        tr_fg[fi] = fg_u8

        gname = fr["group"]
        f_id = LOGO_FOLD[gname]
        tr_fold[fi] = f_id
        tr_grp[fi] = gname

        # Paint ground-truth hotspot polygons onto (FH, FW)
        gt_mask = np.zeros((FH, FW), dtype=np.uint8)
        sx, sy = FW / float(ow), FH / float(oh)
        for obj in fr["evaluation_gt"]:
            if obj["label"] == "hotspot":
                pts = np.array(obj["points"], dtype=np.float32)
                pts[:, 0] *= sx
                pts[:, 1] *= sy
                cv2.fillPoly(gt_mask, [np.round(pts).astype(np.int32)], 1)
                tr_has_pos[fi] = True
        tr_gt[fi] = gt_mask

        s, e = tr_slices[k]
        polys = oof_polys[k]
        t_f32 = t_u8.astype(np.float32)
        for pi, pts in enumerate(polys):
            q = gc.polygon_quad(pts).astype(np.float32)
            q[:, 0] *= sx
            q[:, 1] *= sy
            if y[s + pi] == 0:
                neg_quads[fi].append(q)
            else:
                M = cv2.getPerspectiveTransform(q, dst_rect)
                crop = cv2.warpPerspective(t_f32, M, (48, 72), flags=cv2.INTER_LINEAR)
                excess = np.clip(crop - float(np.percentile(crop, 25.0)), 0.0, 140.0).astype(np.float32)
                if float(excess.max()) >= 8.0:
                    pos_templates_by_fold[f_id].append(excess)

    # Preload Test IR frames (696)
    n_te_frames = len(te_keys)
    te_t = np.zeros((n_te_frames, FH, FW), dtype=np.uint8)
    te_fg = np.zeros((n_te_frames, FH, FW), dtype=np.uint8)
    te_orig_shapes: dict[str, tuple[int, int]] = {}
    gc.log(f"Preloading {n_te_frames} Test IR frames (unwrapping 200 COLOR frames)...")
    for fi, k in enumerate(te_keys):
        fr = ir_te_map[k]
        im = imread_u(fr["image"])
        te_orig_shapes[k] = im.shape[:2]
        s, e = te_slices[k]
        is_c = bool(col_te[s:e].any()) if e > s else False
        te_t[fi], te_fg[fi] = unwrap_frame_t_and_fg(im, is_c, cube)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_tr_panels = len(y)
    n_te_panels = len(col_te)
    oof_z = np.zeros(n_tr_panels, dtype=np.float32)
    oof_z_cal = np.zeros(n_tr_panels, dtype=np.float32)
    oof_top20 = np.zeros(n_tr_panels, dtype=np.float32)
    oof_mean = np.zeros(n_tr_panels, dtype=np.float32)

    te_z = np.zeros(n_te_panels, dtype=np.float32)
    te_z_cal = np.zeros(n_te_panels, dtype=np.float32)
    te_top20 = np.zeros(n_te_panels, dtype=np.float32)
    te_mean = np.zeros(n_te_panels, dtype=np.float32)

    all_te_idx = np.arange(n_te_frames, dtype=np.int64)
    g02_ironbow_ap = 0.0

    for fold in range(4):
        ckpt_path = ART5 / f"fpn_fold{fold}.pt"
        tr_fi = np.flatnonzero(tr_fold != fold)
        va_fi = np.flatnonzero(tr_fold == fold)

        tr_panel_mask = np.zeros(n_tr_panels, dtype=bool)
        va_panel_mask = np.zeros(n_tr_panels, dtype=bool)
        for fi in tr_fi:
            s, e = tr_slices[tr_keys[int(fi)]]
            tr_panel_mask[s:e] = True
        for fi in va_fi:
            s, e = tr_slices[tr_keys[int(fi)]]
            va_panel_mask[s:e] = True

        # Strictly collect positive excess templates from training folds ONLY
        fold_tmpls: list[np.ndarray] = []
        for f_src, tlist in pos_templates_by_fold.items():
            if f_src != fold:
                fold_tmpls.extend(tlist)

        if ckpt_path.exists() and not refresh:
            gc.log(f"[V5-FPN] Reusing {ckpt_path.name}")
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            net = FullFrameHotspotFPN(pretrained=False).to(device)
            net.load_state_dict(ck["state"])
        else:
            seed_all(SEED + fold * 101)
            # Frame sampling weights: 60% positive frames (balanced across the 3 pos groups), 40% neg frames
            pos_grp_cnt = collections.Counter(str(tr_grp[fi]) for fi in tr_fi if tr_has_pos[fi])
            neg_cnt = max(int((~tr_has_pos[tr_fi]).sum()), 1)
            n_pos_grps = max(len(pos_grp_cnt), 1)
            fw = np.empty(len(tr_fi), dtype=np.float64)
            for j, fi in enumerate(tr_fi):
                if tr_has_pos[fi]:
                    fw[j] = 0.60 / (n_pos_grps * pos_grp_cnt[str(tr_grp[fi])])
                else:
                    fw[j] = 0.40 / neg_cnt

            tr_ds = FullFrameDataset(tr_fi, tr_t, tr_fg, tr_gt, neg_quads, fold_tmpls, augment=True)
            net = FullFrameHotspotFPN(pretrained=True).to(device)
            opt = torch.optim.AdamW(
                [
                    {"params": net.encoder.parameters(), "lr": 1.2e-4},
                    {"params": list(net.lats.parameters()) + list(net.smooths.parameters()) + list(net.fuse.parameters()), "lr": 6.0e-4},
                ],
                weight_decay=1e-4,
            )
            epochs = 14
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
            scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
            pos_w = torch.tensor([6.0], device=device)

            best_ap = -1.0
            best_state = None
            best_ep = 0
            t_f = time.time()

            for ep in range(epochs):
                sampler = WeightedRandomSampler(
                    torch.from_numpy(fw),
                    num_samples=540,
                    replacement=True,
                    generator=torch.Generator().manual_seed(SEED + fold * 311 + ep),
                )
                tr_loader = DataLoader(tr_ds, batch_size=6, sampler=sampler, num_workers=0, pin_memory=(device == "cuda"), drop_last=True)
                net.train()
                ep_loss = 0.0
                for xb, fgb, gtb in tr_loader:
                    xb = xb.to(device, non_blocking=True)
                    fgb = fgb.to(device, non_blocking=True)
                    gtb = gtb.to(device, non_blocking=True)
                    opt.zero_grad(set_to_none=True)

                    with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
                        logits = net(xb)
                        probs = logits.sigmoid()
                        bce = F.binary_cross_entropy_with_logits(logits, gtb, pos_weight=pos_w, reduction="none")
                        pt = torch.where(gtb > 0.5, probs, 1.0 - probs)
                        w_pix = torch.where(fgb > 0.5, 1.0, 0.05)
                        focal_bce = (bce * (1.0 - pt).pow(1.5) * w_pix).sum() / w_pix.sum().clamp_min(1.0)

                        fg_gt = gtb * fgb
                        fg_pr = probs * fgb
                        inter = (fg_pr * fg_gt).sum()
                        denom = fg_pr.sum() + fg_gt.sum() + 1.0
                        dice_loss = 1.0 - (2.0 * inter + 1.0) / denom
                        loss = 0.55 * focal_bce + 0.45 * dice_loss

                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                    scaler.step(opt)
                    scaler.update()
                    ep_loss += float(loss.detach())

                sched.step()
                va_z, _, _, _ = infer_frames_and_pool(
                    net, va_fi, tr_t, tr_fg, tr_keys, tr_slices, oof_polys, tr_orig_shapes, n_tr_panels, device, batch_size=12
                )
                ap = float(average_precision_score(y[va_panel_mask], va_z[va_panel_mask]))
                pos_gs = [g for g in ("G01", "G02", "G03", "G04") if np.any(grp[va_panel_mask] == g)]
                pg_str = " ".join(f"{g}={average_precision_score(y[va_panel_mask & (grp==g)], va_z[va_panel_mask & (grp==g)]):.4f}" for g in pos_gs)
                gc.log(f"[V5-FPN F{fold}] ep={ep+1:2d}/{epochs} loss={ep_loss/len(tr_loader):.4f} val_AP={ap:.4f} ({pg_str})")
                if ap > best_ap:
                    best_ap = ap
                    best_ep = ep + 1
                    best_state = {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for k, v in net.state_dict().items()}

            assert best_state is not None
            net.load_state_dict({k: v.float() for k, v in best_state.items()})
            tmp = ckpt_path.with_suffix(".tmp")
            torch.save({"state": best_state, "best_ap": best_ap, "best_ep": best_ep, "fold": fold}, tmp)
            os.replace(tmp, ckpt_path)
            gc.log(f"[V5-FPN F{fold}] Saved {ckpt_path.name} (best_ep={best_ep}, val_AP={best_ap:.4f}, {time.time()-t_f:.1f}s)")

        # Leak-free calibration on training-fold negatives
        tr_z_all, _, _, _ = infer_frames_and_pool(
            net, tr_fi, tr_t, tr_fg, tr_keys, tr_slices, oof_polys, tr_orig_shapes, n_tr_panels, device, batch_size=12
        )
        tr_neg_vals = tr_z_all[tr_panel_mask & (y == 0)]
        q50 = float(np.median(tr_neg_vals))
        q99 = float(np.percentile(tr_neg_vals, 99.0))
        scale = max(q99 - q50, 0.5)

        # Holdout OOF inference
        va_z, va_top, va_mean, _ = infer_frames_and_pool(
            net, va_fi, tr_t, tr_fg, tr_keys, tr_slices, oof_polys, tr_orig_shapes, n_tr_panels, device, batch_size=12
        )
        oof_z[va_panel_mask] = va_z[va_panel_mask]
        oof_z_cal[va_panel_mask] = (va_z[va_panel_mask] - q50) / scale
        oof_top20[va_panel_mask] = va_top[va_panel_mask]
        oof_mean[va_panel_mask] = va_mean[va_panel_mask]

        if fold == 2:
            st_z, _, _, _ = infer_frames_and_pool(
                net, va_fi, tr_t, tr_fg, tr_keys, tr_slices, oof_polys, tr_orig_shapes, n_tr_panels, device, batch_size=12, ironbow_stress=True
            )
            g02_m = va_panel_mask & (grp == "G02")
            clean_ap = float(average_precision_score(y[g02_m], va_z[g02_m]))
            g02_ironbow_ap = float(average_precision_score(y[g02_m], st_z[g02_m]))
            gc.log(f"[V5-FPN F2 StressTest] G02 Clean AP = {clean_ap:.4f} vs G02 Ironbow-Stressed AP = {g02_ironbow_ap:.4f}")

        # Test inference (averaged across all 4 folds)
        fz_te, ftop_te, fmean_te, _ = infer_frames_and_pool(
            net, all_te_idx, te_t, te_fg, te_keys, te_slices, te_polys, te_orig_shapes, n_te_panels, device, batch_size=12
        )
        te_z += fz_te / 4.0
        te_z_cal += ((fz_te - q50) / scale) / 4.0
        te_top20 += ftop_te / 4.0
        te_mean += fmean_te / 4.0
        gc.log(f"[V5-FPN F{fold}] cal: q50={q50:.2f}, q99={q99:.2f}, scale={scale:.2f} | fold_AP={average_precision_score(y[va_panel_mask], va_z[va_panel_mask]):.4f}")

        del net
        torch.cuda.empty_cache()

    logo_ap = float(average_precision_score(y, oof_z_cal))
    per_group_ap = {g: round(float(average_precision_score(y[grp == g], oof_z_cal[grp == g])), 4) for g in ("G01", "G02", "G03", "G04")}
    gc.log(f"\n[V5-FPN] STRICT 4-FOLD LOGO AP (cal) = {logo_ap:.4f} | per_group = {per_group_ap} | G02_Ironbow_AP = {g02_ironbow_ap:.4f}")

    res = {
        "oof_z": oof_z,
        "oof_z_cal": oof_z_cal,
        "oof_top20": oof_top20,
        "oof_mean": oof_mean,
        "te_z": te_z,
        "te_z_cal": te_z_cal,
        "te_top20": te_top20,
        "te_mean": te_mean,
        "logo_ap": logo_ap,
        "per_group_ap": per_group_ap,
        "g02_ironbow_ap": g02_ironbow_ap,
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
    args = parser.parse_args()
    main(refresh=args.refresh)
