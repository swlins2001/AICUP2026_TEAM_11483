"""V9 Part B Step B1: High-Res 640x960 3-Fold ResNet34-UNet EO Solar Panel Segmentation."""
from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCH_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache", "torch"))

import argparse
import collections
import json
import math
import pickle
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import timm
import torch
from shapely.geometry import Polygon
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

CODE_DIR = Path(__file__).resolve().parents[1]
CHATGPT_DIR = CODE_DIR.parent / "ChatGPT"
for _p in (str(CODE_DIR), str(CHATGPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

import gemini_common as gc
import gemini_geometry as gg
import solar_v3_geometry as v3g

ART9 = CODE_DIR / "artifacts_v9"
ART9.mkdir(parents=True, exist_ok=True)
SCRATCH_DIR = (Path(__file__).resolve().parents[3] / "產出" / "gemini" / "audit_scratch")

FH_EO, FW_EO = 640, 960
CROP_SZ = 384
SEED = 20261231
IM_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IM_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resize_eo(im_bgr: np.ndarray) -> tuple[np.ndarray, float, tuple[int, int]]:
    h0, w0 = im_bgr.shape[:2]
    scale = min(FW_EO / float(w0), FH_EO / float(h0))
    w = int(round(w0 * scale))
    h = int(round(h0 * scale))
    padded = np.zeros((FH_EO, FW_EO, 3), dtype=np.uint8)
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    padded[:h, :w] = cv2.resize(im_bgr, (w, h), interpolation=interp)
    return padded, float(scale), (h, w)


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


class ResUNet34Seg(nn.Module):
    """Pretrained ResNet-34 FPN/UNet outputting [interior, full_fg] logits at input resolution."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.enc = timm.create_model("resnet34.a1_in1k", pretrained=pretrained, features_only=True)
        # Channels: [64 (s2), 64 (s4), 128 (s8), 256 (s16), 512 (s32)]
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


def prepare_eo_cache(eo_frames: list[dict[str, Any]], refresh: bool = False) -> np.ndarray:
    cache_path = ART9 / "eo_train_640x960.npy"
    ready_path = ART9 / "eo_train_640x960.ready.json"
    if not refresh and cache_path.exists() and ready_path.exists():
        arr = np.load(cache_path, mmap_mode="r")
        if len(arr) == len(eo_frames):
            gc.log(f"Reusing cached {cache_path.name}: {arr.shape}")
            return arr

    t0 = time.time()
    arr = np.lib.format.open_memmap(cache_path, mode="w+", shape=(len(eo_frames), FH_EO, FW_EO, 5), dtype=np.uint8)
    for i, m in enumerate(eo_frames):
        im = gc.read_im(m["image"])
        padded, scale, _ = resize_eo(im)
        t_full = np.zeros((FH_EO, FW_EO), dtype=np.uint8)
        polys = []
        for s in m["evaluation_gt"]:
            if s["label"] != "solar_panel":
                continue
            p = np.round(np.asarray(s["points"], dtype=np.float32) * scale).astype(np.int32)
            polys.append(p)
            cv2.fillPoly(t_full, [p], 255)
        t_int = t_full.copy()
        if polys:
            cv2.polylines(t_int, polys, True, 0, 2, cv2.LINE_8)
        arr[i, :, :, :3] = padded[:, :, ::-1]  # store RGB
        arr[i, :, :, 3] = t_int
        arr[i, :, :, 4] = t_full
        if (i + 1) % 250 == 0 or (i + 1) == len(eo_frames):
            gc.log(f"Cached EO 640x960 frames {i + 1}/{len(eo_frames)} ({time.time()-t0:.1f}s)")
    arr.flush()
    gc.save_json(ready_path, {"frames": len(eo_frames), "shape": [FH_EO, FW_EO, 5]})
    return np.load(cache_path, mmap_mode="r")


class EOSegDataset(Dataset):
    def __init__(self, arr_mmap: np.ndarray, eo_frames: list[dict[str, Any]], ids: list[int], augment: bool = False):
        self.arr = arr_mmap
        self.frames = eo_frames
        self.ids = ids
        self.augment = augment

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        fid = int(self.ids[i])
        m = self.frames[fid]
        frame = self.arr[fid]
        if self.augment:
            gt_sp = [s for s in m["evaluation_gt"] if s["label"] == "solar_panel"]
            if gt_sp and random.random() < 0.80:
                p = random.choice(gt_sp)["points"]
                center = np.mean(p, axis=0)
                im_w = max(int(m.get("width") or 1920), 1)
                im_h = max(int(m.get("height") or 1080), 1)
                scale = min(FW_EO / float(im_w), FH_EO / float(im_h))
                cx, cy = center * scale
                x0 = int(np.clip(cx - random.uniform(30, CROP_SZ - 30), 0, FW_EO - CROP_SZ))
                y0 = int(np.clip(cy - random.uniform(30, CROP_SZ - 30), 0, FH_EO - CROP_SZ))
            else:
                x0 = random.randint(0, FW_EO - CROP_SZ)
                y0 = random.randint(0, FH_EO - CROP_SZ)
            crop = np.array(frame[y0 : y0 + CROP_SZ, x0 : x0 + CROP_SZ], copy=True)
            if random.random() < 0.5:
                crop = crop[:, ::-1].copy()
            if random.random() < 0.5:
                crop = crop[::-1, :].copy()
        else:
            crop = np.array(frame, copy=True)

        rgb = crop[:, :, :3].astype(np.float32)
        fg = rgb.max(2) > 8.0
        if self.augment and random.random() < 0.80:
            rgb = np.clip(rgb * random.uniform(0.82, 1.18) + random.uniform(-12.0, 12.0), 0.0, 255.0)
        x = ((rgb / 255.0 - IM_MEAN) / IM_STD).transpose(2, 0, 1).astype(np.float32)
        t_int = (crop[:, :, 3] > 127).astype(np.float32)
        t_full = (crop[:, :, 4] > 127).astype(np.float32)
        b_wt = 1.0 + 4.0 * (fg & (t_int < 0.5)).astype(np.float32)
        y = np.stack([t_int, t_full], axis=0)
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(b_wt[None]), fid


@torch.inference_mode()
def infer_eo_maps(net: nn.Module, loader: DataLoader, device: str) -> tuple[np.ndarray, np.ndarray, list[int]]:
    net.eval()
    p0s, p1s, fids = [], [], []
    for xb, _, _, fid_b in loader:
        xt = xb.to(device, non_blocking=True)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
            z0 = net(xt).float().sigmoid()
            z1 = torch.flip(net(torch.flip(xt, dims=[-1])).float().sigmoid(), dims=[-1])
            pm = 0.5 * (z0 + z1)
        p0s.append(np.round(pm[:, 0].cpu().numpy() * 255.0).astype(np.uint8))
        p1s.append(np.round(pm[:, 1].cpu().numpy() * 255.0).astype(np.uint8))
        fids.extend(int(v) for v in fid_b.numpy())
    return np.concatenate(p0s, axis=0), np.concatenate(p1s, axis=0), fids


def extract_eo_polys_highres(
    im_eo: np.ndarray,
    p_int_u8: np.ndarray,
    p_full_u8: np.ndarray,
    ir_count: int,
    seed_thr: float = 0.50,
    full_thr: float = 0.45,
) -> list[list[list[float]]]:
    """Extract crisp EO polygons from high-res 640x960 [interior, full_fg] maps."""
    h0, w0 = im_eo.shape[:2]
    padded, scale, _ = resize_eo(im_eo)
    fg = (padded.max(2) > 7).astype(np.uint8)
    p_int = p_int_u8.astype(np.float32) / 255.0
    p_full = p_full_u8.astype(np.float32) / 255.0
    gray_f = cv2.cvtColor(padded, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # 1) Seed from interior mask; watershed inside clean full_fg domain so each panel grows right to the 2px seam!
    seeds = ((p_int > seed_thr) & (fg > 0)).astype(np.uint8)
    domain = ((p_full > full_thr) | (p_int > 0.35)) & (fg > 0)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(seeds, connectivity=8)
    min_seed_area = 16 if ir_count >= 18 else 36
    good = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= min_seed_area]
    if not good:
        return []

    markers = np.zeros((FH_EO, FW_EO), dtype=np.int32)
    markers[~domain] = 1
    for new_id, old_id in enumerate(good, start=2):
        markers[labels == old_id] = new_id
    elev = cv2.cvtColor(np.round((1.0 - p_int) * 255.0).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    ws = cv2.watershed(elev, markers)

    init_polys: list[list[list[float]]] = []
    for k_id in range(2, len(good) + 2):
        reg = ((ws == k_id) & domain).astype(np.uint8)
        if int(reg.sum()) < min_seed_area:
            continue
        cs, _ = cv2.findContours(reg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            continue
        c = max(cs, key=cv2.contourArea)
        ca = float(cv2.contourArea(c))
        if ca < min_seed_area:
            continue
        hull = cv2.convexHull(c)
        sol = ca / max(float(cv2.contourArea(hull)), 1.0)
        use_c = hull if sol >= 0.86 else c
        pts = cv2.approxPolyDP(use_c, max(0.65, 0.0025 * cv2.arcLength(use_c, True)), True).reshape(-1, 2)
        if len(pts) < 3:
            continue
        poly = Polygon(pts).buffer(0.45, join_style=2)
        if not poly.is_valid or poly.geom_type != "Polygon" or poly.area < min_seed_area:
            continue
        p_orig = np.asarray(poly.exterior.coords[:-1], dtype=np.float64) / scale
        p_orig[:, 0] = np.clip(p_orig[:, 0], 0.0, float(w0 - 1))
        p_orig[:, 1] = np.clip(p_orig[:, 1], 0.0, float(h0 - 1))
        po = gc.as_polygon(p_orig)
        if po.is_empty or po.geom_type != "Polygon" or po.area < 16.0:
            continue
        init_polys.append(np.round(p_orig, 3).tolist())

    if not init_polys:
        return []

    # 2) Sub-split any residual merged oversized blobs using high-res 640x960 valley check
    areas_orig = [gc.as_polygon(p).area for p in init_polys]
    ref_area_orig = gg._estimate_ref_area(areas_orig)
    ref_area_pad = ref_area_orig * (scale * scale)
    out_polys: list[list[list[float]]] = []
    for p, area_o in zip(init_polys, areas_orig):
        if len(init_polys) < 10 or ref_area_orig < 30.0 or area_o < 1.72 * ref_area_orig:
            out_polys.append(p)
            continue
        pts_pad = np.round(np.asarray(p, dtype=np.float32) * scale).astype(np.int32)
        x, y, bw, bh = cv2.boundingRect(pts_pad)
        rx0, ry0 = max(0, x - 2), max(0, y - 2)
        rx1, ry1 = min(FW_EO, x + bw + 2), min(FH_EO, y + bh + 2)
        if rx1 - rx0 < 6 or ry1 - ry0 < 6:
            out_polys.append(p)
            continue
        loc_mask = np.zeros((ry1 - ry0, rx1 - rx0), dtype=np.uint8)
        cv2.fillPoly(loc_mask, [pts_pad - np.array([rx0, ry0], np.int32)], 1)
        loc_mask &= fg[ry0:ry1, rx0:rx1]
        k_est = max(2, min(12, int(round(area_o / ref_area_orig))))
        sub_masks = gg._split_rect_mask(loc_mask, p_int[ry0:ry1, rx0:rx1], gray_f[ry0:ry1, rx0:rx1], k_est, ref_area_pad, require_valley=True)
        if len(sub_masks) >= 2:
            pieces = []
            for sm in sub_masks:
                pp = gg._poly_from_mask(sm, scale, w0, h0, float(rx0), float(ry0))
                if pp is not None:
                    pieces.append(pp)
            if len(pieces) >= 2:
                out_polys.extend(pieces)
                continue
        out_polys.append(p)

    # 3) Anti-shatter close-up guard identical to gemini_geometry if needed
    fg_eo = cv2.erode((im_eo.max(2) > 6).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1)
    n_fg, lbl_fg, st_fg, _ = cv2.connectedComponentsWithStats(fg_eo, connectivity=8)
    fg_areas = [float(st_fg[j, cv2.CC_STAT_AREA]) for j in range(1, n_fg) if st_fg[j, cv2.CC_STAT_AREA] >= 12000]
    if 1 <= ir_count <= 18 and len(fg_areas) >= 3 and float(np.median(fg_areas)) >= 35000.0 and len(out_polys) > (1.35 if ir_count <= 13 else 1.50) * max(ir_count, len(fg_areas)):
        prob_up = cv2.resize(p_int[: int(round(h0 * scale)), : int(round(w0 * scale))], (w0, h0), interpolation=cv2.INTER_LINEAR)
        ref_a = gg._estimate_ref_area(fg_areas)
        eo_fix = []
        for j in range(1, n_fg):
            a = float(st_fg[j, cv2.CC_STAT_AREA])
            if a < 8000:
                continue
            x, y, bw, bh = st_fg[j, cv2.CC_STAT_LEFT], st_fg[j, cv2.CC_STAT_TOP], st_fg[j, cv2.CC_STAT_WIDTH], st_fg[j, cv2.CC_STAT_HEIGHT]
            cm = (lbl_fg[y : y + bh, x : x + bw] == j).astype(np.uint8)
            k = max(1, min(12, int(round(a / max(ref_a, 1.0)))))
            sub_m = gg._split_rect_mask(cm, prob_up[y : y + bh, x : x + bw], cv2.cvtColor(im_eo, cv2.COLOR_BGR2GRAY).astype(np.float32)[y : y + bh, x : x + bw], k, ref_a, require_valley=False) if (k >= 2 and a >= 1.55 * ref_a) else [cm]
            for sm in sub_m:
                pp = gg._poly_from_mask(sm, 1.0, w0, h0, float(x), float(y))
                if pp is not None:
                    eo_fix.append(pp)
        out_polys = v3g.refine(im_eo, eo_fix, 0.02)
    else:
        out_polys = v3g.refine(im_eo, out_polys, 0.03)

    # Enforce <= 100 vertices & <= 500 objects cleanly
    clean = []
    for p in out_polys:
        po = gc.as_polygon(p)
        if po.is_empty or po.geom_type != "Polygon" or po.area < 16.0:
            continue
        if len(p) > 100:
            po = po.simplify(1.5, preserve_topology=True)
            if po.is_empty or po.geom_type != "Polygon" or po.area < 16.0:
                continue
            p = np.asarray(po.exterior.coords[:-1], dtype=np.float64).tolist()
        if 3 <= len(p) <= 100:
            clean.append(p)
    clean.sort(key=lambda p: (min(pt[1] for pt in p), min(pt[0] for pt in p)))
    return clean[:500]


def main(refresh: bool = False) -> dict[str, Any]:
    report_path = ART9 / "v9_eo_seg_report.json"
    oof_cache = ART9 / "v9_eo_oof_polys.pkl"
    test_cache = ART9 / "v9_eo_test_polys.pkl"
    if not refresh and report_path.exists() and oof_cache.exists() and test_cache.exists():
        gc.log("Reusing cached V9 EO ResNet34-UNet polygons & report")
        return json.loads(report_path.read_text(encoding="utf-8"))

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = gc.load_dataset_index()
    with (gc.ART_DIR / "oof_polygons_v1.pkl").open("rb") as f:
        v1_oof = pickle.load(f)
    with (gc.ART_DIR / "test_polygons_v1.pkl").open("rb") as f:
        v1_test = pickle.load(f)

    eo_frames = [m for m in ds["train_frames"] if m["mod"] == "EO"]
    for m in eo_frames:
        if not ("width" in m and m["width"]):
            im = gc.read_im(m["image"])
            m["height"], m["width"] = im.shape[:2]

    arr_mmap = prepare_eo_cache(eo_frames, refresh=refresh)
    n_eo = len(eo_frames)
    oof_p0 = np.zeros((n_eo, FH_EO, FW_EO), dtype=np.uint8)
    oof_p1 = np.zeros((n_eo, FH_EO, FW_EO), dtype=np.uint8)

    epochs = 12
    samples_per_epoch = 1800
    batch_size = 12

    for fold in range(3):
        ckpt_path = ART9 / f"eo_seg_r34_fold{fold}.pt"
        tr_ids = [i for i, m in enumerate(eo_frames) if gc.GROUP_TO_FOLD[m["group"]] != fold]
        va_ids = [i for i, m in enumerate(eo_frames) if gc.GROUP_TO_FOLD[m["group"]] == fold]
        va_full_loader = DataLoader(EOSegDataset(arr_mmap, eo_frames, va_ids, augment=False), batch_size=4, num_workers=0, pin_memory=(device == "cuda"))

        if ckpt_path.exists() and not refresh:
            gc.log(f"[EO Seg F{fold}] Reusing {ckpt_path.name}")
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            net = ResUNet34Seg(pretrained=False).to(device)
            net.load_state_dict({k: v.float() for k, v in ck["state"].items()})
        else:
            seed_all(SEED + 3000 + fold)
            cnts = collections.Counter(eo_frames[i]["group"] for i in tr_ids)
            raw_w = []
            for i in tr_ids:
                g = eo_frames[i]["group"]
                w = 1.0 / math.sqrt(cnts[g])
                if g in ("G02", "G09", "G12"):
                    w *= 1.8
                raw_w.append(w)
            weights = torch.tensor(raw_w, dtype=torch.double)

            # Monitor balanced subset for fast epoch val check
            mon_ids = []
            for g in sorted({eo_frames[i]["group"] for i in va_ids}):
                gids = [i for i in va_ids if eo_frames[i]["group"] == g]
                mon_ids.extend(np.random.default_rng(SEED + fold).choice(gids, min(10, len(gids)), replace=False).tolist())
            mon_loader = DataLoader(EOSegDataset(arr_mmap, eo_frames, mon_ids, augment=False), batch_size=4, num_workers=0, pin_memory=(device == "cuda"))

            tr_ds = EOSegDataset(arr_mmap, eo_frames, tr_ids, augment=True)
            net = ResUNet34Seg(pretrained=True).to(device)
            opt = torch.optim.AdamW(
                [{"params": net.enc.parameters(), "lr": 2.0e-4}, {"params": list(net.dec4.parameters()) + list(net.dec3.parameters()) + list(net.dec2.parameters()) + list(net.dec1.parameters()) + list(net.head.parameters()), "lr": 8.0e-4}],
                weight_decay=1e-4,
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-6)
            scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
            pos_w0 = torch.tensor(2.0, device=device)

            best_score = -1.0
            best_state = None
            best_ep = 0
            tf = time.time()
            for ep in range(epochs):
                sampler = WeightedRandomSampler(weights, num_samples=samples_per_epoch, replacement=True, generator=torch.Generator().manual_seed(SEED + fold * 97 + ep))
                tr_loader = DataLoader(tr_ds, batch_size=batch_size, sampler=sampler, num_workers=0, pin_memory=(device == "cuda"), drop_last=True)
                net.train()
                ep_loss = 0.0
                for xb, yb, wb, _ in tr_loader:
                    xb = xb.to(device, non_blocking=True)
                    yb = yb.to(device, non_blocking=True)
                    wb = wb.to(device, non_blocking=True)
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
                        logits = net(xb)
                        z0, z1 = logits[:, 0:1], logits[:, 1:2]
                        y0, y1 = yb[:, 0:1], yb[:, 1:2]
                        bce0 = F.binary_cross_entropy_with_logits(z0, y0, reduction="none", pos_weight=pos_w0)
                        p0 = z0.float().sigmoid()
                        dice0 = 1.0 - (2.0 * (p0 * y0).sum((1, 2, 3)) + 1.0) / (p0.sum((1, 2, 3)) + y0.sum((1, 2, 3)) + 1.0)
                        bce1 = F.binary_cross_entropy_with_logits(z1, y1, reduction="none")
                        p1 = z1.float().sigmoid()
                        dice1 = 1.0 - (2.0 * (p1 * y1).sum((1, 2, 3)) + 1.0) / (p1.sum((1, 2, 3)) + y1.sum((1, 2, 3)) + 1.0)
                        loss = 0.65 * (bce0 * wb).mean() + 0.35 * dice0.mean() + 0.25 * (bce1.mean() + dice1.mean())
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
                    scaler.step(opt)
                    scaler.update()
                    ep_loss += float(loss.detach())
                sched.step()

                # Val monitor
                net.eval()
                inter = denom = corr_b = cnt_b = 0.0
                with torch.inference_mode():
                    for xb, yb, wb, _ in mon_loader:
                        xb = xb.to(device, non_blocking=True)
                        with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
                            p0 = net(xb)[:, 0:1].float().sigmoid().cpu()
                        hard = p0 > 0.5
                        tgt = yb[:, 0:1] > 0.5
                        inter += float((hard & tgt).sum())
                        denom += float(hard.sum() + tgt.sum())
                        bd = wb > 1.0
                        corr_b += float((~hard & bd).sum())
                        cnt_b += float(bd.sum())
                dice_v = 2.0 * inter / max(denom, 1.0)
                b_acc = corr_b / max(cnt_b, 1.0)
                sel = 0.6 * dice_v + 0.4 * b_acc
                gc.log(f"[EO Seg F{fold}] ep={ep+1}/{epochs} loss={ep_loss/len(tr_loader):.4f} dice={dice_v:.4f} b_acc={b_acc:.4f} sel={sel:.4f}")
                if sel > best_score:
                    best_score = sel
                    best_ep = ep + 1
                    best_state = {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for k, v in net.state_dict().items()}

            assert best_state is not None
            net.load_state_dict({k: v.float() for k, v in best_state.items()})
            tmp = ckpt_path.with_suffix(".tmp")
            torch.save({"state": best_state, "best_score": best_score, "best_ep": best_ep, "fold": fold}, tmp)
            os.replace(tmp, ckpt_path)
            gc.log(f"[EO Seg F{fold}] Saved {ckpt_path.name} (best_ep={best_ep}, sel={best_score:.4f}, {time.time()-tf:.1f}s)")

        p0_va, p1_va, fid_va = infer_eo_maps(net, va_full_loader, device)
        oof_p0[fid_va] = p0_va
        oof_p1[fid_va] = p1_va
        del net
        torch.cuda.empty_cache()

    # Sweep seed_thr on balanced sample to pick clean OOF threshold, then extract ALL 1,046 EO OOF polygons!
    def _eval_one(i: int, thr: float):
        m = eo_frames[i]
        im = gc.read_im(m["image"])
        k_ir = m["key"].replace("/EO/", "/IR/")
        ir_c = len(v1_oof.get(k_ir, []))
        polys = extract_eo_polys_highres(im, oof_p0[i], oof_p1[i], ir_c, seed_thr=thr, full_thr=0.45)
        st = gc.tiou_stats(
            [{"label": "solar_panel", "points": s["points"]} for s in m["evaluation_gt"]],
            [{"label": "solar_panel", "points": p} for p in polys],
        )
        return m["key"], m["group"], polys, st

    sample_ids = list(range(0, n_eo, 6))
    best_thr, best_sf1 = 0.50, -1.0
    for thr in (0.45, 0.50, 0.55):
        with ThreadPoolExecutor(max_workers=4) as pool:
            res_s = list(pool.map(lambda ii: _eval_one(ii, thr), sample_ids))
        f1_s = gc.aggregate([r[3] for r in res_s])["solar_panel"]["F1"]
        gc.log(f"[EO Seed Thr Sweep] thr={thr:.2f} -> sample OOF F1={f1_s:.5f}")
        if f1_s > best_sf1:
            best_sf1, best_thr = f1_s, thr

    gc.log(f"[EO Full OOF Extraction] Using seed_thr={best_thr:.2f} across all {n_eo} EO Train frames...")
    oof_polys: dict[str, list[list[list[float]]]] = {}
    stats_all = []
    stats_grp: dict[str, list[Any]] = collections.defaultdict(list)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for k_e, grp_e, polys, st in pool.map(lambda ii: _eval_one(ii, best_thr), range(n_eo)):
            oof_polys[k_e] = polys
            stats_all.append(st)
            stats_grp[grp_e].append(st)

    overall = gc.aggregate(stats_all)["solar_panel"]
    per_grp = {g: gc.aggregate(lst)["solar_panel"] for g, lst in sorted(stats_grp.items())}
    gc.log(f"\n=== V9 EO ResNet34-UNet FULL OOF: F1={overall['F1']:.5f} (R={overall['recall']:.4f}, P={overall['precision']:.4f}, pred={overall['predictions']}/GT={overall['GT']}) ===")
    for g, d_g in per_grp.items():
        gc.log(f"  {g}: F1={d_g['F1']:.4f} (pred={d_g['predictions']:5d} / GT={d_g['GT']:5d})")

    # Test Inference (696 EO Test frames, 3-fold mean + hflip TTA)
    eo_te_frames = [m for m in ds["test_frames"] if m["mod"] == "EO"]
    models = []
    for fold in range(3):
        ck = torch.load(ART9 / f"eo_seg_r34_fold{fold}.pt", map_location="cpu", weights_only=False)
        net = ResUNet34Seg(pretrained=False).to(device)
        net.load_state_dict({k: v.float() for k, v in ck["state"].items()})
        net.eval()
        models.append(net)

    test_polys: dict[str, list[list[list[float]]]] = {}
    te_p0s = np.zeros((len(eo_te_frames), FH_EO, FW_EO), dtype=np.uint8)
    te_p1s = np.zeros((len(eo_te_frames), FH_EO, FW_EO), dtype=np.uint8)
    with torch.inference_mode():
        for i0 in range(0, len(eo_te_frames), 8):
            chunk = eo_te_frames[i0 : i0 + 8]
            xs = []
            for m in chunk:
                im = gc.read_im(m["image"])
                pad, _, _ = resize_eo(im)
                rgb = pad[:, :, ::-1].astype(np.float32) / 255.0
                xs.append(((rgb - IM_MEAN) / IM_STD).transpose(2, 0, 1).astype(np.float32))
            xt = torch.from_numpy(np.stack(xs)).to(device)
            xt_f = torch.flip(xt, dims=[-1])
            pm = torch.zeros((len(chunk), 2, FH_EO, FW_EO), dtype=torch.float32, device=device)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
                for mdl in models:
                    pm += 0.5 * (mdl(xt).float().sigmoid() + torch.flip(mdl(xt_f).float().sigmoid(), dims=[-1])) / 3.0
            te_p0s[i0 : i0 + len(chunk)] = np.round(pm[:, 0].cpu().numpy() * 255.0).astype(np.uint8)
            te_p1s[i0 : i0 + len(chunk)] = np.round(pm[:, 1].cpu().numpy() * 255.0).astype(np.uint8)
    for mdl in models:
        del mdl
    torch.cuda.empty_cache()

    def _te_one(i: int):
        m = eo_te_frames[i]
        im = gc.read_im(m["image"])
        k_ir = m["key"].replace("/EO/", "/IR/")
        ir_c = len(v1_test.get(k_ir, []))
        polys = extract_eo_polys_highres(im, te_p0s[i], te_p1s[i], ir_c, seed_thr=best_thr, full_thr=0.45)
        return m["key"], polys

    with ThreadPoolExecutor(max_workers=4) as pool:
        for k_e, polys in pool.map(_te_one, range(len(eo_te_frames))):
            test_polys[k_e] = polys

    # Render Visual Audit comparing V1 ModuleNet vs V9 ResUNet34 on 5 dense EO Test frames
    by_len_te = sorted(eo_te_frames, key=lambda m: -len(v1_test.get(m["key"], [])))
    pick_stems = []
    for m in by_len_te:
        st = Path(m["key"]).stem
        if st not in pick_stems and len(v1_test.get(m["key"], [])) >= 80:
            pick_stems.append(st)
        if len(pick_stems) >= 3:
            break
    for st in ("test_001", "test_046"):
        if st not in pick_stems and len(pick_stems) < 5:
            pick_stems.append(st)

    rows_v = []
    by_te_k = {m["key"]: m for m in eo_te_frames}
    for st in pick_stems[:5]:
        k_e = f"test/EO/image/{st}.jpg"
        im = gc.read_im(by_te_k[k_e]["image"])
        h0, w0 = im.shape[:2]
        sx, sy = 640.0 / w0, 480.0 / h0
        v1_vis = cv2.resize(im, (640, 480))
        v9_vis = v1_vis.copy()
        for p in v1_test[k_e]:
            cv2.polylines(v1_vis, [(np.asarray(p, np.float32) * [sx, sy]).astype(np.int32)], True, (0, 255, 255), 1)
        for p in test_polys[k_e]:
            cv2.polylines(v9_vis, [(np.asarray(p, np.float32) * [sx, sy]).astype(np.int32)], True, (0, 255, 0), 1)
        cv2.putText(v1_vis, f"{st} V1 ModuleNet n={len(v1_test[k_e])}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        cv2.putText(v9_vis, f"{st} V9 ResUNet34 n={len(test_polys[k_e])}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        rows_v.append(np.hstack([v1_vis, v9_vis]))
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    audit_img = SCRATCH_DIR / "v9_audit_eo_seg_frames.jpg"
    cv2.imencode(".jpg", np.vstack(rows_v), [int(cv2.IMWRITE_JPEG_QUALITY), 88])[1].tofile(str(audit_img))

    rep = {"overall": overall, "groups": per_grp, "seed_thr": best_thr, "audit_img": str(audit_img), "passed_gate": bool(overall["F1"] >= 0.860)}
    gc.save_json(report_path, rep)
    with oof_cache.with_suffix(".tmp").open("wb") as f:
        pickle.dump(oof_polys, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(oof_cache.with_suffix(".tmp"), oof_cache)
    with test_cache.with_suffix(".tmp").open("wb") as f:
        pickle.dump(test_polys, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(test_cache.with_suffix(".tmp"), test_cache)
    gc.log(f"V9 Part B finished in {time.time()-t0:.1f}s | passed_gate={rep['passed_gate']} -> {audit_img}")
    return rep


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    main(refresh=args.refresh)
