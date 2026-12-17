"""Step 3: Multi-Modal Deep, Template-Residual, Native-Scale & Cross-Modal Feature Extraction."""
from __future__ import annotations

import argparse
import collections
import math
import os
import pickle
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torchvision.models as tv_models
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

import gemini_common as gc

CHATGPT_DIR = gc.ROOT_DIR / "程式" / "ChatGPT"
if str(CHATGPT_DIR) not in sys.path:
    sys.path.insert(0, str(CHATGPT_DIR))

import solar_v2_data as v2d
import solar_v2_net as v2n
import solar_v3_features as v3f
import solar_v4_thermal as v4t
import solar_v5_features as v5f

V2_ART = CHATGPT_DIR / "artifacts_v2.0.0"
V4_ART = CHATGPT_DIR / "artifacts_v4.0.0"
_LOCAL_RESNET34 = Path(__file__).resolve().parents[2] / "pretrained_weights" / "resnet34-b627a593.pth"
RESNET34_WEIGHTS = (
    _LOCAL_RESNET34
    if _LOCAL_RESNET34.exists()
    else (Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "resnet34-b627a593.pth")
)

EO_RES_H, EO_RES_W = 192, 128
IR_RES_H, IR_RES_W = 160, 96
SEED = 20261115

_IM_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IM_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. Exact Polygon-to-GT Matching (Strict 1-to-1 Greedy IoU >= 0.50)
# ---------------------------------------------------------------------------

def match_frame_polygons(
    polys: list[list[list[float]]],
    eval_gt: list[dict[str, Any]],
    mod: str,
) -> dict[str, np.ndarray]:
    """Match candidate polygons against frame GT via official greedy IoU >= 0.50."""
    n = len(polys)
    anom_lbl = gc.ANOM_LABEL[mod]
    y_anom = np.zeros(n, dtype=np.int32)
    matched_cause = np.full(n, -1, dtype=np.int32)
    best_anom_iou = np.zeros(n, dtype=np.float32)
    best_any_iou = np.zeros(n, dtype=np.float32)

    if n == 0 or not eval_gt:
        return {
            "y_anom": y_anom,
            "matched_cause": matched_cause,
            "best_anom_iou": best_anom_iou,
            "best_any_iou": best_any_iou,
        }

    pred_sh = [gc.as_polygon(p) for p in polys]
    all_gt_sh = [gc.as_polygon(g["points"]) for g in eval_gt]
    _, all_iou, _, _ = gc.overlaps(pred_sh, all_gt_sh)
    if all_iou.size:
        best_any_iou = all_iou.max(axis=1).astype(np.float32)

    anom_gt = [g for g in eval_gt if g["label"] == anom_lbl]
    if anom_gt:
        anom_sh = [gc.as_polygon(g["points"]) for g in anom_gt]
        _, a_iou, _, _ = gc.overlaps(pred_sh, anom_sh)
        best_anom_iou = a_iou.max(axis=1).astype(np.float32)
        pairs = []
        for pi in range(n):
            for gi in range(len(anom_sh)):
                v = float(a_iou[pi, gi])
                if v >= 0.50:
                    pairs.append((v, pi, gi))
        pairs.sort(reverse=True)
        used_p, used_g = set(), set()
        for _, pi, gi in pairs:
            if pi in used_p or gi in used_g:
                continue
            used_p.add(pi)
            used_g.add(gi)
            y_anom[pi] = 1
            c_name = gc.subtype(anom_lbl, anom_gt[gi].get("reason"))
            matched_cause[pi] = gc.CAUSES.index(c_name)

    return {
        "y_anom": y_anom,
        "matched_cause": matched_cause,
        "best_anom_iou": best_anom_iou,
        "best_any_iou": best_any_iou,
    }


# ---------------------------------------------------------------------------
# 2. Custom Native Morphology, Template-Residual, Relative-Z & Layout Features
# ---------------------------------------------------------------------------

def _warp_gray_batch(
    im: np.ndarray,
    polys: list[list[list[float]]],
    out_w: int,
    out_h: int,
    pad: float = 1.02,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Warp polygons from native image into rectified grayscale crops + valid mask."""
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    fg = (im.max(2) > 6).astype(np.float32)
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], np.float32)

    n = len(polys)
    crops = np.empty((n, out_h, out_w), dtype=np.float32)
    valids = np.empty((n, out_h, out_w), dtype=bool)
    quads = np.empty((n, 4, 2), dtype=np.float32)
    areas = np.empty(n, dtype=np.float32)

    for i, pts in enumerate(polys):
        q = gc.polygon_quad(pts)
        quads[i] = q
        areas[i] = max(float(cv2.contourArea(q)), 1.0)
        c = q.mean(0)
        qp = c + (q - c) * pad
        M = cv2.getPerspectiveTransform(qp, dst)
        crops[i] = cv2.warpPerspective(gray, M, (out_w, out_h), flags=cv2.INTER_LINEAR)
        vf = cv2.warpPerspective(fg, M, (out_w, out_h), flags=cv2.INTER_LINEAR)
        valids[i] = (vf > 0.75) & (crops[i] > 6.0)
    return crops, valids, quads, areas


def _knn_indices(quads: np.ndarray, areas: np.ndarray, k: int = 6) -> np.ndarray:
    n = len(quads)
    if n <= 1:
        return np.empty((n, 0), dtype=np.int64)
    centers = quads.mean(1)
    d = np.linalg.norm(centers[:, None] - centers[None, :], axis=2)
    d *= 1.0 + np.abs(np.log(np.maximum(areas[:, None], 1.0) / np.maximum(areas[None, :], 1.0)))
    np.fill_diagonal(d, np.inf)
    return np.argsort(d, axis=1)[:, : min(k, n - 1)]


def build_ir_context_tensors(
    im: np.ndarray,
    polys: list[list[list[float]]],
    out_w: int = IR_RES_W,
    out_h: int = IR_RES_H,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build 3-channel IR context tensors [I_norm, R_frame, R_neigh] as uint8 in [-1.5, 3.5]."""
    n = len(polys)
    if n == 0:
        return (
            np.empty((0, out_h, out_w, 3), dtype=np.uint8),
            np.empty((0, 0), dtype=np.float32),
            np.empty((0, 0), dtype=np.float32),
            np.empty((0, 4, 2), dtype=np.float32),
            np.empty(0, dtype=np.float32),
        )

    crops, valids, quads, areas = _warp_gray_batch(im, polys, out_w, out_h, pad=1.02)
    gray_raw = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    fg_all = gray_raw[im.max(2) > 6]
    if len(fg_all) >= 64:
        med_g = float(np.median(fg_all))
        q25_g, q75_g = np.quantile(fg_all, [0.25, 0.75])
        iqr_g = max(float(q75_g - q25_g), 10.0)
    else:
        med_g, iqr_g = 128.0, 20.0

    # Per-panel robust median/iqr and filled template computation
    p_stats = np.zeros((n, 8), dtype=np.float32)  # q10,q25,q50,q75,q90,q97,q995,max
    filled = np.empty_like(crops)
    for i in range(n):
        v = crops[i][valids[i]]
        if v.size < 16:
            v = crops[i].ravel()
        qs = np.quantile(v, [0.10, 0.25, 0.50, 0.75, 0.90, 0.97, 0.995]).astype(np.float32)
        p_stats[i, :7] = qs
        p_stats[i, 7] = float(v.max())
        filled[i] = np.where(valids[i], crops[i], qs[2])

    frame_med_tmpl = np.median(filled, axis=0)
    near = _knn_indices(quads, areas, k=6)
    local_iqrs = np.maximum(p_stats[:, 3] - p_stats[:, 1], 6.0)

    tensors = np.empty((n, out_h, out_w, 3), dtype=np.uint8)
    r_neigh_list = []
    for i in range(n):
        if near.shape[1] > 0:
            nn = near[i]
            knn_tmpl = np.median(filled[nn], axis=0)
            loc_spread = max(float(np.median(local_iqrs[nn])), 6.0)
        else:
            knn_tmpl = frame_med_tmpl
            loc_spread = float(local_iqrs[i])

        r_frame = filled[i] - frame_med_tmpl
        r_neigh = filled[i] - knn_tmpl
        ch0 = np.clip((filled[i] - med_g) / (2.5 * iqr_g), -1.5, 3.5)
        ch1 = np.where(valids[i], np.clip(r_frame / (3.0 * loc_spread), -1.5, 3.5), 0.0)
        ch2 = np.where(valids[i], np.clip(r_neigh / (3.0 * loc_spread), -1.5, 3.5), 0.0)
        stack = np.stack([ch0, ch1, ch2], axis=2)
        tensors[i] = np.round(np.clip((stack + 1.5) / 5.0 * 255.0, 0.0, 255.0)).astype(np.uint8)
        r_neigh_list.append(r_neigh)

    return tensors, p_stats, np.asarray(r_neigh_list, dtype=np.float32), quads, areas


def extract_custom_features(
    im: np.ndarray,
    polys: list[list[list[float]]],
    mod: str,
    ir_ctx_cache: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Compute physical layout + native morphology + template residual / relative-Z features."""
    n = len(polys)
    n_cols = 30
    if n == 0:
        return np.empty((0, n_cols), dtype=np.float32)

    h0, w0 = im.shape[:2]
    if ir_ctx_cache is not None:
        p_stats, r_neigh, quads, areas = ir_ctx_cache
        out_h, out_w = r_neigh.shape[1], r_neigh.shape[2]
    else:
        crops, valids, quads, areas = _warp_gray_batch(im, polys, 96, 144, pad=1.00)
        out_h, out_w = 144, 96

    # Physical layout & polygon geometry descriptors (10 cols)
    centers = quads.mean(1)
    med_area = max(float(np.median(areas)), 1.0)
    aspects = np.empty(n, dtype=np.float32)
    solidities = np.empty(n, dtype=np.float32)
    for i, p in enumerate(polys):
        pa = np.asarray(p, np.float32)
        rect = cv2.minAreaRect(pa)
        box = cv2.boxPoints(rect)
        e01 = float(np.linalg.norm(box[1] - box[0]))
        e12 = float(np.linalg.norm(box[2] - box[1]))
        aspects[i] = max(e01, e12) / max(min(e01, e12), 1.0)
        bbox_a = max(e01 * e12, 1.0)
        solidities[i] = min(float(areas[i]) / bbox_a, 1.2)

    cx_norm = centers[:, 0] / max(float(w0), 1.0)
    cy_norm = centers[:, 1] / max(float(h0), 1.0)
    dist_c = np.hypot(cx_norm - 0.5, cy_norm - 0.5)
    layout = np.column_stack([
        np.log1p(areas),
        np.full(n, math.log1p(float(n)), dtype=np.float32),
        np.full(n, float(n), dtype=np.float32),
        np.full(n, math.log1p(med_area), dtype=np.float32),
        np.clip(areas / med_area, 0.1, 10.0),
        aspects,
        solidities,
        cx_norm,
        cy_norm,
        dist_c,
    ]).astype(np.float32)

    # Interior mask (excluding 12% border where polygon jitter affects gradients)
    iy0, iy1 = max(2, int(0.12 * out_h)), min(out_h - 2, int(0.88 * out_h))
    ix0, ix1 = max(2, int(0.12 * out_w)), min(out_w - 2, int(0.88 * out_w))
    int_mask_2d = np.zeros((out_h, out_w), dtype=bool)
    int_mask_2d[iy0:iy1, ix0:ix1] = True

    spec = np.zeros((n, 20), dtype=np.float32)
    if mod == "EO":
        near = _knn_indices(quads, areas, k=6)
        p_iqrs = np.empty(n, dtype=np.float32)
        filled = np.empty_like(crops)
        for i in range(n):
            v = crops[i][valids[i]] if valids[i].sum() >= 16 else crops[i].ravel()
            q25, q50, q75 = np.quantile(v, [0.25, 0.50, 0.75])
            p_iqrs[i] = max(float(q75 - q25), 8.0)
            filled[i] = np.where(valids[i], crops[i], float(q50))
        frame_tmpl = np.median(filled, axis=0)
        k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        for i in range(n):
            knn_tmpl = np.median(filled[near[i]], axis=0) if near.shape[1] > 0 else frame_tmpl
            loc_iqr = max(float(np.median(p_iqrs[near[i]])) if near.shape[1] > 0 else float(p_iqrs[i]), 8.0)
            m_int = valids[i] & int_mask_2d
            if m_int.sum() < 16:
                m_int = int_mask_2d
            diff_n = (filled[i] - knn_tmpl)[m_int] / loc_iqr
            qs_dn = np.quantile(diff_n, [0.02, 0.10, 0.50, 0.90, 0.98])
            abs_dn = np.abs(diff_n)
            q_abs = np.quantile(abs_dn, [0.90, 0.97, 0.99])

            c_u8 = np.clip(filled[i], 0, 255).astype(np.uint8)
            bh = cv2.morphologyEx(c_u8, cv2.MORPH_BLACKHAT, k7).astype(np.float32)[m_int] / loc_iqr
            wh = cv2.morphologyEx(c_u8, cv2.MORPH_TOPHAT, k7).astype(np.float32)[m_int] / loc_iqr
            bh_q = np.quantile(bh, [0.90, 0.97, 0.995])
            wh_q = np.quantile(wh, [0.95, 0.99])
            bh_top5 = float(np.mean(np.sort(bh)[-max(1, len(bh) // 20) :]))
            wh_top5 = float(np.mean(np.sort(wh)[-max(1, len(wh) // 20) :]))

            sx = cv2.Sobel(filled[i], cv2.CV_32F, 1, 0, ksize=3)
            sy = cv2.Sobel(filled[i], cv2.CV_32F, 0, 1, ksize=3)
            ax, ay = np.abs(sx)[m_int], np.abs(sy)[m_int]
            diag = np.minimum(ax, ay) / loc_iqr
            ortho = np.maximum(ax, ay)
            diag_q = np.quantile(diag, [0.95, 0.99])
            diag_ratio = float(np.mean(np.minimum(ax, ay) / (ortho + 5.0)))
            spec[i] = np.concatenate([
                qs_dn,
                q_abs,
                bh_q,
                [bh_top5],
                wh_q,
                [wh_top5],
                diag_q,
                [diag_ratio],
                [p_iqrs[i] / 32.0, loc_iqr / 32.0],
            ])
    else:
        # IR within-frame Z-scores, rank percentiles & compact peak concentration (20 cols)
        # p_stats cols: 0:q10, 1:q25, 2:q50, 3:q75, 4:q90, 5:q97, 6:q995, 7:max
        iqr_med_all = max(float(np.median(p_stats[:, 3] - p_stats[:, 1])), 3.0)
        z_cols = []
        for col_idx in (2, 4, 5, 6, 7):  # q50, q90, q97, q995, max
            v = p_stats[:, col_idx]
            if n >= 3:
                v_med = float(np.median(v))
                v_q25, v_q75 = np.quantile(v, [0.25, 0.75])
                v_iqr = max(float(v_q75 - v_q25), 1.5)
                z = np.clip((v - v_med) / v_iqr, -5.0, 15.0)
                ex_q75 = np.clip((v - float(v_q75)) / iqr_med_all, -5.0, 15.0)
            else:
                z = np.zeros(n, dtype=np.float32)
                ex_q75 = np.zeros(n, dtype=np.float32)
            z_cols.append(z)
            z_cols.append(ex_q75)

        # Frame rank percentile of q97 and q995 + compact peak concentration + neighbor residual peaks
        if n >= 2:
            rank_97 = np.argsort(np.argsort(p_stats[:, 5])).astype(np.float32) / float(n - 1)
            rank_995 = np.argsort(np.argsort(p_stats[:, 6])).astype(np.float32) / float(n - 1)
        else:
            rank_97 = np.full(n, 0.5, dtype=np.float32)
            rank_995 = np.full(n, 0.5, dtype=np.float32)

        peak_conc = (p_stats[:, 6] - p_stats[:, 4]) / np.maximum(p_stats[:, 4] - p_stats[:, 0], 3.0)
        rn_q = np.empty((n, 4), dtype=np.float32)
        int_rn = r_neigh[:, iy0:iy1, ix0:ix1]
        for i in range(n):
            loc_sp = max(float(p_stats[i, 3] - p_stats[i, 1]), 3.0)
            qs = np.quantile(int_rn[i], [0.50, 0.95, 0.99, 0.998]) / loc_sp
            rn_q[i] = np.clip(qs, -5.0, 18.0)

        spec = np.column_stack(z_cols + [
            rank_97,
            rank_995,
            peak_conc,
            (p_stats[:, 7] - p_stats[:, 2]) / np.maximum(p_stats[:, 3] - p_stats[:, 1], 3.0),
            (p_stats[:, 5] - p_stats[:, 2]) / iqr_med_all,
            (p_stats[:, 6] - p_stats[:, 2]) / iqr_med_all,
            rn_q,
        ]).astype(np.float32)

    out = np.concatenate([layout, spec], axis=1)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Pretrained Models Inference (DefectNet EO/IR + ThermalNet IR)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def infer_defectnet_crops(
    models_by_fold: dict[int, list[nn.Module]],
    crops_bgr: np.ndarray,
    folds: list[int] | None,
    device: str,
    batch_size: int = 96,
) -> np.ndarray:
    """Run DefectNet inference with orig + hflip TTA; returns (N, 8): [z, p, cause_0..5]."""
    n = len(crops_bgr)
    out = np.zeros((n, 8), dtype=np.float32)
    if n == 0:
        return out

    # Group rows by which model set evaluates them (OOF: fold k; Test: mean over folds [0,1,2])
    if folds is not None:
        groups: dict[int, np.ndarray] = collections.defaultdict(list)  # type: ignore[assignment]
        for i, fk in enumerate(folds):
            groups[int(fk)].append(i)
        tasks = [(models_by_fold[fk], np.asarray(idxs, dtype=np.int64)) for fk, idxs in groups.items()]
    else:
        tasks = [(models_by_fold[-1], np.arange(n, dtype=np.int64))]

    for mdl_list, idxs in tasks:
        for s in range(0, len(idxs), batch_size):
            b_idx = idxs[s : s + batch_size]
            rgb = crops_bgr[b_idx][:, :, :, ::-1].astype(np.float32) / 255.0
            x = (rgb - _IM_MEAN) / _IM_STD
            xt = torch.from_numpy(x.transpose(0, 3, 1, 2).copy()).to(device)
            xt_f = torch.flip(xt, dims=[-1])

            zs, cs = [], []
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                for net in mdl_list:
                    z0, c0 = net(xt)
                    z1, c1 = net(xt_f)
                    zs.append(0.5 * (z0.float() + z1.float()))
                    cs.append(0.5 * (c0.float() + c1.float()))
            z_mean = torch.stack(zs).mean(0)
            c_mean = torch.stack(cs).mean(0)
            p_mean = torch.sigmoid(z_mean)
            out[b_idx, 0] = z_mean.cpu().numpy()
            out[b_idx, 1] = p_mean.cpu().numpy()
            out[b_idx, 2:8] = c_mean.cpu().numpy()
    return out


# ---------------------------------------------------------------------------
# 4. New 3-Fold Fine-Tuned ResNet34 Context Classifier (ResDefectNet)
# ---------------------------------------------------------------------------

class ResDefectNet(nn.Module):
    """3-fold ResNet34 classifier pretrained offline on ImageNet."""

    def __init__(self, pretrained_path: Path | None = None):
        super().__init__()
        backbone = tv_models.resnet34(weights=None)
        if pretrained_path is not None and pretrained_path.exists():
            sd = torch.load(pretrained_path, map_location="cpu", weights_only=True)
            backbone.load_state_dict(sd, strict=True)
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.dropout = nn.Dropout(0.25)
        self.binary = nn.Linear(512, 1)
        self.cause = nn.Linear(512, len(gc.CAUSES))
        nn.init.zeros_(self.binary.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.dropout(self.backbone(x))
        return self.binary(feat).squeeze(1), self.cause(feat)


class ResTrainDataset(Dataset):
    def __init__(
        self,
        crops_u8: np.ndarray,
        y: np.ndarray,
        cause: np.ndarray,
        ids: np.ndarray,
        mod: str,
        augment: bool,
    ):
        self.crops = crops_u8
        self.y = y
        self.cause = cause
        self.ids = ids
        self.mod = mod
        self.augment = augment

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        idx = int(self.ids[i])
        arr = np.array(self.crops[idx], copy=True)
        h, w = arr.shape[:2]

        if self.augment:
            if random.random() < 0.5:
                arr = arr[:, ::-1].copy()
            if random.random() < 0.5:
                arr = arr[::-1].copy()
            if self.mod == "EO":
                if random.random() < 0.75:
                    gain = random.uniform(0.80, 1.22)
                    bias = random.uniform(-14.0, 14.0)
                    arr = np.clip(arr.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
                if random.random() < 0.15:
                    arr = cv2.GaussianBlur(arr, (3, 3), random.uniform(0.1, 0.7))
            else:
                if random.random() < 0.65:
                    # Slight context gain jitter without erasing contrast
                    gain = random.uniform(0.88, 1.12)
                    arr = np.clip((arr.astype(np.float32) - 76.5) * gain + 76.5, 0, 255).astype(np.uint8)
            if random.random() < 0.60:
                M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), random.uniform(-3.0, 3.0), random.uniform(0.95, 1.05))
                M[:, 2] += np.array([random.uniform(-2.5, 2.5), random.uniform(-3.5, 3.5)])
                border = (0, 0, 0) if self.mod == "EO" else (76, 76, 76)
                arr = cv2.warpAffine(arr, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=border)

        if self.mod == "EO":
            rgb = arr[:, :, ::-1].astype(np.float32) / 255.0
            x = (rgb - _IM_MEAN) / _IM_STD
        else:
            # Invert [-1.5, 3.5] quantization cleanly back to float
            x = arr.astype(np.float32) / 255.0 * 5.0 - 1.5

        return (
            torch.from_numpy(x.transpose(2, 0, 1).copy()),
            float(self.y[idx]),
            int(self.cause[idx]),
        )


def _synthesize_ir_batch(xb: torch.Tensor, yb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Inject realistic thermal hotspots onto 25% of negative IR samples inside the training batch."""
    neg_idx = torch.nonzero(yb < 0.5, as_tuple=False).squeeze(1)
    if len(neg_idx) == 0:
        return xb, yb, torch.zeros_like(yb)
    k = max(1, len(neg_idx) // 4)
    chosen = neg_idx[torch.randperm(len(neg_idx), device=xb.device)[:k]].clone()
    syn_x = xb[chosen].clone()
    _, _, H, W = syn_x.shape
    yy = torch.linspace(-1.0, 1.0, H, device=xb.device).view(1, 1, H, 1)
    xx = torch.linspace(-1.0, 1.0, W, device=xb.device).view(1, 1, 1, W)

    for b in range(k):
        cy = random.uniform(-0.75, 0.75)
        cx = random.uniform(-0.70, 0.70)
        sy = random.uniform(0.08, 0.35)
        sx = random.uniform(0.08, 0.38)
        amp = random.uniform(0.35, 1.75)
        blob = torch.exp(-0.5 * (((yy[0] - cy) / sy) ** 2 + ((xx[0] - cx) / sx) ** 2))
        syn_x[b, 0] = syn_x[b, 0] + (0.65 * amp) * blob[0]
        syn_x[b, 1] = syn_x[b, 1] + amp * blob[0]
        syn_x[b, 2] = syn_x[b, 2] + (1.05 * amp) * blob[0]

    syn_y = torch.ones(k, device=xb.device, dtype=yb.dtype)
    is_syn = torch.cat([torch.zeros_like(yb), torch.ones_like(syn_y)])
    return torch.cat([xb, syn_x], dim=0), torch.cat([yb, syn_y], dim=0), is_syn


@torch.inference_mode()
def _score_res_loader(net: nn.Module, loader: DataLoader, device: str) -> tuple[np.ndarray, np.ndarray]:
    net.eval()
    zs, ys = [], []
    for xb, yb, _ in loader:
        xt = xb.to(device, non_blocking=True)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            z0, _ = net(xt)
            z1, _ = net(torch.flip(xt, dims=[-1]))
        zs.append((0.5 * (z0.float() + z1.float())).cpu().numpy())
        ys.append(yb.numpy())
    return np.concatenate(zs), np.concatenate(ys)


def train_resdefectnet(
    mod: str,
    crops_u8: np.ndarray,
    y: np.ndarray,
    cause: np.ndarray,
    fold_arr: np.ndarray,
    group_arr: np.ndarray,
    is_gt_arr: np.ndarray,
    epochs: int = 7,
    samples_per_epoch: int = 4200,
    refresh: bool = False,
) -> dict[int, Path]:
    """Train 3-fold GroupKFold ResNet34 defect classifiers saved under artifacts_v1."""
    from sklearn.metrics import average_precision_score

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpts: dict[int, Path] = {}
    batch_size = 48 if mod == "EO" else 64

    for fold in range(3):
        ckpt_path = gc.ART_DIR / f"resdefect_{mod}_fold{fold}.pt"
        ckpts[fold] = ckpt_path
        if ckpt_path.exists() and not refresh:
            gc.log(f"Reusing {ckpt_path.name}")
            continue

        seed_all(SEED + fold * 41 + (1000 if mod == "IR" else 0))
        tr_idx = np.flatnonzero(fold_arr != fold)
        # Validate ONLY on predicted candidate polygons in the held-out fold!
        va_idx = np.flatnonzero((fold_arr == fold) & (is_gt_arr == 0))

        # Group-balanced sampling across (y, group)
        counts = collections.Counter((int(y[i]), str(group_arr[i])) for i in tr_idx)
        n_pos_grp = sum(math.sqrt(v) for (yy, _), v in counts.items() if yy == 1)
        n_neg_grp = sum(1 for (yy, _), _ in counts.items() if yy == 0)
        weights = np.empty(len(tr_idx), dtype=np.float64)
        for pos_i, row_i in enumerate(tr_idx):
            yy = int(y[row_i])
            cnt = counts[(yy, str(group_arr[row_i]))]
            if yy == 1:
                base_w = 0.32 / max(n_pos_grp * math.sqrt(cnt), 1.0)
                if is_gt_arr[row_i] == 1:
                    base_w *= 1.25  # Slightly favor clean GT boundaries
            else:
                base_w = 0.68 / max(n_neg_grp * cnt, 1.0)
            weights[pos_i] = base_w

        tr_ds = ResTrainDataset(crops_u8, y, cause, tr_idx, mod=mod, augment=True)
        va_ds = ResTrainDataset(crops_u8, y, cause, va_idx, mod=mod, augment=False)
        va_loader = DataLoader(va_ds, batch_size=batch_size * 2, num_workers=0, pin_memory=(device == "cuda"))

        net = ResDefectNet(RESNET34_WEIGHTS).to(device)
        opt = torch.optim.AdamW(
            [
                {"params": net.backbone.parameters(), "lr": 1.2e-4},
                {"params": list(net.binary.parameters()) + list(net.cause.parameters()), "lr": 5.0e-4},
            ],
            weight_decay=1e-4,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=8e-6)
        scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

        best_ap = -1.0
        best_state = None
        for ep in range(epochs):
            sampler = WeightedRandomSampler(
                torch.from_numpy(weights),
                num_samples=samples_per_epoch,
                replacement=True,
                generator=torch.Generator().manual_seed(SEED + fold * 131 + ep),
            )
            tr_loader = DataLoader(tr_ds, batch_size=batch_size, sampler=sampler, num_workers=0, pin_memory=(device == "cuda"), drop_last=True)
            net.train()
            if mod == "EO":
                # Stabilize RGB ImageNet BN stats across camera exposures
                for m_layer in net.modules():
                    if isinstance(m_layer, nn.BatchNorm2d):
                        m_layer.eval()

            ep_loss = 0.0
            for xb, yb, cb in tr_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.float().to(device, non_blocking=True)
                cb = cb.to(device, non_blocking=True)
                is_syn = torch.zeros_like(yb)
                if mod == "IR":
                    xb, yb, is_syn = _synthesize_ir_batch(xb, yb)
                    cb = torch.cat([cb, torch.full((len(yb) - len(cb),), -1, device=device, dtype=cb.dtype)])

                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
                    z, r_out = net(xb)
                    soft_y = yb * 0.98 + 0.01
                    bce = F.binary_cross_entropy_with_logits(z, soft_y, reduction="none")
                    pt = torch.where(yb > 0.5, z.sigmoid(), 1.0 - z.sigmoid())
                    focal_w = 0.25 + 0.75 * (1.0 - pt).pow(1.5)
                    row_w = torch.where(is_syn > 0.5, 0.28, 1.0)
                    loss = (bce * focal_w * row_w).mean()
                    valid_c = (yb > 0.5) & (cb >= 0)
                    if valid_c.any():
                        loss = loss + 0.18 * F.cross_entropy(r_out[valid_c], cb[valid_c], label_smoothing=0.03)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 4.0)
                scaler.step(opt)
                scaler.update()
                ep_loss += float(loss.detach())
            sched.step()

            if (ep + 1) >= 2:
                va_z, va_y = _score_res_loader(net, va_loader, device)
                ap = float(average_precision_score(va_y, va_z)) if va_y.sum() > 0 else 0.0
                gc.log(f"ResDefectNet-{mod} fold={fold} ep={ep+1}/{epochs} loss={ep_loss/len(tr_loader):.4f} OOF_AP={ap:.5f}")
                if ap > best_ap:
                    best_ap = ap
                    best_state = {
                        k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()
                        for k, v in net.state_dict().items()
                    }
        if best_state is None:
            best_state = {
                k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()
                for k, v in net.state_dict().items()
            }
        tmp = ckpt_path.with_suffix(".tmp")
        torch.save({"state": best_state, "mod": mod, "fold": fold, "ap": best_ap}, tmp)
        os.replace(tmp, ckpt_path)
        del net, opt, scaler
        torch.cuda.empty_cache()

    return ckpts


@torch.inference_mode()
def infer_resdefectnet_tensors(
    ckpts: dict[int, Path],
    mod: str,
    crops_u8: np.ndarray,
    folds: list[int] | None,
    device: str,
    batch_size: int = 128,
) -> np.ndarray:
    """Run ResDefectNet inference with orig + hflip TTA; returns (N, 8): [z, p, cause_0..5]."""
    n = len(crops_u8)
    out = np.zeros((n, 8), dtype=np.float32)
    if n == 0:
        return out

    nets: dict[int, nn.Module] = {}
    for fk, path in ckpts.items():
        net = ResDefectNet(None)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["state"])
        nets[fk] = net.to(device).eval()

    if folds is not None:
        groups: dict[int, np.ndarray] = collections.defaultdict(list)  # type: ignore[assignment]
        for i, fk in enumerate(folds):
            groups[int(fk)].append(i)
        tasks = [([nets[fk]], np.asarray(idxs, dtype=np.int64)) for fk, idxs in groups.items()]
    else:
        tasks = [([nets[0], nets[1], nets[2]], np.arange(n, dtype=np.int64))]

    for mdl_list, idxs in tasks:
        for s in range(0, len(idxs), batch_size):
            b_idx = idxs[s : s + batch_size]
            arr = crops_u8[b_idx]
            if mod == "EO":
                rgb = arr[:, :, :, ::-1].astype(np.float32) / 255.0
                x = (rgb - _IM_MEAN) / _IM_STD
            else:
                x = arr.astype(np.float32) / 255.0 * 5.0 - 1.5
            xt = torch.from_numpy(x.transpose(0, 3, 1, 2).copy()).to(device)
            xt_f = torch.flip(xt, dims=[-1])
            zs, cs = [], []
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                for m_net in mdl_list:
                    z0, c0 = m_net(xt)
                    z1, c1 = m_net(xt_f)
                    zs.append(0.5 * (z0.float() + z1.float()))
                    cs.append(0.5 * (c0.float() + c1.float()))
            z_mean = torch.stack(zs).mean(0)
            c_mean = torch.stack(cs).mean(0)
            p_mean = torch.sigmoid(z_mean)
            out[b_idx, 0] = z_mean.cpu().numpy()
            out[b_idx, 1] = p_mean.cpu().numpy()
            out[b_idx, 2:8] = c_mean.cpu().numpy()

    for m_net in nets.values():
        del m_net
    torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# 5. Cross-Modal Spatial Matching (EO <-> IR Paired Normalization)
# ---------------------------------------------------------------------------

def _robust_norm_pts(centers: np.ndarray) -> np.ndarray:
    """Normalize per-frame centroids (N, 2) to [0, 1] using 5th..95th pct when N >= 4."""
    if len(centers) == 0:
        return np.empty((0, 2), dtype=np.float32)
    if len(centers) == 1:
        return np.array([[0.5, 0.5]], dtype=np.float32)
    if len(centers) >= 4:
        lo = np.quantile(centers, 0.05, axis=0)
        hi = np.quantile(centers, 0.95, axis=0)
    else:
        lo = centers.min(axis=0)
        hi = centers.max(axis=0)
    span = np.maximum(hi - lo, 20.0)
    return ((centers - lo) / span).astype(np.float32)


def compute_cross_modal_links(
    frames: list[dict[str, Any]],
    polys_by_key: dict[str, list[list[list[float]]]],
) -> dict[str, dict[str, Any]]:
    """Precompute EO<->IR top-2 normalized centroid correspondence per frame key."""
    pairs: dict[str, dict[str, dict[str, Any]]] = collections.defaultdict(dict)
    for m in frames:
        pairs[m["frame"]][m["mod"]] = m

    links: dict[str, dict[str, Any]] = {}
    for stem, pair in pairs.items():
        m_eo, m_ir = pair["EO"], pair["IR"]
        p_eo = polys_by_key.get(m_eo["key"], [])
        p_ir = polys_by_key.get(m_ir["key"], [])
        c_eo = np.array([gc.polygon_quad(p).mean(0) for p in p_eo], np.float32) if p_eo else np.empty((0, 2), np.float32)
        c_ir = np.array([gc.polygon_quad(p).mean(0) for p in p_ir], np.float32) if p_ir else np.empty((0, 2), np.float32)
        nc_eo = _robust_norm_pts(c_eo)
        nc_ir = _robust_norm_pts(c_ir)

        ratio = min(len(p_eo), len(p_ir)) / float(max(len(p_eo), len(p_ir), 1))
        if len(nc_eo) > 0 and len(nc_ir) > 0:
            d_mat = np.linalg.norm(nc_eo[:, None, :] - nc_ir[None, :, :], axis=2)  # (N_eo, N_ir)
            ord_eo = np.argsort(d_mat, axis=1)
            ir_idx1 = ord_eo[:, 0]
            ir_idx2 = ord_eo[:, min(1, len(nc_ir) - 1)]
            d1_eo = d_mat[np.arange(len(nc_eo)), ir_idx1]
            d2_eo = d_mat[np.arange(len(nc_eo)), ir_idx2]

            ord_ir = np.argsort(d_mat, axis=0)
            eo_idx1 = ord_ir[0, :]
            eo_idx2 = ord_ir[min(1, len(nc_eo) - 1), :]
            d1_ir = d_mat[eo_idx1, np.arange(len(nc_ir))]
            d2_ir = d_mat[eo_idx2, np.arange(len(nc_ir))]
        else:
            ir_idx1 = np.full(len(p_eo), -1, dtype=np.int32)
            ir_idx2 = ir_idx1.copy()
            d1_eo = np.full(len(p_eo), 2.0, dtype=np.float32)
            d2_eo = d1_eo.copy()
            eo_idx1 = np.full(len(p_ir), -1, dtype=np.int32)
            eo_idx2 = eo_idx1.copy()
            d1_ir = np.full(len(p_ir), 2.0, dtype=np.float32)
            d2_ir = d1_ir.copy()

        links[m_eo["key"]] = {
            "partner_key": m_ir["key"],
            "partner_idx1": ir_idx1.astype(np.int32),
            "partner_idx2": ir_idx2.astype(np.int32),
            "partner_d1": d1_eo.astype(np.float32),
            "partner_d2": d2_eo.astype(np.float32),
            "count_ratio": float(ratio),
        }
        links[m_ir["key"]] = {
            "partner_key": m_eo["key"],
            "partner_idx1": eo_idx1.astype(np.int32),
            "partner_idx2": eo_idx2.astype(np.int32),
            "partner_d1": d1_ir.astype(np.float32),
            "partner_d2": d2_ir.astype(np.float32),
            "count_ratio": float(ratio),
        }
    return links


# ---------------------------------------------------------------------------
# 6. Full Step 3 Orchestrator
# ---------------------------------------------------------------------------

def _process_single_frame_cpu(args: tuple[dict[str, Any], list[list[list[float]]]]) -> dict[str, Any]:
    """Worker extracting handcrafted features + rectified crops for one frame."""
    frame_meta, polys = args
    mod = frame_meta["mod"]
    im = gc.read_im(frame_meta["image"])
    n = len(polys)

    # Handcrafted features (v3 + v5 + custom)
    f_v3 = v3f.describe(im, polys, mod)
    f_v5 = v5f.describe(im, polys, mod)

    if mod == "EO":
        norm_im = v2d.radiometry(im, "EO")
        dnet_crops = np.stack([v2d.crop_module(norm_im, p) for p in polys], axis=0) if n else np.empty((0, v2d.H, v2d.W, 3), dtype=np.uint8)
        res_crops = np.stack([gc.crop_module_rectified(im, p, EO_RES_W, EO_RES_H, pad=1.02) for p in polys], axis=0) if n else np.empty((0, EO_RES_H, EO_RES_W, 3), dtype=np.uint8)
        f_cust = extract_custom_features(im, polys, "EO", ir_ctx_cache=None)
        tnet_maps = None
    else:
        norm_im = v2d.radiometry(im, "IR")
        dnet_crops = np.stack([v2d.crop_module(norm_im, p) for p in polys], axis=0) if n else np.empty((0, v2d.H, v2d.W, 3), dtype=np.uint8)
        res_crops, p_stats, r_neigh, quads, areas = build_ir_context_tensors(im, polys, IR_RES_W, IR_RES_H)
        f_cust = extract_custom_features(im, polys, "IR", ir_ctx_cache=(p_stats, r_neigh, quads, areas))
        tnet_maps = v4t.context_maps(im, polys) if n else np.empty((0, 2, 48, 32), dtype=np.uint8)

    if n > 0:
        tab = np.concatenate([f_v3, f_v5, f_cust], axis=1)
        tab = np.nan_to_num(tab, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    else:
        tab = np.empty((0, 0), dtype=np.float32)

    return {
        "key": frame_meta["key"],
        "mod": mod,
        "tab": tab,
        "dnet_crops": dnet_crops,
        "res_crops": res_crops,
        "tnet_maps": tnet_maps,
    }


def run_feature_pipeline(refresh: bool = False, workers: int = 5) -> dict[str, Path]:
    out_paths = {
        "EO": gc.ART_DIR / "features_EO_v1.pkl",
        "IR": gc.ART_DIR / "features_IR_v1.pkl",
        "links": gc.ART_DIR / "cross_modal_links_v1.pkl",
    }
    if all(p.exists() for p in out_paths.values()) and not refresh:
        gc.log("Reusing cached Step 3 feature packages in artifacts_v1/")
        return out_paths

    ds = gc.load_dataset_index()
    with (gc.ART_DIR / "oof_polygons_v1.pkl").open("rb") as f:
        oof_polys: dict[str, list[list[list[float]]]] = pickle.load(f)
    with (gc.ART_DIR / "test_polygons_v1.pkl").open("rb") as f:
        test_polys: dict[str, list[list[list[float]]]] = pickle.load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gc.log(f"Step 3 running on device={device}, workers={workers}")

    # Precompute cross-modal normalized spatial links
    t0 = time.time()
    train_links = compute_cross_modal_links(ds["train_frames"], oof_polys)
    test_links = compute_cross_modal_links(ds["test_frames"], test_polys)
    with out_paths["links"].with_suffix(".tmp").open("wb") as f:
        pickle.dump({"train": train_links, "test": test_links}, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(out_paths["links"].with_suffix(".tmp"), out_paths["links"])
    gc.log(f"Saved cross_modal_links_v1.pkl in {time.time()-t0:.1f}s")

    # Load DefectNet (folds 0,1,2) & ThermalNet (folds 0,1,2)
    dnet_models: dict[str, dict[int, list[nn.Module]]] = {"EO": {}, "IR": {}}
    for mod in gc.MODS:
        per_fold = {k: v2n.load_classifier(V2_ART / "models" / f"clf_{mod}_fold{k}.pt", device) for k in range(3)}
        dnet_models[mod] = {0: [per_fold[0]], 1: [per_fold[1]], 2: [per_fold[2]], -1: [per_fold[0], per_fold[1], per_fold[2]]}

    tnet_models = {k: v4t.load_net(V4_ART / f"thermal_cnn_fold{k}.pt", device) for k in range(3)}

    # Process each modality cleanly to bound peak RAM
    for mod in ("IR", "EO"):
        gc.log(f"=== Step 3 Extracting Modality: {mod} ===")
        mod_tr_frames = [m for m in ds["train_frames"] if m["mod"] == mod]
        mod_te_frames = [m for m in ds["test_frames"] if m["mod"] == mod]
        crop_h, crop_w = (IR_RES_H, IR_RES_W) if mod == "IR" else (EO_RES_H, EO_RES_W)

        # ---- 1. Extract OOF candidate features + DefectNet + ThermalNet ----
        tr_match_list = []
        tr_tab_list = []
        tr_dnet_list = []
        tr_tnet_list = []
        tr_slices: dict[str, tuple[int, int]] = {}
        offset = 0

        # Collect training tensors for ResDefectNet simultaneously (clean GT + candidates)
        res_tr_crops = []
        res_tr_y = []
        res_tr_cause = []
        res_tr_fold = []
        res_tr_group = []
        res_tr_is_gt = []

        rng = np.random.default_rng(SEED + (1 if mod == "IR" else 0))

        # First collect candidate predictions frame-by-frame in CPU batches + GPU score immediately
        tr_args = [(m, oof_polys[m["key"]]) for m in mod_tr_frames]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0, len(tr_args), 64):
                chunk_meta = mod_tr_frames[start : start + 64]
                chunk_res = list(pool.map(_process_single_frame_cpu, tr_args[start : start + 64]))
                for m, res in zip(chunk_meta, chunk_res):
                    polys = oof_polys[m["key"]]
                    n = len(polys)
                    mt = match_frame_polygons(polys, m["evaluation_gt"], mod)
                    tr_match_list.append(mt)
                    tr_tab_list.append(res["tab"])
                    tr_slices[m["key"]] = (offset, offset + n)
                    offset += n

                    # Batch GPU inference for this frame
                    if n > 0:
                        dn = infer_defectnet_crops(dnet_models[mod], res["dnet_crops"], [m["fold"]] * n, device)
                        tr_dnet_list.append(dn)
                        if mod == "IR":
                            tm = res["tnet_maps"]
                            t_raw = v4t.score(tnet_models[m["fold"]], tm, device)
                            t_flp = v4t.score(tnet_models[m["fold"]], tm[:, :, :, ::-1].copy(), device)
                            t_vec = np.column_stack([t_raw, 0.5 * (t_raw + t_flp)]).astype(np.float32)
                            tr_tnet_list.append(t_vec)

                        # Keep all positives + anomaly-frame negatives + stratified healthy negatives for ResNet training
                        has_anom = bool((mt["y_anom"] > 0).any() or any(g["label"] == gc.ANOM_LABEL[mod] for g in m["evaluation_gt"]))
                        if has_anom:
                            take = np.arange(n)
                        else:
                            k_samp = min(n, 4 if m["split_group"] in ("G01", "G02", "G03", "G04", "G07") else 2)
                            take = rng.choice(n, size=k_samp, replace=False)
                        if len(take) > 0:
                            res_tr_crops.append(res["res_crops"][take])
                            res_tr_y.append(mt["y_anom"][take])
                            res_tr_cause.append(mt["matched_cause"][take])
                            res_tr_fold.extend([m["fold"]] * len(take))
                            res_tr_group.extend([m["split_group"]] * len(take))
                            res_tr_is_gt.append(np.zeros(len(take), dtype=np.int32))
                    else:
                        tr_dnet_list.append(np.empty((0, 8), dtype=np.float32))
                        if mod == "IR":
                            tr_tnet_list.append(np.empty((0, 2), dtype=np.float32))
                if (start + 64) % 256 == 0 or start + 64 >= len(tr_args):
                    gc.log(f"{mod} train feature extract {min(start + 64, len(tr_args))}/{len(tr_args)}")

        # Also harvest clean GT crops (ALL anomalies + balanced normals per frame) for ResNet & Cause training!
        gt_frames_to_read = []
        gt_polys_per_frame = []
        gt_meta_per_frame = []
        anom_lbl = gc.ANOM_LABEL[mod]
        for m in mod_tr_frames:
            gt_objs = m["gt"]
            anom_idx = [j for j, g in enumerate(gt_objs) if g["label"] == anom_lbl]
            norm_idx = [j for j, g in enumerate(gt_objs) if g["label"] == "solar_panel"]
            if anom_idx:
                chosen_idx = anom_idx + (list(rng.choice(norm_idx, size=min(len(norm_idx), 8), replace=False)) if norm_idx else [])
            elif norm_idx and rng.random() < 0.45:
                chosen_idx = list(rng.choice(norm_idx, size=min(len(norm_idx), 3), replace=False))
            else:
                chosen_idx = []
            if chosen_idx:
                gt_frames_to_read.append((m, [int(j) for j in chosen_idx]))
                gt_polys_per_frame.append([gt_objs[int(j)] for j in chosen_idx])
                gt_meta_per_frame.append(m)

        def _extract_gt_res_crops(arg):
            fm, sel_idxs = arg
            im = gc.read_im(fm["image"])
            pts_list = [fm["gt"][j]["points"] for j in sel_idxs]
            if mod == "EO":
                return np.stack([gc.crop_module_rectified(im, p, crop_w, crop_h, pad=1.02) for p in pts_list], axis=0)
            all_gt_pts = [g["points"] for g in fm["gt"]]
            all_tensors, *_ = build_ir_context_tensors(im, all_gt_pts, crop_w, crop_h)
            return all_tensors[sel_idxs]

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for chosen_objs, m, r_crops in zip(gt_polys_per_frame, gt_meta_per_frame, pool.map(_extract_gt_res_crops, gt_frames_to_read)):
                y_g = np.array([1 if g["label"] == anom_lbl else 0 for g in chosen_objs], dtype=np.int32)
                c_g = np.array([gc.CAUSES.index(g["cause"]) if g["label"] == anom_lbl else -1 for g in chosen_objs], dtype=np.int32)
                res_tr_crops.append(r_crops)
                res_tr_y.append(y_g)
                res_tr_cause.append(c_g)
                res_tr_fold.extend([m["fold"]] * len(chosen_objs))
                res_tr_group.extend([m["split_group"]] * len(chosen_objs))
                res_tr_is_gt.append(np.ones(len(chosen_objs), dtype=np.int32))

        res_crops_all = np.concatenate(res_tr_crops, axis=0)
        res_y_all = np.concatenate(res_tr_y, axis=0)
        res_cause_all = np.concatenate(res_tr_cause, axis=0)
        res_fold_all = np.asarray(res_tr_fold, dtype=np.int32)
        res_group_all = np.asarray(res_tr_group)
        res_is_gt_all = np.concatenate(res_tr_is_gt, axis=0)
        gc.log(f"{mod} ResDefectNet corpus: total={len(res_crops_all)}, pos={int(res_y_all.sum())} (GT+cand)")

        # ---- 2. Train 3-Fold ResDefectNet ----
        res_ckpts = train_resdefectnet(
            mod=mod,
            crops_u8=res_crops_all,
            y=res_y_all,
            cause=res_cause_all,
            fold_arr=res_fold_all,
            group_arr=res_group_all,
            is_gt_arr=res_is_gt_all,
            epochs=7,
            samples_per_epoch=4200,
            refresh=refresh,
        )
        del res_crops_all, res_tr_crops

        # ---- 3. Infer OOF ResDefectNet scores on ALL OOF candidate polygons cleanly in chunks ----
        gc.log(f"{mod} Inferring OOF ResDefectNet on all {offset} candidates...")
        tr_rnet_list = []
        nets_res = {}
        for fk, ck_p in res_ckpts.items():
            rn = ResDefectNet(None)
            rn.load_state_dict(torch.load(ck_p, map_location="cpu", weights_only=False)["state"])
            nets_res[fk] = rn.to(device).eval()

        def _get_res_crops_tr(m):
            polys = oof_polys[m["key"]]
            if not polys:
                return np.empty((0, crop_h, crop_w, 3), dtype=np.uint8)
            im = gc.read_im(m["image"])
            if mod == "EO":
                return np.stack([gc.crop_module_rectified(im, p, crop_w, crop_h, pad=1.02) for p in polys], axis=0)
            tensors, *_ = build_ir_context_tensors(im, polys, crop_w, crop_h)
            return tensors

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0, len(mod_tr_frames), 64):
                chunk_meta = mod_tr_frames[start : start + 64]
                chunk_crops = list(pool.map(_get_res_crops_tr, chunk_meta))
                all_c = np.concatenate([c for c in chunk_crops if len(c)], axis=0) if any(len(c) for c in chunk_crops) else np.empty((0, crop_h, crop_w, 3), dtype=np.uint8)
                all_f = [m["fold"] for m, c in zip(chunk_meta, chunk_crops) for _ in range(len(c))]
                if len(all_c):
                    # Direct batched TTA inference using already loaded nets_res
                    scores_chunk = np.zeros((len(all_c), 8), dtype=np.float32)
                    by_f: dict[int, list[int]] = collections.defaultdict(list)
                    for idx_i, fk in enumerate(all_f):
                        by_f[fk].append(idx_i)
                    with torch.inference_mode():
                        for fk, idxs_f in by_f.items():
                            arr_f = all_c[idxs_f]
                            for s0 in range(0, len(arr_f), 128):
                                sub = arr_f[s0 : s0 + 128]
                                if mod == "EO":
                                    x = (sub[:, :, :, ::-1].astype(np.float32) / 255.0 - _IM_MEAN) / _IM_STD
                                else:
                                    x = sub.astype(np.float32) / 255.0 * 5.0 - 1.5
                                xt = torch.from_numpy(x.transpose(0, 3, 1, 2).copy()).to(device)
                                with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                                    z0, c0 = nets_res[fk](xt)
                                    z1, c1 = nets_res[fk](torch.flip(xt, dims=[-1]))
                                zm = 0.5 * (z0.float() + z1.float())
                                cm = 0.5 * (c0.float() + c1.float())
                                b_sl = idxs_f[s0 : s0 + 128]
                                scores_chunk[b_sl, 0] = zm.cpu().numpy()
                                scores_chunk[b_sl, 1] = torch.sigmoid(zm).cpu().numpy()
                                scores_chunk[b_sl, 2:8] = cm.cpu().numpy()
                    tr_rnet_list.append(scores_chunk)

        # ---- 4. Extract Test features + DefectNet + ThermalNet + ResDefectNet cleanly ----
        gc.log(f"{mod} Extracting Test features ({len(mod_te_frames)} frames)...")
        te_tab_list = []
        te_dnet_list = []
        te_tnet_list = []
        te_rnet_list = []
        te_slices: dict[str, tuple[int, int]] = {}
        te_offset = 0

        te_args = [(m, test_polys[m["key"]]) for m in mod_te_frames]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0, len(te_args), 64):
                chunk_meta = mod_te_frames[start : start + 64]
                chunk_res = list(pool.map(_process_single_frame_cpu, te_args[start : start + 64]))
                for m, res in zip(chunk_meta, chunk_res):
                    polys = test_polys[m["key"]]
                    n = len(polys)
                    te_tab_list.append(res["tab"])
                    te_slices[m["key"]] = (te_offset, te_offset + n)
                    te_offset += n
                    if n > 0:
                        dn = infer_defectnet_crops(dnet_models[mod], res["dnet_crops"], None, device)
                        te_dnet_list.append(dn)
                        if mod == "IR":
                            tm = res["tnet_maps"]
                            t_raw = np.mean([v4t.score(tnet_models[k], tm, device) for k in range(3)], axis=0)
                            t_flp = np.mean([v4t.score(tnet_models[k], tm[:, :, :, ::-1].copy(), device) for k in range(3)], axis=0)
                            te_tnet_list.append(np.column_stack([t_raw, 0.5 * (t_raw + t_flp)]).astype(np.float32))
                        # ResDefectNet 3-fold TTA mean
                        rc = res["res_crops"]
                        r_scores = np.zeros((n, 8), dtype=np.float32)
                        with torch.inference_mode():
                            for s0 in range(0, n, 128):
                                sub = rc[s0 : s0 + 128]
                                if mod == "EO":
                                    x = (sub[:, :, :, ::-1].astype(np.float32) / 255.0 - _IM_MEAN) / _IM_STD
                                else:
                                    x = sub.astype(np.float32) / 255.0 * 5.0 - 1.5
                                xt = torch.from_numpy(x.transpose(0, 3, 1, 2).copy()).to(device)
                                xtf = torch.flip(xt, dims=[-1])
                                zs, cs = [], []
                                with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                                    for k in range(3):
                                        z0, c0 = nets_res[k](xt)
                                        z1, c1 = nets_res[k](xtf)
                                        zs.append(0.5 * (z0.float() + z1.float()))
                                        cs.append(0.5 * (c0.float() + c1.float()))
                                zm = torch.stack(zs).mean(0)
                                cm = torch.stack(cs).mean(0)
                                r_scores[s0 : s0 + 128, 0] = zm.cpu().numpy()
                                r_scores[s0 : s0 + 128, 1] = torch.sigmoid(zm).cpu().numpy()
                                r_scores[s0 : s0 + 128, 2:8] = cm.cpu().numpy()
                        te_rnet_list.append(r_scores)
                    else:
                        te_dnet_list.append(np.empty((0, 8), dtype=np.float32))
                        if mod == "IR":
                            te_tnet_list.append(np.empty((0, 2), dtype=np.float32))
                        te_rnet_list.append(np.empty((0, 8), dtype=np.float32))
                if (start + 64) % 256 == 0 or start + 64 >= len(te_args):
                    gc.log(f"{mod} test feature extract {min(start + 64, len(te_args))}/{len(te_args)}")

        for rn in nets_res.values():
            del rn
        nets_res.clear()
        torch.cuda.empty_cache()

        # Concatenate cleanly and verify alignment
        tr_tab = np.concatenate([a for a in tr_tab_list if len(a)], axis=0)
        te_tab = np.concatenate([a for a in te_tab_list if len(a)], axis=0)
        assert tr_tab.shape[1] == te_tab.shape[1], f"Shape mismatch {tr_tab.shape} vs {te_tab.shape}"

        tr_dnet = np.concatenate([a for a in tr_dnet_list if len(a)], axis=0)
        te_dnet = np.concatenate([a for a in te_dnet_list if len(a)], axis=0)
        tr_rnet = np.concatenate([a for a in tr_rnet_list if len(a)], axis=0)
        te_rnet = np.concatenate([a for a in te_rnet_list if len(a)], axis=0)

        tr_parts = [tr_dnet, tr_rnet, tr_tab]
        te_parts = [te_dnet, te_rnet, te_tab]
        if mod == "IR":
            tr_tnet = np.concatenate([a for a in tr_tnet_list if len(a)], axis=0)
            te_tnet = np.concatenate([a for a in te_tnet_list if len(a)], axis=0)
            tr_parts.insert(2, tr_tnet)
            te_parts.insert(2, te_tnet)

        X_tr = np.concatenate(tr_parts, axis=1).astype(np.float32)
        X_te = np.concatenate(te_parts, axis=1).astype(np.float32)

        # Build aligned per-row train labels/meta
        y_anom = np.concatenate([mt["y_anom"] for mt in tr_match_list], axis=0)
        matched_cause = np.concatenate([mt["matched_cause"] for mt in tr_match_list], axis=0)
        best_anom_iou = np.concatenate([mt["best_anom_iou"] for mt in tr_match_list], axis=0)
        best_any_iou = np.concatenate([mt["best_any_iou"] for mt in tr_match_list], axis=0)
        row_folds = np.concatenate([np.full(len(oof_polys[m["key"]]), m["fold"], dtype=np.int32) for m in mod_tr_frames])
        row_groups = np.concatenate([np.full(len(oof_polys[m["key"]]), m["split_group"]) for m in mod_tr_frames])

        pack = {
            "mod": mod,
            "X_tr": X_tr,
            "X_te": X_te,
            "dnet_tr": tr_dnet,
            "dnet_te": te_dnet,
            "rnet_tr": tr_rnet,
            "rnet_te": te_rnet,
            "tnet_tr": tr_tnet if mod == "IR" else None,
            "tnet_te": te_tnet if mod == "IR" else None,
            "y_anom": y_anom,
            "matched_cause": matched_cause,
            "best_anom_iou": best_anom_iou,
            "best_any_iou": best_any_iou,
            "row_folds": row_folds,
            "row_groups": row_groups,
            "tr_slices": tr_slices,
            "te_slices": te_slices,
            "tr_keys": [m["key"] for m in mod_tr_frames],
            "te_keys": [m["key"] for m in mod_te_frames],
        }
        pkg_path = out_paths[mod]
        with pkg_path.with_suffix(".tmp").open("wb") as f:
            pickle.dump(pack, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(pkg_path.with_suffix(".tmp"), pkg_path)
        gc.log(f"Saved {pkg_path.name}: X_tr={X_tr.shape} pos={int(y_anom.sum())}, X_te={X_te.shape}")

    return out_paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    run_feature_pipeline(refresh=args.refresh, workers=args.workers)
