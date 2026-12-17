"""V8 Step 2: Train 2 Diverse 4-Fold Strict LOGO 1.35x Masked Context Vision Models."""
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
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

CODE_DIR = Path(__file__).resolve().parents[1]
V4_DIR = CODE_DIR / "v4_hotspot"
V6_DIR = CODE_DIR / "v6_hotspot"
V8_DIR = CODE_DIR / "v8_hotspot"
for _p in (str(CODE_DIR), str(V4_DIR), str(V6_DIR), str(V8_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

import gemini_common as gc
import gemini_models as gm
import v4_train_cnn as v4cnn
import v6_score_and_train as v6st
import v8_build_ctx135 as v8b

ART4 = CODE_DIR / "artifacts_v4"
ART8 = CODE_DIR / "artifacts_v8"
ART8.mkdir(parents=True, exist_ok=True)

LOGO_FOLD = v4cnn.LOGO_FOLD
H8, W8 = v8b.H8, v8b.W8
C_LO, C_HI = v8b.C_LO, v8b.C_HI  # -3.0, 12.0
NEUTRAL_C_U8 = int(round((0.0 - C_LO) / (C_HI - C_LO) * 255.0))  # 51

K11 = np.ones((11, 11), dtype=np.uint8)
K21 = np.ones((21, 21), dtype=np.uint8)
YY_GRID = np.arange(H8, dtype=np.float32)[:, None]
XX_GRID = np.arange(W8, dtype=np.float32)[None, :]
GX_NORM = np.linspace(-1.0, 1.0, W8, dtype=np.float32)[None, :]
GY_NORM = np.linspace(-1.0, 1.0, H8, dtype=np.float32)[:, None]


def to_model_tensor_batch(arr_u8: np.ndarray) -> np.ndarray:
    """Exact shared conversion from (B, H, W, 3) uint8 to (B, 3, H, W) float32."""
    ch01 = arr_u8[..., :2].astype(np.float32) / 255.0 * (C_HI - C_LO) + C_LO
    ch01 = np.clip(ch01, -4.0, 12.0) / 3.0
    ch2 = arr_u8[..., 2:3].astype(np.float32) / 255.0
    return np.concatenate([ch01, ch2], axis=-1).transpose(0, 3, 1, 2).copy()


class V8Ctx135Dataset(Dataset):
    """1.35x Masked Context dataset with outer 5-11px neighbor-bleed hard negatives & bright-clip aug."""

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
            if random.random() < 0.55:
                M = cv2.getRotationMatrix2D(
                    (W8 * 0.5, H8 * 0.5),
                    random.uniform(-3.0, 3.0),
                    random.uniform(0.95, 1.05),
                )
                M[0, 2] += random.uniform(-0.03 * W8, 0.03 * W8)
                M[1, 2] += random.uniform(-0.03 * H8, 0.03 * H8)
                ch01_u8 = cv2.warpAffine(
                    arr[:, :, :2], M, (W8, H8),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(NEUTRAL_C_U8, NEUTRAL_C_U8),
                )
                ch2_u8 = cv2.warpAffine(
                    arr[:, :, 2], M, (W8, H8),
                    flags=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0,
                )
                arr = np.dstack([ch01_u8, ch2_u8])

        ch01 = arr[:, :, :2].astype(np.float32) / 255.0 * (C_HI - C_LO) + C_LO
        m_f = arr[:, :, 2].astype(np.float32) / 255.0
        y_val = float(self.y[idx])

        if self.augment:
            m_u8 = (m_f > 0.5).astype(np.uint8)
            # 20% of negatives: compact neighbor-bleed hotspot centered 5-11px strictly outside Target_Mask
            if y_val < 0.5 and random.random() < 0.20 and np.any(m_u8):
                dil_far = cv2.dilate(m_u8, K21)
                dil_near = cv2.dilate(m_u8, K11)
                cand_y, cand_x = np.where((dil_far > 0) & (dil_near == 0))
                if len(cand_y) > 0:
                    p = random.randrange(len(cand_y))
                    cy, cx = float(cand_y[p]), float(cand_x[p])
                    sy = random.uniform(3.0, 6.0)
                    sx = random.uniform(3.0, 6.0)
                    amp = random.uniform(4.0, 9.0)
                    blob = amp * np.exp(-0.5 * (((YY_GRID - cy) / sy) ** 2 + ((XX_GRID - cx) / sx) ** 2))
                    ch01[:, :, 0] += blob
                    ch01[:, :, 1] += blob * random.uniform(0.85, 1.15)

            # 35% bright-column saturation clipping & mild ramp + 15% positive ring super-peak bridge
            if random.random() < 0.35:
                c_cap = random.uniform(2.4, 6.0)
                ch01 = np.minimum(ch01, c_cap)
                ramp = (random.gauss(0.0, 0.22) * GX_NORM + random.gauss(0.0, 0.22) * GY_NORM)[:, :, None]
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
                        ch01[:, :, ch] += random.uniform(-0.4, 0.4) * GX_NORM + random.uniform(-0.4, 0.4) * GY_NORM

        ch01 = np.clip(ch01, -4.0, 12.0) / 3.0
        x = np.concatenate([ch01, m_f[:, :, None]], axis=-1).transpose(2, 0, 1).astype(np.float32)
        return torch.from_numpy(x), y_val, int(self.cause[idx])


@torch.no_grad()
def infer_ctx135_loader(net: nn.Module, loader: DataLoader, device: str) -> tuple[np.ndarray, np.ndarray]:
    """2-way horizontal flip TTA inference matching V6/V7 and V8Ctx135Dataset preprocessing."""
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


@torch.no_grad()
def infer_ctx135_array(net: nn.Module, tens_u8: np.ndarray, device: str, batch_size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """2-way horizontal flip TTA inference directly on uint8 (N, 160, 112, 3) array."""
    net.eval()
    zs, cs = [], []
    with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
        for i in range(0, len(tens_u8), batch_size):
            x = to_model_tensor_batch(tens_u8[i : i + batch_size])
            xt = torch.from_numpy(x).to(device)
            z0, c0 = net(xt)
            z1, c1 = net(torch.flip(xt, dims=[-1]))
            zs.append((0.5 * (z0.float() + z1.float())).cpu().numpy())
            cs.append((0.5 * (c0.float() + c1.float())).cpu().numpy())
    return np.concatenate(zs, axis=0), np.concatenate(cs, axis=0)


def _compute_color_diagnostics(
    z_col: np.ndarray,
    col_idx: np.ndarray,
    g_med_col: np.ndarray,
    n_te: int,
    strict_tracks: list[list[int]],
    wide_tracks: list[list[int]],
) -> dict[str, Any]:
    q50 = float(np.percentile(z_col, 50.0))
    q92 = float(np.percentile(z_col, 92.0))
    zn = (z_col - q50) / max(q92 - q50, 0.25)
    p = 1.0 / (1.0 + np.exp(-np.clip((zn - 1.55) * 1.15, -20.0, 20.0)))

    full = np.zeros(n_te, dtype=np.float32)
    full[col_idx] = p
    ts, _ = gm._compute_loo_track_means(full, strict_tracks, wide_tracks)

    has_t = np.zeros(n_te, dtype=bool)
    for gl in strict_tracks:
        if len(gl) > 1:
            has_t[gl] = True
    hc = has_t[col_idx]
    trk_corr = float(np.corrcoef(p[hc], ts[col_idx][hc])[0, 1]) if int(hc.sum()) >= 20 else 0.0

    top1200_idx = np.argsort(z_col)[-1200:]
    in_top1200 = np.zeros(n_te, dtype=bool)
    in_top1200[col_idx[top1200_idx]] = True
    ts_top1200, _ = gm._compute_loo_track_means(in_top1200.astype(np.float32), strict_tracks, wide_tracks)
    top_hc = in_top1200[col_idx] & hc
    strict_trk_agree = float(ts_top1200[col_idx][top_hc].mean()) if int(top_hc.sum()) > 0 else 0.0

    sel_top = np.zeros(len(z_col), dtype=bool)
    sel_top[top1200_idx] = True
    g_bins = [(0, 110), (110, 145), (145, 175), (175, 200), (200, 220), (220, 260)]
    g_dens = []
    for lo, hi in g_bins:
        gm_k = (g_med_col >= lo) & (g_med_col < hi)
        g_dens.append(round(100.0 * float((sel_top & gm_k).sum()) / max(int(gm_k.sum()), 1), 1))

    return {
        "trk_corr": trk_corr,
        "strict_trk_agree": strict_trk_agree,
        "g_dens_top1200": g_dens,
    }


def train_ctx135_model(
    tag: str,
    backbone_name: str,
    ckpt_prefix: str,
    epochs: int,
    lr_backbone: float,
    lr_head: float,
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
    y_val: np.ndarray,
    val_fold_logo: np.ndarray,
    col_idx: np.ndarray,
    g_med_col: np.ndarray,
    te_slices: dict[str, tuple[int, int]],
    te_keys: list[str],
    strict_tracks: list[list[int]],
    wide_tracks: list[list[int]],
    device: str,
    refresh: bool,
) -> dict[str, Any]:
    t0 = time.time()
    samples_per_epoch = 5600
    oof_z = np.zeros(len(y), dtype=np.float32)
    oof_z_cal = np.zeros(len(y), dtype=np.float32)
    oof_c = np.zeros((len(y), len(gc.IR_CAUSES)), dtype=np.float32)
    te_z = np.zeros(len(tensors_te), dtype=np.float32)
    te_z_cal = np.zeros(len(tensors_te), dtype=np.float32)
    te_c = np.zeros((len(tensors_te), len(gc.IR_CAUSES)), dtype=np.float32)
    val_z = np.zeros(len(val_tens), dtype=np.float32)

    for fold in range(4):
        ckpt_path = ART8 / f"{ckpt_prefix}_fold{fold}.pt"
        tr_idx = np.flatnonzero(fold_logo != fold)
        va_idx = np.flatnonzero(fold_logo == fold)
        va_ds = V8Ctx135Dataset(tensors_tr, y, cause_local, va_idx, augment=False)
        va_loader = DataLoader(va_ds, batch_size=128, num_workers=0, pin_memory=(device == "cuda"))

        if ckpt_path.exists() and not refresh:
            gc.log(f"[{tag}] Reusing {ckpt_path.name}")
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            net = v4cnn.V4VisionNet(ck.get("backbone", backbone_name), pretrained=False).to(device)
            net.load_state_dict({k: v.float() for k, v in ck["state"].items()})
        else:
            v6st.seed_all(seed_base + fold * 71)
            weights = v4cnn.build_group_balanced_weights(tr_idx, y, grp, hard_neg_all)

            tr_ds = V8Ctx135Dataset(tensors_tr, y, cause_local, tr_idx, augment=True)
            net = v4cnn.V4VisionNet(backbone_name, pretrained=True).to(device)
            opt = torch.optim.AdamW(
                [
                    {"params": net.backbone.parameters(), "lr": lr_backbone},
                    {"params": list(net.binary.parameters()) + list(net.cause.parameters()), "lr": lr_head},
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
                    generator=torch.Generator().manual_seed(seed_base + fold * 199 + ep),
                )
                tr_loader = DataLoader(
                    tr_ds, batch_size=batch_size, sampler=sampler,
                    num_workers=0, pin_memory=(device == "cuda"), drop_last=True,
                )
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
                va_z, _ = infer_ctx135_loader(net, va_loader, device)
                ap = float(average_precision_score(y[va_idx], va_z))
                pos_gs = [g for g in ("G01", "G02", "G03", "G04") if np.any(grp[va_idx] == g)]
                pg_str = " ".join(f"{g}={average_precision_score(y[va_idx][grp[va_idx]==g], va_z[grp[va_idx]==g]):.4f}" for g in pos_gs)
                gc.log(f"[{tag} F{fold}] ep={ep+1}/{epochs} loss={ep_loss/len(tr_loader):.4f} val_AP={ap:.4f} ({pg_str})")
                if ap > best_ap:
                    best_ap = ap
                    best_ep = ep + 1
                    best_state = {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for k, v in net.state_dict().items()}

            assert best_state is not None
            net.load_state_dict({k: v.float() for k, v in best_state.items()})
            tmp = ckpt_path.with_suffix(".tmp")
            torch.save({"state": best_state, "best_ap": best_ap, "best_ep": best_ep, "fold": fold, "backbone": backbone_name}, tmp)
            os.replace(tmp, ckpt_path)
            gc.log(f"[{tag} F{fold}] Saved {ckpt_path.name} (best_ep={best_ep}, val_AP={best_ap:.4f}, {time.time()-t_f:.1f}s)")

        # Leak-free negative-tail calibration on 4,000 train negatives
        tr_neg_idx = tr_idx[y[tr_idx] < 0.5]
        rng = np.random.RandomState(seed_base + fold)
        cal_idx = rng.choice(tr_neg_idx, size=min(4000, len(tr_neg_idx)), replace=False)
        cal_ds = V8Ctx135Dataset(tensors_tr, y, cause_local, cal_idx, augment=False)
        cal_loader = DataLoader(cal_ds, batch_size=128, num_workers=0, pin_memory=(device == "cuda"))
        z_tr_neg, _ = infer_ctx135_loader(net, cal_loader, device)
        q50 = float(np.median(z_tr_neg))
        q99 = float(np.percentile(z_tr_neg, 99.0))
        scale = max(q99 - q50, 0.5)

        fz, fc = infer_ctx135_loader(net, va_loader, device)
        oof_z[va_idx] = fz
        oof_z_cal[va_idx] = (fz - q50) / scale
        oof_c[va_idx] = fc

        tz, tc = infer_ctx135_array(net, tensors_te, device, batch_size=128)
        te_z += tz / 4.0
        te_z_cal += ((tz - q50) / scale) / 4.0
        te_c += tc / 4.0

        vm = np.flatnonzero(val_fold_logo == fold)
        if len(vm) > 0:
            vz, _ = infer_ctx135_array(net, val_tens[vm], device, batch_size=128)
            val_z[vm] = vz

        gc.log(f"[{tag} F{fold}] cal q50={q50:.2f}, q99={q99:.2f}, sc={scale:.2f} | fold_AP={average_precision_score(y[va_idx], fz):.4f}")
        del net
        torch.cuda.empty_cache()

    val_z_cal = v6st._calibrate_val_per_fold(val_z, y_val, val_fold_logo)
    logo_ap = float(average_precision_score(y, oof_z_cal))
    per_group_ap = {g: round(float(average_precision_score(y[grp == g], oof_z_cal[grp == g])), 4) for g in ("G01", "G02", "G03", "G04")}
    f1, pr, rc, ib_ap = v6st._best_f1(y_val, val_z_cal)

    adj_neg_z = oof_z_cal[adj_to_pos & (y == 0)]
    pos_z = oof_z_cal[y == 1]
    col_z = te_z[col_idx]
    col_c = te_c[col_idx]
    cdiag = _compute_color_diagnostics(col_z, col_idx, g_med_col, len(tensors_te), strict_tracks, wide_tracks)

    row_to_frame = np.empty(len(tensors_te), dtype=object)
    for k, (s, e) in te_slices.items():
        row_to_frame[s:e] = k
    parent = {k: k for k in te_keys}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for grp_l in wide_tracks:
        if len(grp_l) > 1:
            fs = list({row_to_frame[i] for i in grp_l})
            for jj in range(1, len(fs)):
                ra, rb = find(fs[0]), find(fs[jj])
                if ra != rb:
                    parent[ra] = rb
    comps = collections.defaultdict(list)
    for k in te_keys:
        comps[find(k)].append(k)
    c00_keys = comps[find("test/IR/image/test_009.jpg")]
    c07_keys = comps[find("test/IR/image/test_021.jpg")]
    comp00_max = max(float(te_z_cal[te_slices[k][0] : te_slices[k][1]].max()) for k in c00_keys if te_slices[k][1] > te_slices[k][0])
    comp07_max = max(float(te_z_cal[te_slices[k][0] : te_slices[k][1]].max()) for k in c07_keys if te_slices[k][1] > te_slices[k][0])
    s223, e223 = te_slices["test/IR/image/test_223.jpg"]
    s469, e469 = te_slices["test/IR/image/test_469.jpg"]
    z223 = float(te_z_cal[s223:e223].max()) if e223 > s223 else -9.0
    z469 = float(te_z_cal[s469:e469].max()) if e469 > s469 else -9.0

    gc.log(f"\n[{tag}] STRICT 4-FOLD CLEAN LOGO AP = {logo_ap:.4f} | per_group = {per_group_ap}")
    gc.log(
        f"[{tag}] adj_to_pos_neg(n={len(adj_neg_z)}) mean={adj_neg_z.mean():.2f} p95={np.percentile(adj_neg_z, 95):.2f} p99={np.percentile(adj_neg_z, 99):.2f} "
        f"| POS(n={len(pos_z)}) mean={pos_z.mean():.2f} p10={np.percentile(pos_z, 10):.2f} p50={np.median(pos_z):.2f}"
    )
    gc.log(
        f"[{tag}] SynVal AP={ib_ap:.4f} bestF1={f1:.4f} (P={pr:.4f}, R={rc:.4f}) | "
        f"Test_COL trk_corr={cdiag['trk_corr']:.4f}, Top1200 strict_trk_agree={cdiag['strict_trk_agree']:.4f}, g_bins%={cdiag['g_dens_top1200']}"
    )
    gc.log(
        f"[{tag}] MONO Wide cal_z: Comp00_max={comp00_max:.2f} vs Comp07_max={comp07_max:.2f} (test_223={z223:.2f}, test_469={z469:.2f}) in {time.time()-t0:.1f}s\n"
    )

    return {
        "oof_z": oof_z, "oof_z_cal": oof_z_cal, "oof_cause": oof_c,
        "te_z": te_z, "te_z_cal": te_z_cal, "te_cause": te_c,
        "val_z": val_z, "val_z_cal": val_z_cal,
        "col_z": col_z, "col_c": col_c,
        "logo_ap": logo_ap, "per_group_ap": per_group_ap,
        "ironbow_val_ap": ib_ap, "ironbow_val_f1": f1,
        "col_diag": cdiag,
        "mono_diag": {"comp00_max": comp00_max, "comp07_max": comp07_max, "z223": z223, "z469": z469},
    }


def main(refresh: bool = False) -> dict[str, Any]:
    out_path = ART8 / "v8_model_preds.pkl"
    if out_path.exists() and not refresh:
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
    with (ART8 / "v8_ctx135_meta.pkl").open("rb") as f:
        meta = pickle.load(f)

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
    adj_to_pos = meta["adj_to_pos"].astype(bool)
    hard_neg_all = hard_neg | adj_to_pos

    y_val = meta["y_val"].astype(np.int32)
    val_fold_logo = np.array([LOGO_FOLD[str(g)] for g in meta["groups_val"]], dtype=np.int32)
    col_idx = meta["col_idx"]
    g_med_col = meta["te_diag"]["g_med"][col_idx]
    g_ir = graphs["IR"]

    gc.log("=== Model 1: V8-Ctx135-ConvNeXt-Tiny (convnext_tiny.in12k_ft_in1k) ===")
    m_cnx = train_ctx135_model(
        tag="V8-Ctx135-Cnx",
        backbone_name="convnext_tiny.in12k_ft_in1k",
        ckpt_prefix="v8_ctx135_cnx",
        epochs=8,
        lr_backbone=1.2e-4,
        lr_head=5.0e-4,
        batch_size=48,
        seed_base=20261208,
        tensors_tr=tensors_tr, tensors_te=tensors_te, val_tens=val_tens,
        y=y, cause_local=cause_local, grp=grp, fold_logo=fold_logo,
        hard_neg_all=hard_neg_all, adj_to_pos=adj_to_pos,
        y_val=y_val, val_fold_logo=val_fold_logo,
        col_idx=col_idx, g_med_col=g_med_col,
        te_slices=pack_ir["te_slices"], te_keys=pack_ir["te_keys"],
        strict_tracks=g_ir["te_tracks_strict"], wide_tracks=g_ir["te_tracks_wide"],
        device=device, refresh=refresh,
    )

    gc.log("=== Model 2: V8-Ctx135-EfficientNet-B2 (efficientnet_b2.ra_in1k) ===")
    try:
        import timm
        _ = timm.create_model("efficientnet_b2.ra_in1k", pretrained=True, num_classes=0)
        eff_name = "efficientnet_b2.ra_in1k"
        eff_prefix = "v8_ctx135_effb2"
        eff_lrs = (2.5e-4, 8.0e-4)
    except Exception as exc:
        gc.log(f"efficientnet_b2 load failed ({exc}), falling back to resnet34.a1_in1k")
        eff_name = "resnet34.a1_in1k"
        eff_prefix = "v8_ctx135_effb2"
        eff_lrs = (2.0e-4, 6.0e-4)

    m_eff = train_ctx135_model(
        tag="V8-Ctx135-EffB2",
        backbone_name=eff_name,
        ckpt_prefix=eff_prefix,
        epochs=10,
        lr_backbone=eff_lrs[0],
        lr_head=eff_lrs[1],
        batch_size=64,
        seed_base=20261219,
        tensors_tr=tensors_tr, tensors_te=tensors_te, val_tens=val_tens,
        y=y, cause_local=cause_local, grp=grp, fold_logo=fold_logo,
        hard_neg_all=hard_neg_all, adj_to_pos=adj_to_pos,
        y_val=y_val, val_fold_logo=val_fold_logo,
        col_idx=col_idx, g_med_col=g_med_col,
        te_slices=pack_ir["te_slices"], te_keys=pack_ir["te_keys"],
        strict_tracks=g_ir["te_tracks_strict"], wide_tracks=g_ir["te_tracks_wide"],
        device=device, refresh=refresh,
    )

    out = {"v8_ctx135_cnx": m_cnx, "v8_ctx135_effb2": m_eff, "eff_backbone": eff_name}
    tmp = out_path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, out_path)
    gc.log(f"V8 Step 2 finished cleanly in {time.time()-t0:.1f}s -> {out_path}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    main(refresh=args.refresh)
