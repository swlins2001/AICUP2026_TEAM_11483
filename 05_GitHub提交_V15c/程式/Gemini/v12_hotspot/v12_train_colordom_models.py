"""V12 Step 3: Train Two Diverse 4-Fold LOGO Dual-Pool COLOR-Domain-Matched Models (v12_cdom_cnx, v12_cdom_effb2)."""
from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCH_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache", "torch"))

import argparse
import glob
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

CODE_DIR = Path(__file__).resolve().parents[1]
V4_DIR = CODE_DIR / "v4_hotspot"
V8_DIR = CODE_DIR / "v8_hotspot"
V11_DIR = CODE_DIR / "v11_hotspot"
V12_DIR = CODE_DIR / "v12_hotspot"
for _p in (str(CODE_DIR), str(V4_DIR), str(V8_DIR), str(V11_DIR), str(V12_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

import gemini_common as gc
import v4_train_fusion as v4tf
import v8_build_ctx135 as v8b
import v12_build_colordom_data as v12d

ART4 = CODE_DIR / "artifacts_v4"
ART8 = CODE_DIR / "artifacts_v8"
ART11 = CODE_DIR / "artifacts_v11"
ART12 = CODE_DIR / "artifacts_v12"
ART12.mkdir(parents=True, exist_ok=True)

CAUSE_TO_IDX = {"hotspot_internal": 0, "hotspot_string": 1, "hotspot_module": 2, "hotspot_cell": 3}
H8, W8 = 160, 112


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class DualPoolColorDomNet(nn.Module):
    """6-Channel Backbone with Mask-Aware Inside/Outside Dual-Pooling Head."""

    def __init__(self, arch_name: str, pretrained: bool = True, drop_rate: float = 0.25) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            arch_name,
            pretrained=pretrained,
            in_chans=6,
            features_only=True,
            out_indices=(-1,),
            drop_path_rate=0.15 if "convnext" in arch_name else 0.10,
        )
        c_dim = int(self.backbone.feature_info.channels()[-1])
        self.norm = nn.LayerNorm(4 * c_dim)
        self.drop = nn.Dropout(drop_rate)
        self.head_bin = nn.Linear(4 * c_dim, 1)
        self.head_cause = nn.Linear(4 * c_dim, 4)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, 6, 160, 112) in uint8 [0..255] converted to float on GPU
        x_in = x[:, :5].float().mul_(1.0 / 255.0).sub_(0.5).mul_(4.0)
        m_ch = x[:, 5:6].float().mul_(1.0 / 255.0)
        x6 = torch.cat([x_in, m_ch], dim=1)

        feat = self.backbone(x6)[-1]  # (B, C, hf, wf)
        # Upsample semantic feature map to (16, 11) so Ch5 inside/outside separation is spatially sharp!
        feat_hi = F.interpolate(feat, size=(16, 11), mode="bilinear", align_corners=False)

        m_raw = (x[:, 5:6].float() > 127.0).float()
        m_in = (F.interpolate(m_raw, size=(16, 11), mode="area") >= 0.45).float()
        # Safe fallback if polygon tiny
        empty_in = (m_in.sum(dim=(-2, -1), keepdim=True) < 1.0)
        if empty_in.any():
            m_fb = (F.interpolate(m_raw, size=(16, 11), mode="bilinear", align_corners=False) > 0.15).float()
            m_in = torch.where(empty_in, m_fb, m_in)
        m_out = 1.0 - m_in

        in_cnt = m_in.sum(dim=(-2, -1)).clamp(min=1.0)
        in_avg = (feat_hi * m_in).sum(dim=(-2, -1)) / in_cnt
        in_max = feat_hi.masked_fill(m_in < 0.5, -1e4).amax(dim=(-2, -1))
        out_max = feat_hi.masked_fill(m_out < 0.5, -1e4).amax(dim=(-2, -1))
        # Clamp extreme -1e4 if m_out happens to be empty
        has_out = (m_out.sum(dim=(-2, -1)) >= 1.0)
        out_max = torch.where(has_out, out_max, in_avg)

        emb = torch.cat([in_avg, in_max, out_max, in_max - out_max], dim=1)
        emb = self.drop(self.norm(emb.float()))
        return self.head_bin(emb).squeeze(-1), self.head_cause(emb)


class V12TrainDataset(Dataset):
    """On-the-fly COLOR-domain physics augmentation balanced by real MONO & synthetic COLOR profiles."""

    def __init__(
        self,
        c6_tr: np.ndarray,
        pos_idx: np.ndarray,
        neg_idx: np.ndarray,
        adj_neg_mask: np.ndarray,
        cause_arr: np.ndarray,
        gt_bank_fold: list[dict[str, Any]],
        samples_per_epoch: int,
        seed: int = 100,
    ) -> None:
        self.c6 = c6_tr
        self.pos_idx = pos_idx
        self.neg_idx = neg_idx
        self.cause_arr = cause_arr
        self.gt_bank = gt_bank_fold
        self.n = samples_per_epoch
        self.rng = np.random.default_rng(seed)

        neg_w = np.where(adj_neg_mask[neg_idx], 3.0, 1.0).astype(np.float64)
        self.neg_p = neg_w / neg_w.sum()
        self.items: list[tuple[int, int, str]] = []
        self.resample()

    def resample(self) -> None:
        # 40% positives (18% clean real, 22% COLOR-domain positives) + 60% negatives (27% clean, 21% smooth-grad yellow, 12% bleed)
        n_pos_real = int(round(self.n * 0.18))
        n_pos_cdom = int(round(self.n * 0.22))
        n_neg_clean = int(round(self.n * 0.27))
        n_neg_grad = int(round(self.n * 0.21))
        n_neg_bleed = self.n - n_pos_real - n_pos_cdom - n_neg_clean - n_neg_grad

        items: list[tuple[int, int, str]] = []
        for gi in self.rng.choice(self.pos_idx, n_pos_real, replace=True):
            items.append((int(gi), 1, "pos_real"))
        kinds = ["synth_dot", "synth_dot", "synth_r8", "synth_r8", "real_gt", "real_gt", "synth_cell"]
        for gi in self.rng.choice(self.neg_idx, n_pos_cdom, replace=True):
            items.append((int(gi), 1, "cdom_" + str(self.rng.choice(kinds))))
        for gi in self.rng.choice(self.neg_idx, n_neg_clean, replace=True, p=self.neg_p):
            items.append((int(gi), 0, "neg_clean"))
        for gi in self.rng.choice(self.neg_idx, n_neg_grad, replace=True, p=self.neg_p):
            items.append((int(gi), 0, "neg_grad"))
        for gi in self.rng.choice(self.neg_idx, n_neg_bleed, replace=True, p=self.neg_p):
            items.append((int(gi), 0, "neg_bleed_" + str(self.rng.choice(["synth_dot", "synth_r8", "real_gt"]))))

        self.rng.shuffle(items)
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gi, y_bin, mode = self.items[idx]
        x = np.array(self.c6[gi], copy=True)
        c_lbl = int(self.cause_arr[gi]) if mode == "pos_real" else -1

        if mode == "pos_real":
            # Mild domain brightness jitter on 35% of real positives so high-bg COLOR positives calibrate well
            if self.rng.random() < 0.35:
                sh = float(self.rng.uniform(-25.0, 45.0))
                fg = x[:, :, 0] > 5
                x[:, :, 0] = np.where(fg, np.clip(x[:, :, 0].astype(np.float32) + sh, 10, 255), 0).astype(np.uint8)
        elif mode.startswith("cdom_"):
            kind = mode[len("cdom_"):]
            x = v12d.paste_synth_anomaly(x, kind, self.rng, self.gt_bank, inside=True)
        elif mode == "neg_grad":
            x = v12d.make_smooth_grad_yellow_neg(x, self.rng)
        elif mode.startswith("neg_bleed_"):
            kind = mode[len("neg_bleed_"):]
            x = v12d.paste_synth_anomaly(x, kind, self.rng, self.gt_bank, inside=False)

        # Geometric D4 flips + small shift (shared across all 6 channels!)
        if self.rng.random() < 0.5:
            x = np.ascontiguousarray(x[:, ::-1, :])
        if self.rng.random() < 0.5:
            x = np.ascontiguousarray(x[::-1, :, :])
        if self.rng.random() < 0.35:
            dx = int(self.rng.integers(-4, 5))
            dy = int(self.rng.integers(-5, 6))
            if dx != 0 or dy != 0:
                M_sh = np.float32([[1, 0, dx], [0, 1, dy]])
                x = cv2.warpAffine(x, M_sh, (W8, H8), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)

        xt = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))  # (6, 160, 112) uint8
        return xt, torch.tensor(float(y_bin), dtype=torch.float32), torch.tensor(c_lbl, dtype=torch.long)


class V12InferDataset(Dataset):
    def __init__(self, c6_arr: np.ndarray, indices: np.ndarray | None = None) -> None:
        self.arr = c6_arr
        self.idx = indices if indices is not None else np.arange(len(c6_arr), dtype=np.int64)

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, i: int) -> torch.Tensor:
        x = np.array(self.arr[int(self.idx[i])], copy=False).transpose(2, 0, 1)
        return torch.from_numpy(np.ascontiguousarray(x))


@torch.no_grad()
def predict_4x_tta(model: nn.Module, c6_arr: np.ndarray, indices: np.ndarray | None = None, batch_size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    ds = V12InferDataset(c6_arr, indices)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    bz_all, cz_all = [], []
    for xb in dl:
        xb = xb.cuda(non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            b0, c0 = model(xb)
            b1, c1 = model(torch.flip(xb, dims=[3]))
            b2, c2 = model(torch.flip(xb, dims=[2]))
            b3, c3 = model(torch.flip(xb, dims=[2, 3]))
            bz = 0.25 * (b0 + b1 + b2 + b3)
            cz = 0.25 * (c0 + c1 + c2 + c3)
        bz_all.append(bz.float().cpu().numpy())
        cz_all.append(cz.float().cpu().numpy())
    return np.concatenate(bz_all, axis=0), np.concatenate(cz_all, axis=0)


def train_model_4fold(
    short_name: str,
    arch_name: str,
    epochs: int = 10,
    samples_per_epoch: int = 4800,
    batch_size: int = 48,
    lr_bb: float = 1.2e-4,
    refresh: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    pred_p = ART12 / f"{short_name}_preds.pkl"
    if not refresh and pred_p.exists():
        gc.log(f"[{short_name}] Reusing cached predictions -> {pred_p}")
        with pred_p.open("rb") as f:
            return pickle.load(f)

    ds_idx = gc.load_dataset_index()
    with (ART11 / "v11_frame_index.pkl").open("rb") as f:
        idx = pickle.load(f)
    with (ART11 / "v11_real_gt_bank.pkl").open("rb") as f:
        gt_bank = pickle.load(f)
    with (gc.ART_DIR / "oof_polygons_v1.pkl").open("rb") as f:
        oof_polys = pickle.load(f)
    with (gc.ART_DIR / "features_IR_v1.pkl").open("rb") as f:
        pack_ir = pickle.load(f)
    with (ART8 / "v8_ctx135_meta.pkl").open("rb") as f:
        meta8 = pickle.load(f)
    with (ART12 / "v12_c6_meta.pkl").open("rb") as f:
        c6_meta = pickle.load(f)

    c6_tr = np.load(ART12 / "v12_c6_tr.npy", mmap_mode="r")
    c6_te = np.load(ART12 / "v12_c6_te.npy", mmap_mode="r")
    c6_sv = np.load(ART12 / "v12_c6_synval.npy", mmap_mode="r")

    y_anom = pack_ir["y_anom"].astype(np.int32)
    grp = pack_ir["row_groups"]
    fold_logo = np.array([v4tf.LOGO_FOLD[str(g)] for g in grp], dtype=np.int32)
    matched_cause = pack_ir["matched_cause"]
    cause_arr = np.array([CAUSE_TO_IDX.get(str(c), -1) for c in matched_cause], dtype=np.int64)
    adj_neg_mask = v8b.compute_train_adj_to_pos(idx["tr_keys"], idx["tr_slices"], oof_polys, y_anom)

    N_tr, N_te, N_sv = len(c6_tr), len(c6_te), len(c6_sv)
    oof_z = np.zeros(N_tr, dtype=np.float32)
    oof_z_cal = np.zeros(N_tr, dtype=np.float32)
    oof_cause = np.zeros((N_tr, 4), dtype=np.float32)
    te_z_folds = np.zeros((4, N_te), dtype=np.float32)
    te_z_cal_folds = np.zeros((4, N_te), dtype=np.float32)
    te_cause_folds = np.zeros((4, N_te, 4), dtype=np.float32)
    sv_z_folds = np.zeros((4, N_sv), dtype=np.float32)

    col_idx = meta8["col_idx"]

    for f_id in range(4):
        tf0 = time.time()
        _seed_everything(1200 + f_id + (100 if "eff" in short_name else 0))
        ckpt_p = ART12 / f"{short_name}_fold{f_id}.pt"
        va_idx = np.where(fold_logo == f_id)[0]
        tr_idx = np.where(fold_logo != f_id)[0]
        pos_idx = tr_idx[y_anom[tr_idx] == 1]
        neg_idx = tr_idx[y_anom[tr_idx] == 0]
        gt_bank_f = [x for x in gt_bank if int(x["fold_logo"]) != f_id]

        model = DualPoolColorDomNet(arch_name, pretrained=True).cuda()

        if ckpt_p.exists() and not refresh:
            sd = torch.load(ckpt_p, map_location="cuda", weights_only=True)
            model.load_state_dict(sd)
            gc.log(f"  [{short_name} F{f_id}] Loaded existing checkpoint")
        else:
            train_ds = V12TrainDataset(c6_tr, pos_idx, neg_idx, adj_neg_mask, cause_arr, gt_bank_f, samples_per_epoch, seed=2026 + f_id)
            train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)

            bb_params = [p for p in model.backbone.parameters() if p.requires_grad]
            hd_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
            opt = torch.optim.AdamW([
                {"params": bb_params, "lr": lr_bb},
                {"params": hd_params, "lr": lr_bb * 5.0},
            ], weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-6)
            scaler = torch.amp.GradScaler("cuda")
            bce = nn.BCEWithLogitsLoss()
            ce = nn.CrossEntropyLoss()

            for ep in range(epochs):
                model.train()
                train_ds.resample()
                tot_loss, n_steps = 0.0, 0
                for xb, yb, cb in train_dl:
                    xb = xb.cuda(non_blocking=True)
                    yb = yb.cuda(non_blocking=True)
                    cb = cb.cuda(non_blocking=True)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        bz, cz = model(xb)
                        loss = bce(bz, yb)
                        valid_c = cb >= 0
                        if valid_c.any():
                            loss = loss + 0.20 * ce(cz[valid_c], cb[valid_c])
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    scaler.step(opt)
                    scaler.update()
                    tot_loss += float(loss.item())
                    n_steps += 1
                sched.step()
                gc.log(f"  [{short_name} F{f_id}] ep {ep+1:2d}/{epochs} loss={tot_loss/max(n_steps,1):.4f} ({time.time()-tf0:.1f}s)")

            torch.save(model.state_dict(), ckpt_p)

        # Inference 4x TTA on OOF fold, Test, and SynVal-ColorGrad
        va_bz, va_cz = predict_4x_tta(model, c6_tr, va_idx)
        te_bz, te_cz = predict_4x_tta(model, c6_te, None)
        sv_bz, _ = predict_4x_tta(model, c6_sv, None)

        # Calibrate by holdout negative (q50, q99) just like V8
        va_neg = va_bz[y_anom[va_idx] == 0]
        q50 = float(np.median(va_neg))
        q99 = float(np.percentile(va_neg, 99.0))
        sc = max(q99 - q50, 0.5)

        oof_z[va_idx] = va_bz
        oof_z_cal[va_idx] = (va_bz - q50) / sc
        oof_cause[va_idx] = va_cz
        te_z_folds[f_id] = te_bz
        te_z_cal_folds[f_id] = (te_bz - q50) / sc
        te_cause_folds[f_id] = te_cz
        sv_z_folds[f_id] = sv_bz

        ap_f = float(average_precision_score(y_anom[va_idx], va_bz))
        ap_sv_f = float(average_precision_score(c6_meta["synval_y"], sv_bz))
        gc.log(f"  [{short_name} F{f_id} DONE {time.time()-tf0:.1f}s] OOF_AP={ap_f:.4f} (q50={q50:+.2f},q99={q99:+.2f}) | SynVal_AP={ap_sv_f:.4f}")

        del model
        torch.cuda.empty_cache()

    te_z = te_z_folds.mean(axis=0).astype(np.float32)
    te_z_cal = te_z_cal_folds.mean(axis=0).astype(np.float32)
    te_cause = te_cause_folds.mean(axis=0).astype(np.float32)
    sv_z = sv_z_folds.mean(axis=0).astype(np.float32)
    sv_z_f2 = sv_z_folds[2].astype(np.float32)  # 100% unseen Fold 2 (G02/G06/G09/G12) leakage-free!

    out = {
        "short_name": short_name,
        "arch_name": arch_name,
        "oof_z": oof_z,
        "oof_z_cal": oof_z_cal,
        "oof_cause": oof_cause,
        "te_z": te_z,
        "te_z_cal": te_z_cal,
        "te_cause": te_cause,
        "col_z": te_z[col_idx],
        "col_z_cal": te_z_cal[col_idx],
        "synval_z": sv_z,
        "synval_z_f2": sv_z_f2,
    }
    with pred_p.with_suffix(".tmp").open("wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(pred_p.with_suffix(".tmp"), pred_p)
    gc.log(f"[{short_name}] ALL 4 FOLDS SAVED ({time.time()-t0:.1f}s)")
    return out


def verify_step3_gate(preds: dict[str, dict[str, Any]]) -> None:
    """Comprehensive Step 3 Verification Gate: LOGO group APs, SynVal-ColorGrad AP, V12 Track Corr and LB AUCs (diagnostics only)."""
    with (ART12 / "v12_c6_meta.pkl").open("rb") as f:
        c6m = pickle.load(f)
    with (ART12 / "v12_clean_color_tracks.pkl").open("rb") as f:
        ctrk12 = pickle.load(f)
    with (ART8 / "v8_ctx135_meta.pkl").open("rb") as f:
        meta8 = pickle.load(f)

    y_anom = c6m["y_anom"].astype(np.int32)
    grp = c6m["row_groups"]
    te_slices = c6m["te_slices"]
    te_keys = c6m["te_keys"]
    col_idx = meta8["col_idx"]
    col_pos = {int(g): p for p, g in enumerate(col_idx)}
    sv_y = c6m["synval_y"]
    sv_sub = c6m["synval_sub"]

    def _load_m(pat: str) -> np.ndarray:
        p = sorted(glob.glob(str(gc.OUT_DIR / pat)))[-1]
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        m = np.zeros(len(c6m["col_te"]), dtype=bool)
        for k in te_keys:
            a, _ = te_slices[k]
            for j, o in enumerate(d[k]):
                if o["label"] == "hotspot":
                    m[a + j] = True
        return m

    m6, m7, m8, m9 = [_load_m(p) for p in ("summit_v6_*_v6.json", "summit_v7_*1639*_v7.json", "summit_v8_*_v8.json", "summit_v9_*_v9.json")]
    b_sets = [
        ("V7vV6", (m7 & ~m6)[col_idx], (m6 & ~m7)[col_idx]),
        ("V8vV7", (m8 & ~m7)[col_idx], (m7 & ~m8)[col_idx]),
        ("V8vV9", (m8 & ~m9)[col_idx], (m9 & ~m8)[col_idx]),
    ]

    # Clean track pairs for V12 COLOR track correlation
    tr_a, tr_b = [], []
    for t in ctrk12["tracks_color_v12"]:
        for i in range(len(t)):
            for j in range(i + 1, len(t)):
                tr_a.append(col_pos[int(t[i])])
                tr_b.append(col_pos[int(t[j])])
    tr_a_arr, tr_b_arr = np.asarray(tr_a, dtype=np.int32), np.asarray(tr_b, dtype=np.int32)

    gc.log("\n=== V12 STEP 3 VERIFICATION GATE ===")
    all_eval = dict(preds)
    if len(preds) == 2:
        p1, p2 = preds["v12_cdom_cnx"], preds["v12_cdom_effb2"]
        all_eval["v12_cdom_ens"] = {
            "oof_z": 0.55 * p1["oof_z"] + 0.45 * p2["oof_z"],
            "col_z": 0.55 * p1["col_z"] + 0.45 * p2["col_z"],
            "synval_z_f2": 0.55 * p1["synval_z_f2"] + 0.45 * p2["synval_z_f2"],
        }

    for nm, d in all_eval.items():
        ap_g = {g: float(average_precision_score(y_anom[grp == g], d["oof_z"][grp == g])) for g in ("G01", "G02", "G03", "G04")}
        ap_sv_f2 = float(average_precision_score(sv_y, d["synval_z_f2"]))
        # Also SynVal sub-APs: synth_dot vs neg_grad_yellow, synth_r8 vs neg_bleed
        m_dot = np.isin(sv_sub, ["synth_dot", "neg_grad_yellow"])
        m_bld = np.isin(sv_sub, ["synth_r8", "synth_dot", "neg_bleed"])
        ap_dot = float(average_precision_score(sv_y[m_dot], d["synval_z_f2"][m_dot]))
        ap_bld = float(average_precision_score(sv_y[m_bld], d["synval_z_f2"][m_bld]))
        tcorr = float(np.corrcoef(d["col_z"][tr_a_arr], d["col_z"][tr_b_arr])[0, 1]) if len(tr_a_arr) else 0.0
        aucs = [roc_auc_score(mp[mp | mn].astype(int), d["col_z"][mp | mn]) for _, mp, mn in b_sets]
        gc.log(
            f"  {nm:15s}: LOGO[G01={ap_g['G01']:.3f} G02={ap_g['G02']:.3f} G03={ap_g['G03']:.3f} G04={ap_g['G04']:.3f}] | "
            f"SynValF2={ap_sv_f2:.4f}(dot={ap_dot:.3f},bld={ap_bld:.3f}) | v12_trk={tcorr:.4f} | "
            f"LB[V7v6={aucs[0]:.3f} V8v7={aucs[1]:.3f} V8v9={aucs[2]:.3f}]"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()

    preds = {}
    preds["v12_cdom_cnx"] = train_model_4fold("v12_cdom_cnx", "convnext_tiny.in12k_ft_in1k", epochs=args.epochs, lr_bb=1.2e-4, refresh=args.refresh)
    preds["v12_cdom_effb2"] = train_model_4fold("v12_cdom_effb2", "efficientnet_b2.ra_in1k", epochs=args.epochs, lr_bb=1.8e-4, refresh=args.refresh)

    out_p = ART12 / "v12_model_preds.pkl"
    with out_p.with_suffix(".tmp").open("wb") as f:
        pickle.dump(preds, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(out_p.with_suffix(".tmp"), out_p)

    verify_step3_gate(preds)


if __name__ == "__main__":
    main()
