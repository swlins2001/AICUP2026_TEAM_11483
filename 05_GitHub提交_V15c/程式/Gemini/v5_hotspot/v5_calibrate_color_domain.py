"""V5 Step 3b: Physical Ironbow Domain Calibration (G02+G12 Forward-Model) & 3-Family COLOR Rank Audit."""
from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCH_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache", "torch"))

import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from sklearn.metrics import average_precision_score

CODE_DIR = Path(__file__).resolve().parents[1]
V4_DIR = CODE_DIR / "v4_hotspot"
V5_DIR = CODE_DIR / "v5_hotspot"
for _p in (str(CODE_DIR), str(V4_DIR), str(V5_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gemini_common as gc
import gemini_models as gm
import v4_features as v4fe
import v4_train_cnn as v4cnn
import v4_train_fusion as v4tf
import v5_train_ctx_swin as v5sw
import v5_train_maxvit as v5mv

ART4 = CODE_DIR / "artifacts_v4"
ART5 = CODE_DIR / "artifacts_v5"
SCRATCH = (Path(__file__).resolve().parents[3] / "產出" / "gemini" / "audit_scratch")
SCRATCH.mkdir(parents=True, exist_ok=True)


def _sig(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))).astype(np.float32)


def imread_u(path: str) -> np.ndarray:
    im = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(path)
    return im


def degrade_to_ironbow_jpeg(im_gray_bgr: np.ndarray, pal_u8: np.ndarray, seed: int) -> np.ndarray:
    """Apply COLOR-matched vignetting + brightness shift + Ironbow LUT + JPEG q=85."""
    rng = np.random.default_rng(seed)
    h, w = im_gray_bgr.shape[:2]
    fg = im_gray_bgr.max(2) > 12
    t = cv2.cvtColor(im_gray_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if int(fg.sum()) < 20:
        return im_gray_bgr.copy()

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = (xx - w * 0.5) / (w * 0.5)
    yn = (yy - h * 0.5) / (h * 0.5)
    cx = float(rng.uniform(-0.45, 0.45))
    cy = float(rng.uniform(-0.45, 0.45))
    amp = float(rng.uniform(55.0, 85.0))
    ang = float(rng.uniform(0.0, 2.0 * np.pi))
    vign = (
        amp * 0.50 * np.cos(ang) * xn
        + amp * 0.50 * np.sin(ang) * yn
        - amp * 0.55 * ((xn - cx) ** 2 + (yn - cy) ** 2)
    )
    cur_med = float(np.median(t[fg]))
    target_med = float(rng.uniform(155.0, 210.0))
    t_syn = np.clip(t + vign + (target_med - cur_med), 0.0, 255.0).astype(np.uint8)
    t_syn[~fg] = 0

    bgr_syn = pal_u8[t_syn]
    bgr_syn[~fg] = 0
    ok, enc = cv2.imencode(".jpg", bgr_syn, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def extract_context_crop(im: np.ndarray, pts: list[list[float]], scale: float = 2.4, out_size: int = 140) -> np.ndarray:
    h, w = im.shape[:2]
    arr = np.array(pts, dtype=np.float32)
    x0, y0 = float(arr[:, 0].min()), float(arr[:, 1].min())
    x1, y1 = float(arr[:, 0].max()), float(arr[:, 1].max())
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    half = 0.5 * max(x1 - x0, y1 - y0, 12.0) * scale
    bx0, by0 = int(round(cx - half)), int(round(cy - half))
    bx1, by1 = int(round(cx + half)), int(round(cy + half))
    side = max(bx1 - bx0, by1 - by0, 4)
    patch = np.zeros((side, side, 3), dtype=im.dtype)
    sx0, sy0 = max(0, bx0), max(0, by0)
    sx1, sy1 = min(w, bx0 + side), min(h, by0 + side)
    if sx1 > sx0 and sy1 > sy0:
        patch[sy0 - by0 : sy1 - by0, sx0 - bx0 : sx1 - bx0] = im[sy0:sy1, sx0:sx1]
    vis = cv2.resize(patch, (out_size, out_size), interpolation=cv2.INTER_LINEAR)
    sc_x = out_size / float(side)
    poly_p = np.round((arr - np.array([[bx0, by0]], dtype=np.float32)) * sc_x).astype(np.int32)
    cv2.polylines(vis, [poly_p.reshape(-1, 1, 2)], True, (0, 255, 0), 1, cv2.LINE_AA)
    return vis


@torch.no_grad()
def run_tta_v4_tensors(net: torch.nn.Module, tens_u8: np.ndarray, device: str, batch_size: int = 128) -> np.ndarray:
    net.eval()
    zs = []
    for i in range(0, len(tens_u8), batch_size):
        arr = tens_u8[i : i + batch_size]
        x = (arr.astype(np.float32) / 255.0 * (v4fe.Q_HI - v4fe.Q_LO) + v4fe.Q_LO).transpose(0, 3, 1, 2) / 3.0
        xt = torch.from_numpy(x).to(device)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
            z0, _ = net(xt)
            z1, _ = net(torch.flip(xt, dims=[-1]))
            zm = 0.5 * (z0.float() + z1.float())
        zs.append(zm.cpu().numpy())
    return np.concatenate(zs, axis=0)


@torch.no_grad()
def run_tta_swin_ctx(net: torch.nn.Module, ctx_u8: np.ndarray, device: str, batch_size: int = 128) -> np.ndarray:
    net.eval()
    zs = []
    for i in range(0, len(ctx_u8), batch_size):
        arr = ctx_u8[i : i + batch_size]
        c01 = np.clip(arr[:, :, :, :2].astype(np.float32) / 255.0 * (v5sw.Q_HI - v5sw.Q_LO) + v5sw.Q_LO, -4.0, 10.0) / 4.0
        msk = (arr[:, :, :, 2:3] > 127).astype(np.float32)
        x = np.concatenate([c01, msk], axis=-1).transpose(0, 3, 1, 2).astype(np.float32)
        xt = torch.from_numpy(x).to(device)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
            z0, _ = net(xt)
            z1, _ = net(torch.flip(xt, dims=[-1]))
            zm = 0.5 * (z0.float() + z1.float())
        zs.append(zm.cpu().numpy())
    return np.concatenate(zs, axis=0)


def main() -> None:
    t0 = time.time()
    ds = gc.load_dataset_index()
    with (gc.ART_DIR / "oof_polygons_v1.pkl").open("rb") as f:
        oof_p = pickle.load(f)
    with (gc.ART_DIR / "test_polygons_v1.pkl").open("rb") as f:
        te_p = pickle.load(f)
    with (gc.ART_DIR / "features_IR_v1.pkl").open("rb") as f:
        fir = pickle.load(f)
    with (gc.ART_DIR / "flight_graphs_v1.pkl").open("rb") as f:
        fg = pickle.load(f)
    with (ART4 / "v4_ir_data.pkl").open("rb") as f:
        v4d = pickle.load(f)
    with (ART4 / "v4_cnn_preds.pkl").open("rb") as f:
        v4c = pickle.load(f)
    with (ART5 / "v5_maxvit_preds.pkl").open("rb") as f:
        v5m = pickle.load(f)
    with (ART5 / "v5_swin_preds.pkl").open("rb") as f:
        v5s = pickle.load(f)

    y = fir["y_anom"]
    grp = fir["row_groups"]
    col_te = v4d["col_te"].astype(bool)
    tr_slices = fir["tr_slices"]
    te_slices = fir["te_slices"]
    tr_keys = fir["tr_keys"]
    te_keys = fir["te_keys"]
    n_p_tr = np.expm1(np.maximum(fir["X_tr"][:, 478], 0.0))

    # 1. Wide-neg aligned 3-family scores
    cnx_oof = 0.60 * v4c["convnext_tiny"]["oof_z_cal"] + 0.40 * v4c["convnext_tiny_s2"]["oof_z_cal"]
    cnx_te = 0.60 * v4c["convnext_tiny"]["te_z_cal"] + 0.40 * v4c["convnext_tiny_s2"]["te_z_cal"]
    mv_oof, mv_te = v5m["oof_z_cal"], v5m["te_z_cal"]
    sw_oof, sw_te = v5s["oof_z_cal"], v5s["te_z_cal"]

    w_tr_neg = (n_p_tr >= 28.0) & (y == 0)
    wide_stats = {}
    def norm_w(name: str, o: np.ndarray, t: np.ndarray):
        q50 = float(np.median(o[w_tr_neg]))
        q99 = float(np.percentile(o[w_tr_neg], 99.0))
        sc = max(q99 - q50, 0.2)
        wide_stats[name] = (q50, sc)
        return (o - q50) / sc, (t - q50) / sc

    c_ow, c_tw = norm_w("cnx", cnx_oof, cnx_te)
    m_ow, m_tw = norm_w("mv", mv_oof, mv_te)
    s_ow, s_tw = norm_w("sw", sw_oof, sw_te)

    b_oof = (0.45 * _sig((c_ow - 1.0) * 1.8) + 0.35 * _sig((m_ow - 1.0) * 1.8) + 0.20 * _sig((s_ow - 1.0) * 1.8)).astype(np.float32)
    b_te = (0.45 * _sig((c_tw - 1.0) * 1.8) + 0.35 * _sig((m_tw - 1.0) * 1.8) + 0.20 * _sig((s_tw - 1.0) * 1.8)).astype(np.float32)

    g_ir = fg["IR"]
    ts_o, tw_o = gm._compute_loo_track_means(b_oof, g_ir["tr_tracks_strict"], g_ir["tr_tracks_wide"])
    ts_t, tw_t = gm._compute_loo_track_means(b_te, g_ir["te_tracks_strict"], g_ir["te_tracks_wide"])
    s_3fam_oof = (0.72 * b_oof + 0.28 * (0.65 * ts_o + 0.35 * tw_o)).astype(np.float32)
    s_3fam_te = (0.72 * b_te + 0.28 * (0.65 * ts_t + 0.35 * tw_t)).astype(np.float32)

    # 2. Synthetic Ironbow Forward-Model on Fold 2 (G02 + G12)
    pal = v4d["pal"]
    pal_u8 = np.clip(np.round(pal), 0, 255).astype(np.uint8)
    cube = v4fe.build_palette_cube(pal)
    ir_tr_map = {fr["key"]: fr for fr in ds["train_frames"] if fr["mod"] == "IR"}

    g2_12_keys = [k for k in tr_keys if ir_tr_map[k]["group"] in ("G02", "G12")]
    g2_12_idx = []
    syn_v4_list = []
    syn_ctx_list = []
    print(f"Generating Ironbow-degraded forward-model inputs for {len(g2_12_keys)} G02+G12 frames...")
    for fi, k in enumerate(g2_12_keys):
        s, e = tr_slices[k]
        if e <= s:
            continue
        im = imread_u(ir_tr_map[k]["image"])
        bgr_syn = degrade_to_ironbow_jpeg(im, pal_u8, seed=20261125 + fi)
        polys = oof_p[k]
        t_v4, _, _ = v4fe.process_ir_frame(bgr_syn, polys, cube, None, [], None)
        ch0_m, ch1_m = v5sw.compute_frame_ctx_maps(bgr_syn, True, cube)
        ctx_fr = np.stack([v5sw.extract_panel_ctx_tensor(ch0_m, ch1_m, pts) for pts in polys], axis=0)
        g2_12_idx.extend(range(s, e))
        syn_v4_list.append(t_v4)
        syn_ctx_list.append(ctx_fr)

    g2_12_idx_arr = np.array(g2_12_idx, dtype=np.int64)
    syn_v4 = np.concatenate(syn_v4_list, axis=0)
    syn_ctx = np.concatenate(syn_ctx_list, axis=0)

    # Run Fold 2 checkpoints
    device = "cuda" if torch.cuda.is_available() else "cpu"
    f2_mask = np.isin(grp, ["G02", "G11", "G12"])

    def _fit_ab(raw_oof: np.ndarray, cal_oof: np.ndarray) -> tuple[float, float]:
        a, b = np.polyfit(raw_oof[f2_mask], cal_oof[f2_mask], 1)
        return float(a), float(b)

    ck_c1 = torch.load(ART4 / "convnext_tiny_fold2.pt", map_location="cpu", weights_only=False)
    net_c1 = v4cnn.V4VisionNet("convnext_tiny.in12k_ft_in1k", dropout=0.30, pretrained=False).to(device)
    net_c1.load_state_dict(ck_c1["state"])
    z_c1_syn = run_tta_v4_tensors(net_c1, syn_v4, device)
    a1, b1 = _fit_ab(v4c["convnext_tiny"]["oof_z"], v4c["convnext_tiny"]["oof_z_cal"])
    c1_syn_cal = a1 * z_c1_syn + b1
    del net_c1

    ck_c2 = torch.load(ART4 / "convnext_tiny_s2_fold2.pt", map_location="cpu", weights_only=False)
    net_c2 = v4cnn.V4VisionNet("convnext_tiny.in12k_ft_in1k", dropout=0.30, pretrained=False).to(device)
    net_c2.load_state_dict(ck_c2["state"])
    z_c2_syn = run_tta_v4_tensors(net_c2, syn_v4, device)
    a2, b2 = _fit_ab(v4c["convnext_tiny_s2"]["oof_z"], v4c["convnext_tiny_s2"]["oof_z_cal"])
    c2_syn_cal = a2 * z_c2_syn + b2
    del net_c2

    ck_mv = torch.load(ART5 / "maxvit_fold2.pt", map_location="cpu", weights_only=False)
    net_mv = v5mv.V5MaxViTNet(pretrained=False, dropout=0.30).to(device)
    net_mv.load_state_dict(ck_mv["state"])
    z_mv_syn = run_tta_v4_tensors(net_mv, syn_v4, device, batch_size=64)
    am, bm = _fit_ab(v5m["oof_z"], v5m["oof_z_cal"])
    mv_syn_cal = am * z_mv_syn + bm
    del net_mv

    ck_sw = torch.load(ART5 / "swin_ctx_fold2.pt", map_location="cpu", weights_only=False)
    net_sw = v5sw.SwinCtxNet(pretrained=False, dropout=0.30).to(device)
    net_sw.load_state_dict(ck_sw["state"])
    z_sw_syn = run_tta_swin_ctx(net_sw, syn_ctx, device, batch_size=64)
    asw, bsw = _fit_ab(v5s["oof_z"], v5s["oof_z_cal"])
    sw_syn_cal = asw * z_sw_syn + bsw
    del net_sw
    torch.cuda.empty_cache()

    cnx_syn_cal = 0.60 * c1_syn_cal + 0.40 * c2_syn_cal

    # Print Clean vs Ironbow-degraded median z_cal on G02 positives!
    g02_pos_local = y[g2_12_idx_arr] == 1
    g02_pos_global = (grp == "G02") & (y == 1)
    print("\n=== CLEAN vs IRONBOW-DEGRADED G02 POSITIVE MEDIAN z_cal ===")
    for nm, cln, syn in [
        ("ConvNeXt", cnx_oof[g02_pos_global], cnx_syn_cal[g02_pos_local]),
        ("MaxViT  ", mv_oof[g02_pos_global], mv_syn_cal[g02_pos_local]),
        ("SwinCtx ", sw_oof[g02_pos_global], sw_syn_cal[g02_pos_local]),
    ]:
        print(f"  {nm}: clean_med={np.median(cln):6.3f} (p10={np.percentile(cln,10):6.3f}) -> ironbow_med={np.median(syn):6.3f} (p10={np.percentile(syn,10):6.3f}) | ratio={np.median(syn)/max(np.median(cln),1e-3):.3f}")

    # Apply exact wide_stats normalization and G02+G12 LOO tracks
    c_syn_w = (cnx_syn_cal - wide_stats["cnx"][0]) / wide_stats["cnx"][1]
    m_syn_w = (mv_syn_cal - wide_stats["mv"][0]) / wide_stats["mv"][1]
    s_syn_w = (sw_syn_cal - wide_stats["sw"][0]) / wide_stats["sw"][1]

    b_syn = (0.45 * _sig((c_syn_w - 1.0) * 1.8) + 0.35 * _sig((m_syn_w - 1.0) * 1.8) + 0.20 * _sig((s_syn_w - 1.0) * 1.8)).astype(np.float32)
    b_full_syn = b_oof.copy()
    b_full_syn[g2_12_idx_arr] = b_syn
    ts_syn, tw_syn = gm._compute_loo_track_means(b_full_syn, g_ir["tr_tracks_strict"], g_ir["tr_tracks_wide"])
    s_3fam_syn_full = (0.72 * b_full_syn + 0.28 * (0.65 * ts_syn + 0.35 * tw_syn)).astype(np.float32)

    ap_syn = float(average_precision_score(y[g2_12_idx_arr], s_3fam_syn_full[g2_12_idx_arr]))
    ap_g2_syn = float(average_precision_score(y[grp == "G02"], s_3fam_syn_full[grp == "G02"]))
    print(f"\n=== IRONBOW-DEGRADED G02+G12 AP = {ap_syn:.4f} (G02 AP = {ap_g2_syn:.4f}) ===")

    by_key_tr = {m["key"]: m for m in ds["train_frames"] if m["mod"] == "IR"}
    pos_f, emp_f = v4tf.precompute_exact_ir_tiou(tr_keys, tr_slices, by_key_tr, oof_p)
    g2_12_set = {"G02", "G12"}

    best_syn_f1, tw_color_phys = -1.0, 0.34
    print("  tw_color | Syn G02+G12 TIoU ( R     P   G02_cnt G12_FP) | Real Test COLOR")
    for twc in np.linspace(0.18, 0.64, 24):
        twc_f = float(round(twc, 3))
        m_try = (np.isin(grp, ["G02", "G12"])) & (s_3fam_syn_full >= twc_f)
        f1, r, p, _, _ = v4tf.eval_exact_tiou(m_try, pos_f, emp_f, subset_groups=g2_12_set)
        _, _, _, _, g2_c = v4tf.eval_exact_tiou(m_try, pos_f, emp_f, subset_groups={"G02"})
        _, _, _, _, g12_fp = v4tf.eval_exact_tiou(m_try, pos_f, emp_f, subset_groups={"G12"})
        col_cnt = int((col_te & (s_3fam_te >= twc_f)).sum())
        if f1 > best_syn_f1:
            best_syn_f1 = f1
            tw_color_phys = twc_f
        print(f"    {twc_f:5.2f}  |     {f1:.4f}      ({r:.3f} {p:.3f}   {g2_c:3d}/190  {g12_fp:3d}) |     {col_cnt:4d}")
    print(f"  ==> Optimal Physical Ironbow Threshold tw_color_phys = {tw_color_phys:.2f} (Syn G02+G12 TIoU = {best_syn_f1:.4f})")

    # 3. Render v5_3fam_color_ranks.jpg (6 rows x 10 panels)
    row_map: list[tuple[str, int]] = []
    for k in te_keys:
        s, e = te_slices[k]
        for i in range(e - s):
            row_map.append((k, i))

    by_key_te = {m["key"]: m for m in ds["test_frames"] if m["mod"] == "IR"}
    img_cache: dict[str, np.ndarray] = {}
    col_idx = np.flatnonzero(col_te)
    rng = np.random.default_rng(42)
    buckets = [
        (">=0.48", 0.48, 9.9),
        ("0.40-0.48", 0.40, 0.48),
        ("0.34-0.40", 0.34, 0.40),
        ("0.29-0.34", 0.29, 0.34),
        ("0.25-0.29", 0.25, 0.29),
        ("0.21-0.25", 0.21, 0.25),
    ]
    rows_vis = []
    for lbl, lo, hi in buckets:
        cands = col_idx[(s_3fam_te[col_idx] >= lo) & (s_3fam_te[col_idx] < hi)]
        by_fr = defaultdict(list)
        for r in cands:
            by_fr[row_map[int(r)][0]].append(int(r))
        fks = list(by_fr.keys())
        rng.shuffle(fks)
        picked = []
        for fk in fks:
            picked.append(int(rng.choice(by_fr[fk])))
            if len(picked) >= 10:
                break
        if len(picked) < 10 and len(cands) > len(picked):
            rem = [int(r) for r in cands if int(r) not in picked]
            rng.shuffle(rem)
            picked.extend(rem[: 10 - len(picked)])

        tiles = []
        for r in picked:
            fk, pi = row_map[r]
            if fk not in img_cache:
                img_cache[fk] = imread_u(by_key_te[fk]["image"])
            crop = extract_context_crop(img_cache[fk], te_p[fk][pi], scale=2.4, out_size=140)
            cv2.putText(crop, f"{lbl} ({len(cands)})", (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (255, 255, 255), 1)
            cv2.putText(crop, f"s={s_3fam_te[r]:.2f} c={cnx_te[r]:.2f} m={mv_te[r]:.2f}", (2, 134), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 255, 255), 1)
            tiles.append(crop)
        while len(tiles) < 10:
            tiles.append(np.zeros((140, 140, 3), dtype=np.uint8))
        rows_vis.append(np.hstack(tiles))

    montage_path = SCRATCH / "v5_3fam_color_ranks.jpg"
    cv2.imencode(".jpg", np.vstack(rows_vis), [int(cv2.IMWRITE_JPEG_QUALITY), 90])[1].tofile(str(montage_path))
    print(f"Saved {montage_path} ({montage_path.stat().st_size / 1024:.1f} KB)")

    out_pkl = ART5 / "v5_ironbow_cal.pkl"
    with out_pkl.open("wb") as f:
        pickle.dump({
            "wide_stats": wide_stats,
            "s_3fam_oof": s_3fam_oof,
            "s_3fam_te": s_3fam_te,
            "s_3fam_syn_full": s_3fam_syn_full,
            "g2_12_idx_arr": g2_12_idx_arr,
            "ap_syn": ap_syn,
            "ap_g2_syn": ap_g2_syn,
            "tw_color_phys": tw_color_phys,
            "best_syn_f1": best_syn_f1,
        }, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved {out_pkl} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
