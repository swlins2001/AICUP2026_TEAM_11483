"""V6 Phase 1: Forensic Audit of V1 (~80% Prec) vs V5_extra (~20% Prec) & Missed Hotspots."""
from __future__ import annotations

import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

ROOT = Path(r"D:\太陽能板")
CODE_DIR = ROOT / "程式" / "Gemini"
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(CODE_DIR / "v4_hotspot"))

import gemini_common as gc
import v4_features as v4fe

ART1 = CODE_DIR / "artifacts_v1"
ART4 = CODE_DIR / "artifacts_v4"
ART5 = CODE_DIR / "artifacts_v5"
OUT = ROOT / "產出" / "gemini"
SCRATCH = (Path(__file__).resolve().parents[3] / "產出" / "gemini" / "audit_scratch")
SCRATCH.mkdir(parents=True, exist_ok=True)


def imread_u(path: str) -> np.ndarray:
    im = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(path)
    return im


def imwrite_u(path: Path, im: np.ndarray, quality: int = 88) -> None:
    ok, buf = cv2.imencode(".jpg", im, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError(f"Failed encode: {path}")
    buf.tofile(str(path))


def extract_context_crop(
    im: np.ndarray,
    pts: list[list[float]],
    color: tuple[int, int, int],
    scale: float = 2.4,
    out_size: int = 150,
) -> np.ndarray:
    h, w = im.shape[:2]
    arr = np.array(pts, dtype=np.float32)
    x0, y0 = float(arr[:, 0].min()), float(arr[:, 1].min())
    x1, y1 = float(arr[:, 0].max()), float(arr[:, 1].max())
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    half = 0.5 * max(x1 - x0, y1 - y0, 12.0) * scale
    bx0, by0 = int(round(cx - half)), int(round(cy - half))
    side = max(int(round(cx + half)) - bx0, int(round(cy + half)) - by0, 4)
    patch = np.zeros((side, side, 3), dtype=im.dtype)
    sx0, sy0 = max(0, bx0), max(0, by0)
    sx1, sy1 = min(w, bx0 + side), min(h, by0 + side)
    if sx1 > sx0 and sy1 > sy0:
        patch[sy0 - by0 : sy1 - by0, sx0 - bx0 : sx1 - bx0] = im[sy0:sy1, sx0:sx1]
    vis = cv2.resize(patch, (out_size, out_size), interpolation=cv2.INTER_LINEAR)
    sc = out_size / float(side)
    poly_p = np.round((arr - np.array([[bx0, by0]], dtype=np.float32)) * sc).astype(np.int32)
    cv2.polylines(vis, [poly_p.reshape(-1, 1, 2)], True, color, 1, cv2.LINE_AA)
    return vis


def main() -> None:
    print("Loading caches & submissions...")
    ds = gc.load_dataset_index()
    with (ART1 / "test_polygons_v1.pkl").open("rb") as f:
        te_p = pickle.load(f)
    with (ART1 / "oof_polygons_v1.pkl").open("rb") as f:
        oof_p = pickle.load(f)
    with (ART1 / "features_IR_v1.pkl").open("rb") as f:
        fir = pickle.load(f)
    with (ART1 / "models_results_v1.pkl").open("rb") as f:
        mr1 = pickle.load(f)
    with (ART4 / "v4_ir_data.pkl").open("rb") as f:
        v4d = pickle.load(f)
    with (ART5 / "v5_fusion_results.pkl").open("rb") as f:
        v5f = pickle.load(f)

    with (OUT / "summit_v1_s2trk_e88_i54_20261115_192113_v1.json").open("r", encoding="utf-8") as f:
        sub1 = json.load(f)
    with (OUT / "summit_v5_ens_20261125_130542_v5.json").open("r", encoding="utf-8") as f:
        sub5 = json.load(f)

    te_keys = fir["te_keys"]
    te_slices = fir["te_slices"]
    col_te = v4d["col_te"].astype(bool)
    F_te = v4d["F_te"]
    fn = v4d["feat_names"]
    n_p_te = np.expm1(np.maximum(fir["X_te"][:, 478], 0.0))
    rnet_te = fir["rnet_te"][:, 0]
    dn_unw = v4d["dnet_te_unw"][:, 0]
    v3_lr = mr1["IR"]["s1"]["test_5f"]["v3_lr"]
    r_p995 = F_te[:, fn.index("r_p995")]
    ch1_med = F_te[:, fn.index("ch1_med")]

    ir_te_map = {fr["key"]: fr for fr in ds["test_frames"] if fr["mod"] == "IR"}
    eo_te_map = {fr["frame"]: fr for fr in ds["test_frames"] if fr["mod"] == "EO"}
    cube = v4fe.build_palette_cube(v4d["pal"])

    N = len(col_te)
    m1 = np.zeros(N, dtype=bool)
    m5 = v5f["test_mask"].astype(bool)
    row_map: list[tuple[str, int]] = []

    panel_t_med = np.zeros(N, dtype=np.float32)
    panel_t_max = np.zeros(N, dtype=np.float32)
    panel_area = np.zeros(N, dtype=np.float32)
    x_norm = np.zeros(N, dtype=np.float32)
    y_norm = np.zeros(N, dtype=np.float32)
    is_border = np.zeros(N, dtype=np.float32)

    im_cache: dict[str, np.ndarray] = {}
    for k in te_keys:
        s, e = te_slices[k]
        polys = te_p[k]
        for i in range(e - s):
            row_map.append((k, i))
        p1_list = [Polygon(o["points"]).buffer(0) for o in sub1[k] if o["label"] == "hotspot"]
        im = imread_u(ir_te_map[k]["image"])
        h, w = im.shape[:2]
        is_c = bool(col_te[s]) if e > s else False
        if is_c:
            im_cache[k] = im
            t_map = v4fe.invert_palette(im, cube)
        else:
            t_map = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)

        for i, pts in enumerate(polys):
            row = s + i
            pp = Polygon(pts).buffer(0)
            for vp in p1_list:
                if pp.intersection(vp).area / max(pp.union(vp).area, 1e-6) >= 0.5:
                    m1[row] = True
                    break
            arr = np.array(pts, dtype=np.int32)
            x0, y0 = max(0, int(arr[:, 0].min())), max(0, int(arr[:, 1].min()))
            x1, y1 = min(w, int(arr[:, 0].max()) + 1), min(h, int(arr[:, 1].max()) + 1)
            panel_area[row] = float(pp.area)
            x_norm[row] = float(0.5 * (x0 + x1) / w)
            y_norm[row] = float(0.5 * (y0 + y1) / h)
            is_border[row] = 1.0 if (x0 < 12 or y0 < 12 or x1 > w - 12 or y1 > h - 12) else 0.0
            if x1 > x0 and y1 > y0:
                pm = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
                cv2.fillPoly(pm, [arr - np.array([[x0, y0]], dtype=np.int32)], 1)
                sub_t = t_map[y0:y1, x0:x1][pm > 0]
                if sub_t.size > 0:
                    panel_t_med[row] = float(np.median(sub_t))
                    panel_t_max[row] = float(sub_t.max())

    # 1. Print Quantile Comparison: V1 COLOR (353) vs V5_extra COLOR (1015)
    c_v1 = col_te & m1
    c_v5x = col_te & m5 & (~m1)
    print(f"\n=== TABLE 1: V1 COLOR (n={c_v1.sum()}) vs V5_extra COLOR (n={c_v5x.sum()}) QUANTILES ===")
    comp_vars = [
        ("panel_t_med", panel_t_med),
        ("panel_t_max", panel_t_max),
        ("panel_area", panel_area),
        ("x_norm", x_norm),
        ("y_norm", y_norm),
        ("is_border", is_border),
        ("n_panels", n_p_te),
        ("r_p995", r_p995),
        ("rnet", rnet_te),
        ("dn_unw", dn_unw),
        ("ch1_med", ch1_med),
    ]
    print(f"  {'Metric':13s} | {'V1 p10 / p50 / p90':24s} | {'V5_extra p10 / p50 / p90':24s} | V1 mean vs V5x mean")
    for nm, arr in comp_vars:
        a1 = arr[c_v1]
        a5 = arr[c_v5x]
        q1 = np.percentile(a1, [10, 50, 90])
        q5 = np.percentile(a5, [10, 50, 90])
        print(f"  {nm:13s} | {q1[0]:6.2f} / {q1[1]:6.2f} / {q1[2]:6.2f} | {q5[0]:6.2f} / {q5[1]:6.2f} / {q5[2]:6.2f} | {a1.mean():7.3f} vs {a5.mean():7.3f}")

    # 2. Print TRAIN vs TEST Whole-Image Statistics Inventory
    print("\n=== TABLE 2: TRAIN (G01..G12) vs TEST REGIME WHOLE-IMAGE STATISTICS ===")
    ir_tr = [fr for fr in ds["train_frames"] if fr["mod"] == "IR"]
    by_grp = defaultdict(list)
    for fr in ir_tr:
        n_pan = len(oof_p[fr["key"]])
        n_hs = sum(1 for o in fr["evaluation_gt"] if o["label"] == "hotspot")
        by_grp[fr["group"]].append((n_pan, n_hs))
    for g in sorted(by_grp):
        items = by_grp[g]
        ns = [x[0] for x in items]
        hs = [x[1] for x in items]
        pos_fr = sum(1 for x in hs if x > 0)
        avg_pos = (sum(hs) / pos_fr) if pos_fr else 0.0
        print(f"  TRAIN {g:3s}: fr={len(items):3d}, med_pan={np.median(ns):5.1f} (min={min(ns):2d},max={max(ns):3d}), pos_fr={pos_fr:3d}/{len(items):3d} ({100*pos_fr/len(items):5.1f}%), tot_hs={sum(hs):3d}, hs/pos_fr={avg_pos:.2f}")

    # Check 0-polygon test frames and regime stats
    zero_ir = [fr["key"] for fr in ds["test_frames"] if fr["mod"] == "IR" and len(te_p[fr["key"]]) == 0]
    zero_eo = [fr["key"] for fr in ds["test_frames"] if fr["mod"] == "EO" and len(te_p[fr["key"]]) == 0]
    print(f"  Zero-polygon Test frames: IR={len(zero_ir)} {zero_ir}, EO={len(zero_eo)} {zero_eo}")
    for rname, cond in [
        ("COLOR", col_te),
        ("MONO_CLOSE", (~col_te) & (n_p_te < 12)),
        ("MONO_MED", (~col_te) & (n_p_te >= 12) & (n_p_te < 28)),
        ("MONO_MH", (~col_te) & (n_p_te >= 28) & (n_p_te < 50)),
        ("MONO_WIDE", (~col_te) & (n_p_te >= 50)),
    ]:
        fr_ns = []
        v5_hs = []
        for k in te_keys:
            s, e = te_slices[k]
            if e > s and cond[s]:
                fr_ns.append(e - s)
                v5_hs.append(int(m5[s:e].sum()))
        pos_fr = sum(1 for x in v5_hs if x > 0)
        print(f"  TEST {rname:11s}: fr={len(fr_ns):3d}, med_pan={np.median(fr_ns):5.1f} (min={min(fr_ns):2d},max={max(fr_ns):3d}), V5_pos_fr={pos_fr:3d}/{len(fr_ns):3d}, V5_hs={sum(v5_hs):4d}")

    # --- Helper to spread-sample across frames ---
    rng = np.random.default_rng(42)

    def spread_sample(idxs: np.ndarray, n_want: int) -> list[int]:
        by_fr = defaultdict(list)
        for r in idxs:
            by_fr[row_map[int(r)][0]].append(int(r))
        fks = list(by_fr.keys())
        rng.shuffle(fks)
        out = []
        for fk in fks:
            out.append(int(rng.choice(by_fr[fk])))
            if len(out) >= n_want:
                break
        if len(out) < n_want and len(idxs) > len(out):
            rem = [int(r) for r in idxs if int(r) not in out]
            rng.shuffle(rem)
            out.extend(rem[: n_want - len(out)])
        return out

    # --- Montage 1: v6_audit_V1_vs_V5extra.jpg ---
    v1_picks = spread_sample(np.flatnonzero(c_v1), 20)
    v5x_picks = spread_sample(np.flatnonzero(c_v5x), 20)
    m1_rows = []
    for tag, col_rgb, picks in [("V1", (0, 255, 0), v1_picks), ("V5x", (0, 140, 255), v5x_picks)]:
        for r0 in (0, 10):
            tiles = []
            for r in picks[r0 : r0 + 10]:
                fk, pi = row_map[r]
                crop = extract_context_crop(im_cache[fk], te_p[fk][pi], col_rgb, scale=2.4, out_size=150)
                cv2.putText(crop, f"{tag} r9={r_p995[r]:.1f} rn={rnet_te[r]:.1f}", (2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1)
                cv2.putText(crop, f"c1m={ch1_med[r]:.1f} tm={panel_t_med[r]:.0f}", (2, 144), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
                tiles.append(crop)
            m1_rows.append(np.hstack(tiles))
    p_m1 = SCRATCH / "v6_audit_V1_vs_V5extra.jpg"
    imwrite_u(p_m1, np.vstack(m1_rows))

    # --- Helper to draw paired IR + EO frame ---
    def draw_pair(k: str, pw: int, ph: int, extra_tag: str = "", cyan_idx: int | None = None) -> np.ndarray:
        fr_ir = ir_te_map[k]
        fr_eo = eo_te_map[fr_ir["frame"]]
        im_ir = im_cache[k] if k in im_cache else imread_u(fr_ir["image"])
        im_eo = imread_u(fr_eo["image"])
        h_i, w_i = im_ir.shape[:2]
        h_e, w_e = im_eo.shape[:2]
        vi = cv2.resize(im_ir, (pw, ph))
        ve = cv2.resize(im_eo, (pw, ph))
        sxi, syi = pw / float(w_i), ph / float(h_i)
        sxe, sye = pw / float(w_e), ph / float(h_e)

        for o in sub1[k]:
            if o["label"] == "hotspot":
                pts = (np.array(o["points"]) * [sxi, syi]).astype(np.int32)
                cv2.polylines(vi, [pts], True, (255, 100, 0), 2)
        for o in sub5[k]:
            if o["label"] == "hotspot":
                pts = (np.array(o["points"]) * [sxi, syi]).astype(np.int32)
                cv2.polylines(vi, [pts], True, (0, 255, 0), 1)
        if cyan_idx is not None and 0 <= cyan_idx < len(te_p[k]):
            pts = (np.array(te_p[k][cyan_idx]) * [sxi, syi]).astype(np.int32)
            cv2.polylines(vi, [pts], True, (255, 255, 0), 2)
        for o in sub5[fr_eo["key"]]:
            if o["label"] == "crack":
                pts = (np.array(o["points"]) * [sxe, sye]).astype(np.int32)
                cv2.polylines(ve, [pts], True, (0, 255, 0), 2)

        cv2.putText(vi, extra_tag, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1)
        cv2.putText(ve, f"{fr_ir['frame']} EO", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 255, 255), 1)
        return np.hstack([vi, ve])

    # --- Montage 2: v6_audit_COLOR_all_scales.jpg ---
    col_ks_s = [k for k in te_keys if te_slices[k][1] > te_slices[k][0] and col_te[te_slices[k][0]] and (te_slices[k][1] - te_slices[k][0]) < 60]
    col_ks_m = [k for k in te_keys if te_slices[k][1] > te_slices[k][0] and col_te[te_slices[k][0]] and 60 <= (te_slices[k][1] - te_slices[k][0]) < 90]
    col_ks_l = [k for k in te_keys if te_slices[k][1] > te_slices[k][0] and col_te[te_slices[k][0]] and (te_slices[k][1] - te_slices[k][0]) >= 90]
    sel_col = (
        list(rng.choice(col_ks_s, size=min(4, len(col_ks_s)), replace=False))
        + list(rng.choice(col_ks_m, size=min(4, len(col_ks_m)), replace=False))
        + list(rng.choice(col_ks_l, size=min(4, len(col_ks_l)), replace=False))
    )
    m2_rows = []
    for r_i in range(0, len(sel_col), 2):
        pairs = []
        for k in sel_col[r_i : r_i + 2]:
            s, e = te_slices[k]
            v1_c = int(m1[s:e].sum())
            v5_c = int(m5[s:e].sum())
            pairs.append(draw_pair(k, 400, 320, f"{Path(k).stem} n={e-s} v1={v1_c} v5={v5_c}"))
        m2_rows.append(np.hstack(pairs))
    p_m2 = SCRATCH / "v6_audit_COLOR_all_scales.jpg"
    imwrite_u(p_m2, np.vstack(m2_rows))

    # --- Montage 3: v6_audit_MONO_unpredicted_random.jpg ---
    mono_zero_bins = [
        [k for k in te_keys if te_slices[k][1] > te_slices[k][0] and (not col_te[te_slices[k][0]]) and not m5[te_slices[k][0]:te_slices[k][1]].any() and (te_slices[k][1]-te_slices[k][0]) <= 6],
        [k for k in te_keys if te_slices[k][1] > te_slices[k][0] and (not col_te[te_slices[k][0]]) and not m5[te_slices[k][0]:te_slices[k][1]].any() and 7 <= (te_slices[k][1]-te_slices[k][0]) < 12],
        [k for k in te_keys if te_slices[k][1] > te_slices[k][0] and (not col_te[te_slices[k][0]]) and not m5[te_slices[k][0]:te_slices[k][1]].any() and 12 <= (te_slices[k][1]-te_slices[k][0]) < 28],
        [k for k in te_keys if te_slices[k][1] > te_slices[k][0] and (not col_te[te_slices[k][0]]) and not m5[te_slices[k][0]:te_slices[k][1]].any() and 28 <= (te_slices[k][1]-te_slices[k][0]) < 50],
    ]
    sel_mz = (
        list(rng.choice(mono_zero_bins[0], size=min(6, len(mono_zero_bins[0])), replace=False))
        + list(rng.choice(mono_zero_bins[1], size=min(4, len(mono_zero_bins[1])), replace=False))
        + list(rng.choice(mono_zero_bins[2], size=min(4, len(mono_zero_bins[2])), replace=False))
        + list(rng.choice(mono_zero_bins[3], size=min(2, len(mono_zero_bins[3])), replace=False))
    )
    m3_rows = []
    for r_i in range(0, len(sel_mz), 2):
        pairs = []
        for k in sel_mz[r_i : r_i + 2]:
            s, e = te_slices[k]
            mr9 = float(r_p995[s:e].max())
            mc1 = float(ch1_med[s:e].max())
            pairs.append(draw_pair(k, 360, 288, f"{Path(k).stem} n={e-s} r995={mr9:.1f} c1={mc1:.1f}"))
        m3_rows.append(np.hstack(pairs))
    p_m3 = SCRATCH / "v6_audit_MONO_unpredicted_random.jpg"
    imwrite_u(p_m3, np.vstack(m3_rows))

    # --- Montage 4: v6_audit_MONO_high_warm_missed.jpg ---
    warm_sc = np.maximum(np.maximum(rnet_te, ch1_med), 3.0 * v3_lr)
    sel_hw = []
    for lo, hi in [(1, 12), (12, 28), (28, 50), (50, 999)]:
        cands = []
        for k in te_keys:
            s, e = te_slices[k]
            n = e - s
            if n <= 0 or col_te[s] or m5[s:e].any():
                continue
            if lo <= n < hi:
                best_i = int(np.argmax(warm_sc[s:e]))
                cands.append((float(warm_sc[s + best_i]), k, best_i))
        cands.sort(key=lambda x: -x[0])
        sel_hw.extend(cands[:3])

    m4_rows = []
    for r_i in range(0, len(sel_hw), 2):
        pairs = []
        for _, k, bi in sel_hw[r_i : r_i + 2]:
            s, e = te_slices[k]
            row = s + bi
            tag = f"{Path(k).stem} n={e-s} rn={rnet_te[row]:.1f} c1={ch1_med[row]:.1f} lr={v3_lr[row]:.2f}"
            pairs.append(draw_pair(k, 400, 320, tag, cyan_idx=bi))
        m4_rows.append(np.hstack(pairs))
    p_m4 = SCRATCH / "v6_audit_MONO_high_warm_missed.jpg"
    imwrite_u(p_m4, np.vstack(m4_rows))

    print("\nSaved 4 forensic montages:")
    for p in (p_m1, p_m2, p_m3, p_m4):
        print(f"  {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
