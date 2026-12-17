"""V5 Phase 1: Visual & Quantitative Ground-Truth Audit on Ironbow COLOR & Wide MONO Test Frames."""
from __future__ import annotations

import json
import pickle
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

ROOT = Path(r"D:\太陽能板")
ART1 = ROOT / "程式" / "Gemini" / "artifacts_v1"
ART4 = ROOT / "程式" / "Gemini" / "artifacts_v4"
OUT = ROOT / "產出" / "gemini"
SCRATCH = (Path(__file__).resolve().parents[3] / "產出" / "gemini" / "audit_scratch")
SCRATCH.mkdir(parents=True, exist_ok=True)


def imread_u(path: str) -> np.ndarray:
    im = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return im


def imwrite_u(path: Path, im: np.ndarray, quality: int = 90) -> None:
    ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"Failed to encode image: {path}")
    buf.tofile(str(path))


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


def panel_eroded_mask(pts: list[list[float]], h: int, w: int) -> tuple[int, int, int, int, np.ndarray]:
    arr = np.array(pts, dtype=np.int32)
    x0 = max(0, int(arr[:, 0].min()))
    y0 = max(0, int(arr[:, 1].min()))
    x1 = min(w, int(arr[:, 0].max()) + 1)
    y1 = min(h, int(arr[:, 1].max()) + 1)
    if x1 <= x0 or y1 <= y0:
        return x0, y0, x1, y1, np.zeros((0, 0), dtype=np.uint8)
    pm = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.fillPoly(pm, [arr - np.array([[x0, y0]], dtype=np.int32)], 1)
    er3 = cv2.erode(pm, np.ones((7, 7), np.uint8), iterations=1)  # ~3px inset
    if int(er3.sum()) >= 15:
        return x0, y0, x1, y1, er3
    er2 = cv2.erode(pm, np.ones((5, 5), np.uint8), iterations=1)  # ~2px inset
    if int(er2.sum()) >= 15:
        return x0, y0, x1, y1, er2
    return x0, y0, x1, y1, pm


def compute_frame_thermal_fields(
    im: np.ndarray, is_color: bool, cube: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if is_color:
        t = cube[im[:, :, 0] >> 3, im[:, :, 1] >> 3, im[:, :, 2] >> 3].astype(np.float32)
    else:
        t = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    fg_m = (im.max(2) > 12).astype(np.float32)
    num35 = cv2.GaussianBlur(t * fg_m, (0, 0), 35.0)
    den35 = cv2.GaussianBlur(fg_m, (0, 0), 35.0)
    t_flat = t - num35 / np.maximum(den35, 1e-3)

    num5 = cv2.GaussianBlur(t * fg_m, (0, 0), 5.0)
    den5 = cv2.GaussianBlur(fg_m, (0, 0), 5.0)
    bg5 = num5 / np.maximum(den5, 1e-3)
    tophat5 = t - bg5
    return t, t_flat, tophat5


def extract_context_crop(
    im: np.ndarray, pts: list[list[float]], scale: float = 2.4, out_size: int = 120
) -> np.ndarray:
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
    # Draw thin green polygon outline on resized patch
    sc_x = out_size / float(side)
    poly_p = np.round((arr - np.array([[bx0, by0]], dtype=np.float32)) * sc_x).astype(np.int32)
    cv2.polylines(vis, [poly_p.reshape(-1, 1, 2)], True, (0, 255, 0), 1, cv2.LINE_AA)
    return vis


def main() -> None:
    print("Loading cached datasets & predictions...")
    with (ART1 / "dataset_index_v1.pkl").open("rb") as f:
        ds = pickle.load(f)
    with (ART1 / "oof_polygons_v1.pkl").open("rb") as f:
        oof_p = pickle.load(f)
    with (ART1 / "test_polygons_v1.pkl").open("rb") as f:
        te_p = pickle.load(f)
    with (ART1 / "features_IR_v1.pkl").open("rb") as f:
        fir = pickle.load(f)
    with (ART1 / "flight_graphs_v1.pkl").open("rb") as f:
        fg = pickle.load(f)
    with (ART1 / "models_results_v1.pkl").open("rb") as f:
        mr1 = pickle.load(f)
    with (ART4 / "v4_ir_data.pkl").open("rb") as f:
        v4d = pickle.load(f)
    with (ART4 / "v4_cnn_preds.pkl").open("rb") as f:
        v4c = pickle.load(f)
    with (ART4 / "v4_fusion_results.pkl").open("rb") as f:
        v4f = pickle.load(f)
    tensors_te = np.load(ART4 / "v4_tensors_te.npy", mmap_mode="r")

    with (OUT / "summit_v1_s2trk_e88_i54_20261115_192113_v1.json").open("r", encoding="utf-8") as f:
        sub_v1 = json.load(f)

    pal = v4d["pal"]
    cube = build_palette_cube(pal)
    col_te = v4d["col_te"].astype(bool)
    cons_te = v4f["cons_te"]
    c1_cal = v4c["convnext_tiny"]["te_z_cal"]
    c2_cal = v4c["convnext_tiny_s2"]["te_z_cal"]
    c_avg = (0.6 * c1_cal + 0.4 * c2_cal).astype(np.float32)

    tracks_wide = fg["IR"]["te_tracks_wide"]
    trk_c_mean = c_avg.copy()
    for grp in tracks_wide:
        if len(grp) > 1:
            idx = np.array(grp, dtype=np.int64)
            trk_c_mean[idx] = c_avg[idx].mean()

    te_slices = fir["te_slices"]
    ir_te = [fr for fr in ds["test_frames"] if fr["mod"] == "IR"]
    ir_te_map = {fr["key"]: fr for fr in ir_te}

    N_te = len(col_te)
    t_med_te = np.zeros(N_te, dtype=np.float32)
    in_spike_te = np.zeros(N_te, dtype=np.float32)
    in_tophat_te = np.zeros(N_te, dtype=np.float32)
    white_core_te = np.zeros(N_te, dtype=np.float32)
    in_v1_te = np.zeros(N_te, dtype=bool)
    row_frame_key = np.empty(N_te, dtype=object)
    row_local_idx = np.zeros(N_te, dtype=np.int32)

    t_flat_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    print("Computing interior vignetting-removed metrics on all 200 COLOR frames...")
    for fr in ir_te:
        k = fr["key"]
        s, e = te_slices[k]
        if e <= s:
            continue
        row_frame_key[s:e] = k
        row_local_idx[s:e] = np.arange(e - s, dtype=np.int32)
        if not col_te[s]:
            continue

        im = imread_u(fr["image"])
        h, w = im.shape[:2]
        t, t_flat, tophat5 = compute_frame_thermal_fields(im, True, cube)
        t_flat_cache[k] = (im, t_flat)

        v1_polys = [Polygon(o["points"]).buffer(0) for o in sub_v1.get(k, []) if o["label"] == "hotspot"]
        polys = te_p[k]
        for i, pts in enumerate(polys):
            row = s + i
            if v1_polys:
                pp = Polygon(pts).buffer(0)
                for vp in v1_polys:
                    if pp.intersection(vp).area / max(pp.union(vp).area, 1e-6) >= 0.5:
                        in_v1_te[row] = True
                        break
            x0, y0, x1, y1, mask = panel_eroded_mask(pts, h, w)
            if mask.size == 0 or int(mask.sum()) == 0:
                continue
            m_bool = mask > 0
            sub_t = t[y0:y1, x0:x1][m_bool]
            sub_th = tophat5[y0:y1, x0:x1][m_bool]
            t_med_te[row] = float(np.median(sub_t))
            in_spike_te[row] = float(np.percentile(sub_t, 99.5) - t_med_te[row])
            in_tophat_te[row] = float(sub_th.max())

            sub_bgr = im[y0:y1, x0:x1][m_bool]
            b_ch = sub_bgr[:, 0].astype(np.float32)
            g_ch = sub_bgr[:, 1].astype(np.float32)
            r_ch = sub_bgr[:, 2].astype(np.float32)
            hot_sel = (r_ch > 235.0) & (g_ch > 210.0)
            if np.any(hot_sel):
                white_core_te[row] = float(b_ch[hot_sel].max() - np.median(b_ch[hot_sel]))

    # --- Quantitative Tables ---
    print("\n=== TABLE 1: COLOR PANELS in_tophat DISTRIBUTION BY t_med BUCKET ===")
    col_idx = np.flatnonzero(col_te)
    for b_name, bm in [
        ("ALL COLOR", np.ones(len(col_idx), dtype=bool)),
        ("t_med < 180", t_med_te[col_idx] < 180.0),
        ("180 <= t_med < 205", (t_med_te[col_idx] >= 180.0) & (t_med_te[col_idx] < 205.0)),
        ("t_med >= 205", t_med_te[col_idx] >= 205.0),
    ]:
        sub = col_idx[bm]
        th_vals = in_tophat_te[sub]
        v4_hit = cons_te[sub] >= 0.675
        parts = []
        for th in (8, 12, 16, 20, 25):
            m = th_vals >= th
            parts.append(f">={th}: {int(m.sum())} (V4={int((m & v4_hit).sum())}, miss={int((m & ~v4_hit).sum())})")
        print(f"  {b_name:20s} (N={len(sub):5d}, V4={int(v4_hit.sum()):3d}): " + " | ".join(parts))

    print("\n=== TABLE 2: TRAIN G02 (190 pos vs 15,596 neg) APPLES-TO-APPLES in_tophat CALIBRATION ===")
    y_tr = fir["y_anom"]
    grp_tr = fir["row_groups"]
    tr_slices = fir["tr_slices"]
    ir_tr_map = {fr["key"]: fr for fr in ds["train_frames"] if fr["mod"] == "IR"}
    g02_th_pos, g02_th_neg = [], []
    g02_sp_pos, g02_sp_neg = [], []
    for k, (s, e) in tr_slices.items():
        if e <= s or grp_tr[s] != "G02":
            continue
        im = imread_u(ir_tr_map[k]["image"])
        h, w = im.shape[:2]
        t, _, tophat5 = compute_frame_thermal_fields(im, False, cube)
        for i, pts in enumerate(oof_p[k]):
            x0, y0, x1, y1, mask = panel_eroded_mask(pts, h, w)
            if mask.size == 0 or int(mask.sum()) == 0:
                continue
            m_bool = mask > 0
            sub_t = t[y0:y1, x0:x1][m_bool]
            sp = float(np.percentile(sub_t, 99.5) - np.median(sub_t))
            thv = float(tophat5[y0:y1, x0:x1][m_bool].max())
            if y_tr[s + i] == 1:
                g02_th_pos.append(thv)
                g02_sp_pos.append(sp)
            else:
                g02_th_neg.append(thv)
                g02_sp_neg.append(sp)
    pos_th = np.array(g02_th_pos)
    neg_th = np.array(g02_th_neg)
    pos_sp = np.array(g02_sp_pos)
    neg_sp = np.array(g02_sp_neg)
    print(f"  G02 POS (n={len(pos_th):3d}) in_tophat: p10={np.percentile(pos_th,10):.2f} p25={np.percentile(pos_th,25):.2f} med={np.median(pos_th):.2f} p90={np.percentile(pos_th,90):.2f}")
    print(f"  G02 NEG (n={len(neg_th):5d}) in_tophat: p95={np.percentile(neg_th,95):.2f} p99={np.percentile(neg_th,99):.2f} p999={np.percentile(neg_th,99.9):.2f}")
    for th in (8, 12, 16, 20, 25):
        print(f"    G02 in_tophat >= {th:2d}: pos={int((pos_th>=th).sum()):3d}/{len(pos_th)} ({100*(pos_th>=th).mean():.1f}%) | neg={int((neg_th>=th).sum()):4d}/{len(neg_th)} ({100*(neg_th>=th).mean():.2f}%)")
    print(f"  G02 POS in_spike med={np.median(pos_sp):.2f} | NEG p99={np.percentile(neg_sp,99):.2f}")

    print("\n=== TABLE 3: EO CRACK TEST SCORE COUNTS (artifacts_v1) ===")
    eo_s2 = mr1["EO"]["s2"]
    sc_eo = eo_s2.get("te_s2", eo_s2.get("te_direct"))
    print("  EO te_s2 keys:", list(eo_s2.keys()))
    eo_counts = {t: int((sc_eo >= t).sum()) for t in (0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.875)}
    print(f"  EO crack counts (N={len(sc_eo)}): {eo_counts}")

    # --- Montage 1: v5_audit_color_c_buckets.jpg ---
    print("\nBuilding v5_audit_color_c_buckets.jpg...")
    rng = np.random.default_rng(42)
    buckets = [
        (">=1.6", 1.6, 99.0),
        ("1.4-1.6", 1.4, 1.6),
        ("1.2-1.4", 1.2, 1.4),
        ("1.0-1.2", 1.0, 1.2),
        ("0.8-1.0", 0.8, 1.0),
    ]
    row_imgs = []
    for b_lbl, lo, hi in buckets:
        cands = col_idx[(trk_c_mean[col_idx] >= lo) & (trk_c_mean[col_idx] < hi)]
        # Spread across different frames first
        by_fr = defaultdict(list)
        for r in cands:
            by_fr[row_frame_key[r]].append(int(r))
        chosen = []
        fkeys = list(by_fr.keys())
        rng.shuffle(fkeys)
        for fk in fkeys:
            chosen.append(int(rng.choice(by_fr[fk])))
            if len(chosen) >= 10:
                break
        if len(chosen) < 10 and len(cands) > len(chosen):
            rem = [int(r) for r in cands if int(r) not in chosen]
            rng.shuffle(rem)
            chosen.extend(rem[: 10 - len(chosen)])

        tiles = []
        for r in chosen:
            fk = row_frame_key[r]
            li = int(row_local_idx[r])
            im = t_flat_cache[fk][0]
            top_tile = extract_context_crop(im, te_p[fk][li], scale=2.4, out_size=120)
            ch2 = tensors_te[r, :, :, 2]
            ch2_bgr = cv2.cvtColor(cv2.resize(ch2, (120, 120), interpolation=cv2.INTER_LINEAR), cv2.COLOR_GRAY2BGR)
            cv2.putText(
                top_tile,
                f"{b_lbl}",
                (3, 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (255, 255, 255),
                1,
            )
            cv2.putText(
                ch2_bgr,
                f"c{c_avg[r]:.2f} s{cons_te[r]:.2f} v{int(in_v1_te[r])}",
                (2, 114),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.33,
                (0, 255, 255),
                1,
            )
            tiles.append(np.vstack([top_tile, ch2_bgr]))
        while len(tiles) < 10:
            tiles.append(np.zeros((240, 120, 3), dtype=np.uint8))
        row_imgs.append(np.hstack(tiles))
    m1_path = SCRATCH / "v5_audit_color_c_buckets.jpg"
    imwrite_u(m1_path, np.vstack(row_imgs), quality=90)

    # --- Montage 2: v5_audit_color_bright_missed.jpg ---
    print("Building v5_audit_color_bright_missed.jpg...")
    miss_cands = col_idx[(t_med_te[col_idx] >= 195.0) & (cons_te[col_idx] < 0.45)]
    miss_sorted = miss_cands[np.argsort(-in_tophat_te[miss_cands])]
    picked: list[int] = []
    per_fr_cnt: dict[str, int] = defaultdict(int)
    for r in miss_sorted:
        fk = row_frame_key[int(r)]
        if per_fr_cnt[fk] >= 2:
            continue
        per_fr_cnt[fk] += 1
        picked.append(int(r))
        if len(picked) >= 30:
            break

    m2_rows = []
    for row_i in range(5):
        row_tiles = []
        for col_i in range(6):
            idx_p = row_i * 6 + col_i
            if idx_p >= len(picked):
                row_tiles.append(np.zeros((140, 280, 3), dtype=np.uint8))
                continue
            r = picked[idx_p]
            fk = row_frame_key[r]
            li = int(row_local_idx[r])
            im, t_flat = t_flat_cache[fk]
            pts = te_p[fk][li]
            left = extract_context_crop(im, pts, scale=2.4, out_size=140)
            # Normalize t_flat locally around [-25, +45] for crisp visualization
            tf_u8 = np.clip((t_flat + 25.0) * (255.0 / 70.0), 0, 255).astype(np.uint8)
            tf_bgr = cv2.cvtColor(tf_u8, cv2.COLOR_GRAY2BGR)
            right = extract_context_crop(tf_bgr, pts, scale=2.4, out_size=140)
            fid = fk.split("/")[-1].replace(".jpg", "")
            cv2.putText(left, f"{fid} m={t_med_te[r]:.0f}", (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1)
            cv2.putText(right, f"th={in_tophat_te[r]:.1f} c={c_avg[r]:.2f} s={cons_te[r]:.2f}", (3, 134), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 255, 255), 1)
            row_tiles.append(np.hstack([left, right]))
        m2_rows.append(np.hstack(row_tiles))
    m2_path = SCRATCH / "v5_audit_color_bright_missed.jpg"
    imwrite_u(m2_path, np.vstack(m2_rows), quality=90)

    # --- Montage 3: v5_audit_color_fullframes.jpg ---
    print("Building v5_audit_color_fullframes.jpg...")
    ff_ids = ["test_069", "test_119", "test_168", "test_211", "test_328", "test_501"]
    ff_tiles = []
    for fid in ff_ids:
        k = f"test/IR/image/{fid}.jpg"
        im = t_flat_cache[k][0].copy()
        s, e = te_slices[k]
        polys = te_p[k]
        c_v4 = c_trk = c_cy = 0
        for i, pts in enumerate(polys):
            row = s + i
            arr = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
            if cons_te[row] >= 0.675:
                cv2.polylines(im, [arr], True, (0, 255, 0), 3)
                c_v4 += 1
            elif trk_c_mean[row] >= 1.2:
                cv2.polylines(im, [arr], True, (0, 255, 255), 2)
                c_trk += 1
            elif in_tophat_te[row] >= 12.0 and t_med_te[row] >= 195.0:
                cv2.polylines(im, [arr], True, (255, 255, 0), 1)
                c_cy += 1
        vis = cv2.resize(im, (800, 640), interpolation=cv2.INTER_LINEAR)
        cv2.putText(
            vis,
            f"{fid} n={e-s} | V4(grn)={c_v4} +trk>=1.2(yel)={c_trk} +tophat>=12&m>=195(cyn)={c_cy}",
            (10, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
        )
        ff_tiles.append(vis)
    m3_grid = np.vstack([np.hstack(ff_tiles[:3]), np.hstack(ff_tiles[3:])])
    m3_path = SCRATCH / "v5_audit_color_fullframes.jpg"
    imwrite_u(m3_path, m3_grid, quality=90)

    # --- Montage 4: v5_audit_mono_wide_neg.jpg ---
    print("Building v5_audit_mono_wide_neg.jpg...")
    parent = {fr["key"]: fr["key"] for fr in ir_te}
    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    for grp in tracks_wide:
        if len(grp) > 1:
            fs = list({row_frame_key[i] for i in grp if row_frame_key[i] is not None})
            for j in range(1, len(fs)):
                union(fs[0], fs[j])
    comps_by_root = defaultdict(list)
    for fr in ir_te:
        comps_by_root[find(fr["key"])].append(fr["key"])

    comp00 = comps_by_root[find("test/IR/image/test_009.jpg")]
    comp07 = comps_by_root[find("test/IR/image/test_021.jpg")]

    def pick_top6(c_keys: list[str], anchor_key: str) -> list[str]:
        scored = []
        for k in c_keys:
            s, e = te_slices[k]
            mx = float(cons_te[s:e].max()) if e > s else 0.0
            scored.append((mx, k))
        scored.sort(key=lambda x: -x[0])
        res = [anchor_key]
        for _, k in scored:
            if k not in res:
                res.append(k)
            if len(res) >= 6:
                break
        return res

    sel_neg = pick_top6(comp00, "test/IR/image/test_009.jpg") + pick_top6(comp07, "test/IR/image/test_021.jpg")
    m4_tiles = []
    for idx_k, k in enumerate(sel_neg):
        im = imread_u(ir_te_map[k]["image"])
        s, e = te_slices[k]
        polys = te_p[k]
        sc = cons_te[s:e]
        if len(sc) > 0:
            order = np.argsort(-sc)[:2]
            for pi in order:
                arr = np.array(polys[int(pi)], dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(im, [arr], True, (0, 255, 255), 2)
                cx, cy = int(arr[:, 0, 0].mean()), int(arr[:, 0, 1].mean())
                cv2.putText(im, f"{sc[int(pi)]:.2f}", (max(0, cx - 18), max(15, cy - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        vis = cv2.resize(im, (480, 384), interpolation=cv2.INTER_LINEAR)
        tag = "Comp00" if idx_k < 6 else "Comp07"
        fid = k.split("/")[-1].replace(".jpg", "")
        mx = float(sc.max()) if len(sc) > 0 else 0.0
        cv2.putText(vis, f"{tag} {fid} n={e-s} max={mx:.2f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1)
        m4_tiles.append(vis)
    m4_grid = np.vstack([np.hstack(m4_tiles[r * 4 : (r + 1) * 4]) for r in range(3)])
    m4_path = SCRATCH / "v5_audit_mono_wide_neg.jpg"
    imwrite_u(m4_path, m4_grid, quality=90)

    print("\nSaved 4 audit montages:")
    for p in (m1_path, m2_path, m3_path, m4_path):
        print(f"  {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
