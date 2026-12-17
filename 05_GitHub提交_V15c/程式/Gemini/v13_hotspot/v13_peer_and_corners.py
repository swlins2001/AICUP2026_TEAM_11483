"""V13 Step 1: Peer Uniqueness Features (Same-Relative-Pos Neighbor Delta & Co-Lighting) + Guarded Corner Recovery Ablation."""
from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCH_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache", "torch"))

import sys
import pickle
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from shapely.geometry import Polygon
from shapely.strtree import STRtree

# Compatibility shim for unpickling numpy 2.x arrays under numpy 1.26.x (placed AFTER cv2 import!)
try:
    import numpy._core.numeric  # noqa: F401
except ImportError:
    sys.modules["numpy._core"] = np.core
    sys.modules["numpy._core.numeric"] = np.core.numeric
    sys.modules["numpy._core.multiarray"] = np.core.multiarray
    _sys_umath = getattr(np.core, "umath", None)
    if _sys_umath is not None:
        sys.modules["numpy._core.umath"] = _sys_umath

CODE_DIR = Path(__file__).resolve().parents[1]
V4_DIR = CODE_DIR / "v4_hotspot"
V7_DIR = CODE_DIR / "v7_hotspot"
V11_DIR = CODE_DIR / "v11_hotspot"
V12_DIR = CODE_DIR / "v12_hotspot"
for _p in (str(CODE_DIR), str(V4_DIR), str(V7_DIR), str(V11_DIR), str(V12_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gemini_common as gc
import v4_train_fusion as v4tf
import v7_build_tarc as v7bt

ART4 = CODE_DIR / "artifacts_v4"
ART11 = CODE_DIR / "artifacts_v11"
ART12 = CODE_DIR / "artifacts_v12"
ART13 = CODE_DIR / "artifacts_v13"
ART13.mkdir(parents=True, exist_ok=True)


def compute_peer_features_split(
    keys: list[str],
    slices: dict[str, tuple[int, int]],
    polys_dict: dict[str, list[Any]],
    c6_arr: np.ndarray,
    tag: str,
) -> dict[str, np.ndarray]:
    """Compute Same-Row / K=6 Compatible Neighbor Same-Relative-Position (u, v) Features."""
    N = len(c6_arr)
    nbr_delta = np.zeros(N, dtype=np.float32)
    nbr_colight = np.zeros(N, dtype=np.float32)
    own_pk_arr = np.zeros(N, dtype=np.float32)
    ch2_p99_arr = np.zeros(N, dtype=np.float32)
    ch2_max_arr = np.zeros(N, dtype=np.float32)

    K3 = np.ones((3, 3), dtype=np.uint8)
    K15 = np.ones((15, 15), dtype=np.uint8)
    t0 = time.time()

    for fi, k in enumerate(keys):
        s, e = slices[k]
        if e <= s:
            continue
        polys = polys_dict[k]
        n = e - s
        cents = np.array([np.asarray(p, dtype=np.float32).mean(axis=0) for p in polys], dtype=np.float32)
        areas = np.array([max(float(cv2.contourArea(np.asarray(p, dtype=np.float32))), 1.0) for p in polys], dtype=np.float32)

        crops = np.asarray(c6_arr[s:e])
        ch1 = crops[:, :, :, 1].astype(np.float32)
        ch2 = crops[:, :, :, 2].astype(np.float32)
        ch5 = crops[:, :, :, 5] > 127
        ch1_mp = np.array([cv2.dilate(ch1[j], K15) for j in range(n)], dtype=np.float32)

        H8, W8 = ch1.shape[1], ch1.shape[2]
        for j in range(n):
            gi = s + j
            m = ch5[j]
            me = cv2.erode(m.astype(np.uint8), K3, iterations=1) > 0
            if int(me.sum()) < 16:
                me = m
            if int(me.sum()) < 4:
                continue

            ch2_vals = ch2[j][me]
            ch2_p99_arr[gi] = float(np.percentile(ch2_vals, 99.0))
            ch2_max_arr[gi] = float(ch2_vals.max())

            vals = np.where(me, ch1[j], -1.0)
            uy, ux = divmod(int(np.argmax(vals)), W8)
            own_pk = float(ch1[j, uy, ux])
            own_pk_arr[gi] = own_pk

            d2 = np.sum((cents - cents[j]) ** 2, axis=1)
            d2[j] = 1e18
            ar = areas / max(float(areas[j]), 1.0)
            compat = np.where((ar >= 0.65) & (ar <= 1.55))[0]
            compat = compat[compat != j]
            if len(compat) == 0:
                nbr_delta[gi] = own_pk - 128.0
                nbr_colight[gi] = 0.0
                continue

            nn = compat[np.argsort(d2[compat])[:6]]
            v_same = np.maximum(
                ch1_mp[nn, uy, ux],
                ch1_mp[nn, (H8 - 1) - uy, (W8 - 1) - ux],
            )
            nbr_delta[gi] = own_pk - float(np.median(v_same))
            thresh = max(own_pk - 22.0, 155.0)
            nbr_colight[gi] = float((v_same >= thresh).mean())

        if (fi + 1) % 300 == 0 or (fi + 1) == len(keys):
            gc.log(f"  [Peer {tag}] {fi + 1}/{len(keys)} frames ({time.time() - t0:.1f}s)")

    return {
        "nbr_delta": nbr_delta,
        "nbr_colight": nbr_colight,
        "own_pk": own_pk_arr,
        "ch2_p99": ch2_p99_arr,
        "ch2_max": ch2_max_arr,
    }


def _clip_box(box: np.ndarray, w: int, h: int) -> np.ndarray:
    out = box.copy().astype(np.float32)
    out[:, 0] = np.clip(out[:, 0], 0.0, float(w) - 0.01)
    out[:, 1] = np.clip(out[:, 1], 0.0, float(h) - 0.01)
    return out


def _maybe_recover_corner(
    pts: Any,
    poly_idx: int,
    shapely_polys: list[Polygon],
    tree: STRtree,
    thermal_map: np.ndarray,
    med_area: float,
    n_panels: int,
) -> tuple[bool, list[list[float]], dict[str, float]]:
    """Guarded hot-corner quadrilateral recovery (wide-field n>=28 only)."""
    diag: dict[str, float] = {}
    if n_panels < 28:
        return False, pts, diag

    arr = np.asarray(pts, dtype=np.float32)
    if len(arr) < 3:
        return False, pts, diag
    area_orig = float(cv2.contourArea(arr))
    if area_orig < 20.0:
        return False, pts, diag

    rect = cv2.minAreaRect(arr)
    rw, rh = rect[1]
    if rw < 3.0 or rh < 3.0:
        return False, pts, diag
    H, W = thermal_map.shape[:2]
    box = _clip_box(cv2.boxPoints(rect), W, H)
    area_box = float(cv2.contourArea(box))
    if area_box <= 1e-6:
        return False, pts, diag

    # Guard 1: genuinely clipped corner, not degenerate fragment
    rr = area_orig / area_box
    if not (0.55 <= rr < 0.94):
        return False, pts, diag

    # Guard 2: matches frame panel scale
    rel_a = area_box / max(med_area, 1.0)
    if not (0.60 <= rel_a <= 1.45):
        return False, pts, diag

    # Guard 4: no intrusion into neighboring panels (<5% overlap)
    p_box = gc.as_polygon(box)
    if (not p_box.is_valid) or p_box.area <= 1e-6:
        return False, pts, diag
    max_ov = 0.0
    for cand_i in tree.query(p_box):
        ci = int(cand_i)
        if ci == poly_idx:
            continue
        other = shapely_polys[ci]
        if not other.intersects(p_box):
            continue
        inter = other.intersection(p_box).area
        ov = inter / min(max(p_box.area, 1e-6), max(other.area, 1e-6))
        if ov > max_ov:
            max_ov = float(ov)
            if max_ov >= 0.05:
                return False, pts, diag

    # Guard 3: missing corner (box \ pts) contains real thermal peak
    x0 = max(0, int(np.floor(box[:, 0].min())) - 1)
    y0 = max(0, int(np.floor(box[:, 1].min())) - 1)
    x1 = min(W, int(np.ceil(box[:, 0].max())) + 2)
    y1 = min(H, int(np.ceil(box[:, 1].max())) + 2)
    if x1 <= x0 + 2 or y1 <= y0 + 2:
        return False, pts, diag

    m_poly = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    m_rect = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.fillPoly(m_poly, [np.round(arr - np.array([x0, y0], dtype=np.float32)).astype(np.int32)], 1)
    cv2.fillPoly(m_rect, [np.round(box - np.array([x0, y0], dtype=np.float32)).astype(np.int32)], 1)
    m_in = m_poly == 1
    m_diff = (m_rect == 1) & (~m_in)
    if int(m_diff.sum()) < 4 or int(m_in.sum()) < 10:
        return False, pts, diag

    t_crop = thermal_map[y0:y1, x0:x1]
    in_vals = t_crop[m_in]
    diff_vals = t_crop[m_diff]
    rect_vals = t_crop[m_rect == 1]

    in_p90 = float(np.percentile(in_vals, 90.0))
    rect_p90 = float(np.percentile(rect_vals, 90.0))
    pos_res = np.maximum(t_crop - rect_p90, 0.0)
    tot_res = float(pos_res[m_rect == 1].sum())
    out_res = float(pos_res[m_diff].sum())
    out_high_res_frac = out_res / max(tot_res, 1e-6)
    out_max = float(diff_vals.max())

    if out_high_res_frac < 0.35 or out_max <= (in_p90 + 10.0):
        return False, pts, diag

    diag = {
        "rr": float(rr),
        "rel_a": float(rel_a),
        "max_ov": float(max_ov),
        "out_high_res_frac": float(out_high_res_frac),
        "out_max": float(out_max),
        "in_p90": float(in_p90),
    }
    rec_pts = [[round(float(x), 2), round(float(y), 2)] for x, y in box]
    return True, rec_pts, diag


def run_corner_recovery_ablation(
    ds: dict[str, Any],
    oof_polys: dict[str, list[Any]],
    te_polys: dict[str, list[Any]],
    tr_keys: list[str],
    tr_slices: dict[str, tuple[int, int]],
    te_keys: list[str],
    te_slices: dict[str, tuple[int, int]],
    col_te: np.ndarray,
    t_tbl: np.ndarray,
) -> dict[str, Any]:
    """Run strict Train OOF guarded corner recovery ablation on V11 + V4 masks, and precompute Test candidates."""
    with (ART11 / "v11_fusion_results.pkl").open("rb") as f:
        f11 = pickle.load(f)
    with (ART4 / "v4_fusion_results.pkl").open("rb") as f:
        f4 = pickle.load(f)

    v11_mask = f11["nested_mask"].astype(bool)
    # Also check V4 consensus mask if present
    v4_mask = None
    for mk in ("nested_mask", "consensus_mask"):
        if mk in f4:
            v4_mask = np.asarray(f4[mk], dtype=bool)
            break

    by_key_tr = {m["key"]: m for m in ds["train_frames"] if m["mod"] == "IR"}
    by_key_te = {m["key"]: m for m in ds["test_frames"] if m["mod"] == "IR"}

    # 1. Precompute recovered candidates for Train IR
    oof_polys_rec: dict[str, list[Any]] = {}
    tr_changed = np.zeros(sum(e - s for s, e in tr_slices.values()), dtype=bool)
    tr_changed_pos = 0
    for k in tr_keys:
        s, e = tr_slices[k]
        polys = oof_polys[k]
        n_p = len(polys)
        if n_p < 28:
            oof_polys_rec[k] = polys
            continue
        im = gc.read_im(by_key_tr[k]["image"])
        tmap = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
        areas = [max(float(cv2.contourArea(np.asarray(p, dtype=np.float32))), 1.0) for p in polys]
        med_a = float(np.median(areas))
        sp_list = [gc.as_polygon(p) for p in polys]
        tree = STRtree(sp_list)
        new_polys = []
        for j, p in enumerate(polys):
            ok, rec_p, _ = _maybe_recover_corner(p, j, sp_list, tree, tmap, med_a, n_p)
            if ok:
                tr_changed[s + j] = True
                if v11_mask[s + j]:
                    tr_changed_pos += 1
                new_polys.append(rec_p)
            else:
                new_polys.append(p)
        oof_polys_rec[k] = new_polys

    gc.log(f"[Corner Recovery Train] Total eligible={int(tr_changed.sum())}, among V11 nested hotspots={tr_changed_pos}")

    # Evaluate exact TIoU before vs after on Train OOF
    pos_bef, emp_bef = v4tf.precompute_exact_ir_tiou(tr_keys, tr_slices, by_key_tr, oof_polys)
    pos_aft, emp_aft = v4tf.precompute_exact_ir_tiou(tr_keys, tr_slices, by_key_tr, oof_polys_rec)

    def _eval_groups(mask: np.ndarray, tag: str) -> dict[str, float]:
        res = {}
        f1_all, r_all, p_all, ng, np_ = v4tf.eval_exact_tiou(mask, pos_bef, emp_bef)
        f1_all2, r_all2, p_all2, _, _ = v4tf.eval_exact_tiou(mask, pos_aft, emp_aft)
        res["ALL_before"] = float(f1_all)
        res["ALL_after"] = float(f1_all2)
        gc.log(f"  [{tag} ALL] {f1_all:.5f} (R={r_all:.4f}, P={p_all:.4f}) -> {f1_all2:.5f} (R={r_all2:.4f}, P={p_all2:.4f}) | delta={f1_all2 - f1_all:+.5f}")
        for g in ("G01", "G02", "G03", "G04"):
            g1, _, _, _, _ = v4tf.eval_exact_tiou(mask, pos_bef, emp_bef, subset_groups={g})
            g2, _, _, _, _ = v4tf.eval_exact_tiou(mask, pos_aft, emp_aft, subset_groups={g})
            res[f"{g}_before"] = float(g1)
            res[f"{g}_after"] = float(g2)
            gc.log(f"    {g}: {g1:.5f} -> {g2:.5f} ({g2 - g1:+.5f})")
        return res

    m_v11 = _eval_groups(v11_mask, "V11_nested")
    m_v4 = _eval_groups(v4_mask, "V4_mask") if v4_mask is not None else {}

    # Check solar_panel TIoU impact on wide frames (before vs after)
    sp_r_b = sp_s_b = sp_r_a = sp_s_a = 0.0
    sp_g = sp_p = 0
    for k in tr_keys:
        s, e = tr_slices[k]
        if (e - s) < 28 or not tr_changed[s:e].any():
            continue
        gt = by_key_tr[k]["evaluation_gt"]
        st_b = gc.tiou_stats(gt, [{"label": "solar_panel", "points": p} for p in oof_polys[k]])["solar_panel"]
        st_a = gc.tiou_stats(gt, [{"label": "solar_panel", "points": p} for p in oof_polys_rec[k]])["solar_panel"]
        sp_r_b += st_b[0]; sp_s_b += st_b[1]
        sp_r_a += st_a[0]; sp_s_a += st_a[1]
        sp_g += int(st_b[2]); sp_p += int(st_b[3])
    if sp_g > 0 and sp_p > 0:
        def _f1(r, s_, g, p_):
            rr, pp = r / g, s_ / p_
            return 2 * rr * pp / max(rr + pp, 1e-9)
        sp_b_f1 = _f1(sp_r_b, sp_s_b, sp_g, sp_p)
        sp_a_f1 = _f1(sp_r_a, sp_s_a, sp_g, sp_p)
        gc.log(f"  [Wide Changed-Frames solar_panel TIoU] {sp_b_f1:.5f} -> {sp_a_f1:.5f} ({sp_a_f1 - sp_b_f1:+.5f})")
    else:
        sp_b_f1 = sp_a_f1 = 0.0

    # Strict Acceptance Gate from plan:
    # enable ONLY IF G02 improves by >= +0.010 AND G04 drops by <= 0.0005 AND ALL strictly improves
    d_all = m_v11["ALL_after"] - m_v11["ALL_before"]
    d_g02 = m_v11["G02_after"] - m_v11["G02_before"]
    d_g04 = m_v11["G04_after"] - m_v11["G04_before"]
    enable_corner_recovery = bool((d_g02 >= 0.010) and (d_g04 >= -0.0005) and (d_all > 0.0))
    gc.log(
        f"[Corner Recovery Gate] d_ALL={d_all:+.5f}, d_G02={d_g02:+.5f} (need>=+0.010), "
        f"d_G04={d_g04:+.5f} (need>=-0.0005) -> enable_corner_recovery={enable_corner_recovery}"
    )

    # 2. Precompute eligible Test recovered polygons (both COLOR and MONO_WIDE)
    N_te = len(col_te)
    te_rec_map: dict[int, list[list[float]]] = {}
    te_rec_diag: dict[int, dict[str, Any]] = {}
    cnt_col = cnt_mono = 0
    for k in te_keys:
        s, e = te_slices[k]
        polys = te_polys[k]
        n_p = len(polys)
        if n_p < 28:
            continue
        is_c = bool(col_te[s])
        im = gc.read_im(by_key_te[k]["image"])
        if is_c:
            tmap = v7bt.to_tarc_map(im, t_tbl).astype(np.float32)
        else:
            tmap = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
        areas = [max(float(cv2.contourArea(np.asarray(p, dtype=np.float32))), 1.0) for p in polys]
        med_a = float(np.median(areas))
        sp_list = [gc.as_polygon(p) for p in polys]
        tree = STRtree(sp_list)
        for j, p in enumerate(polys):
            ok, rec_p, dinfo = _maybe_recover_corner(p, j, sp_list, tree, tmap, med_a, n_p)
            if ok:
                gi = s + j
                te_rec_map[gi] = rec_p
                dinfo["key"] = k
                dinfo["j"] = j
                dinfo["is_color"] = is_c
                te_rec_diag[gi] = dinfo
                if is_c:
                    cnt_col += 1
                else:
                    cnt_mono += 1

    gc.log(f"[Corner Recovery Test Candidates] eligible total={len(te_rec_map)} (COLOR={cnt_col}, MONO_WIDE={cnt_mono})")

    return {
        "enable_corner_recovery": enable_corner_recovery,
        "metrics_v11": m_v11,
        "metrics_v4": m_v4,
        "sp_changed_frames_tiou": (float(sp_b_f1), float(sp_a_f1)),
        "tr_changed_count": int(tr_changed.sum()),
        "tr_changed_pos_v11": int(tr_changed_pos),
        "te_rec_map": te_rec_map,
        "te_rec_diag": te_rec_diag,
    }


def main() -> None:
    t0 = time.time()
    ds = gc.load_dataset_index()
    with (gc.ART_DIR / "oof_polygons_v1.pkl").open("rb") as f:
        oof_polys = pickle.load(f)
    with (gc.ART_DIR / "test_polygons_v1.pkl").open("rb") as f:
        te_polys = pickle.load(f)
    with (ART12 / "v12_c6_meta.pkl").open("rb") as f:
        c6m = pickle.load(f)

    c6_tr = np.load(ART12 / "v12_c6_tr.npy", mmap_mode="r")
    c6_te = np.load(ART12 / "v12_c6_te.npy", mmap_mode="r")

    tr_keys, tr_slices = c6m["tr_keys"], c6m["tr_slices"]
    te_keys, te_slices = c6m["te_keys"], c6m["te_slices"]
    col_te = np.asarray(c6m["col_te"], dtype=bool)

    gc.log("=== V13 Step 1A: Computing Same-Relative-Position Peer Uniqueness Features ===")
    tr_peer = compute_peer_features_split(tr_keys, tr_slices, oof_polys, c6_tr, "Train")
    te_peer = compute_peer_features_split(te_keys, te_slices, te_polys, c6_te, "Test")

    peer_out = {"tr": tr_peer, "te": te_peer}
    peer_p = ART13 / "v13_peer_feats.pkl"
    with peer_p.with_suffix(".tmp").open("wb") as f:
        pickle.dump(peer_out, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(peer_p.with_suffix(".tmp"), peer_p)
    gc.log(f"Saved peer features -> {peer_p}")

    gc.log("\n=== V13 Step 1B: Guarded Hot-Corner Recovery Ablation (Strict Train OOF Gate) ===")
    by_key_te = {m["key"]: m for m in ds["test_frames"] if m["mod"] == "IR"}
    col_frames = [k for k in te_keys if te_slices[k][1] > te_slices[k][0] and col_te[te_slices[k][0]]]
    _, t_tbl, _ = v7bt.build_ironbow_tarc_lut(by_key_te, col_frames)
    corner_out = run_corner_recovery_ablation(
        ds, oof_polys, te_polys, tr_keys, tr_slices, te_keys, te_slices, col_te, t_tbl
    )
    corner_p = ART13 / "v13_corner_recovery.pkl"
    with corner_p.with_suffix(".tmp").open("wb") as f:
        pickle.dump(corner_out, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(corner_p.with_suffix(".tmp"), corner_p)
    gc.log(f"Saved corner recovery -> {corner_p} (total {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
