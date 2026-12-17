"""V12 Step 1: Build 100% Shift-Proof Thermal-Verified COLOR Multi-View Tracks."""
from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import collections
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from shapely.geometry import Polygon

CODE_DIR = Path(__file__).resolve().parents[1]
V11_DIR = CODE_DIR / "v11_hotspot"
for _p in (str(CODE_DIR), str(V11_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

import gemini_common as gc
import v11_build_color_tracks as v11ct

ART7 = CODE_DIR / "artifacts_v7"
ART8 = CODE_DIR / "artifacts_v8"
ART11 = CODE_DIR / "artifacts_v11"
ART12 = CODE_DIR / "artifacts_v12"
ART12.mkdir(parents=True, exist_ok=True)


def _zscore(x: np.ndarray) -> np.ndarray:
    m = float(np.mean(x))
    s = float(np.std(x)) + 1e-6
    return ((x - m) / s).astype(np.float32)


def _shifted_corr(
    polys_a: list[list[list[float]]],
    polys_b: list[list[list[float]]],
    M: np.ndarray,
    fp_a: np.ndarray,
    fp_b: np.ndarray,
    dx: float,
    dy: float,
) -> float:
    """Shift warped centroids A by (dx, dy), greedily match to nearest B within 0.45*panel_dim, return Pearson r."""
    if not polys_a or not polys_b:
        return 0.0
    cents_aw = []
    for p in polys_a:
        arr = np.asarray(p, dtype=np.float32)
        pw = cv2.transform(arr.reshape(1, -1, 2), M)[0]
        cents_aw.append(pw.mean(axis=0))
    cents_aw = np.asarray(cents_aw, dtype=np.float32) + np.array([dx, dy], dtype=np.float32)
    cents_b = np.array([np.asarray(p, dtype=np.float32).mean(axis=0) for p in polys_b], dtype=np.float32)

    dmat = np.linalg.norm(cents_aw[:, None, :] - cents_b[None, :, :], axis=-1)
    max_d = 0.55 * max(float(np.hypot(dx, dy)), 20.0)
    # Bijective nearest within max_d
    best_b = np.argmin(dmat, axis=1)
    best_a = np.argmin(dmat, axis=0)
    va, vb = [], []
    for ia in range(len(polys_a)):
        ib = int(best_b[ia])
        if best_a[ib] == ia and dmat[ia, ib] <= max_d:
            va.append(float(fp_a[ia]))
            vb.append(float(fp_b[ib]))
    if len(va) < 10:
        return 0.0
    va_a = np.asarray(va, dtype=np.float32)
    vb_a = np.asarray(vb, dtype=np.float32)
    if float(np.std(va_a)) < 1e-5 or float(np.std(vb_a)) < 1e-5:
        return 0.0
    return float(np.corrcoef(va_a, vb_a)[0, 1])


def build_clean_color_tracks(
    iou_min: float = 0.60,
    max_med_err: float = 2.5,
    min_bij: int = 18,
    min_r0: float = 0.60,
    min_r_margin: float = 0.25,
    max_track_len: int = 14,
) -> dict[str, Any]:
    t0 = time.time()
    with (ART11 / "v11_frame_index.pkl").open("rb") as f:
        idx = pickle.load(f)
    with (ART11 / "v11_color_tracks.pkl").open("rb") as f:
        ctrk11 = pickle.load(f)
    with (gc.ART_DIR / "test_polygons_v1.pkl").open("rb") as f:
        te_polys = pickle.load(f)
    with (ART7 / "v7_model_preds.pkl").open("rb") as f:
        v7p = pickle.load(f)
    with (ART8 / "v8_model_preds.pkl").open("rb") as f:
        v8p = pickle.load(f)
    with (ART8 / "v8_ctx135_meta.pkl").open("rb") as f:
        meta8 = pickle.load(f)

    te_keys = idx["te_keys"]
    te_slices = idx["te_slices"]
    te_is_color = idx["te_is_color"]
    col_fids = [fi for fi, c in enumerate(te_is_color) if c]
    col_idx = meta8["col_idx"]
    col_pos = {int(g): p for p, g in enumerate(col_idx)}
    N_te = sum(te_slices[k][1] - te_slices[k][0] for k in te_keys)

    # Anomaly fingerprint on ALL 16,390 COLOR polygons
    v7_col = v7p["v7_tarc_cnx"]["col_z"]
    v8_col = v8p["v8_ctx135_cnx"]["col_z"]
    dip_col = meta8["te_diag"]["dip_max"][col_idx]
    fp_col = _zscore(v7_col) + _zscore(v8_col) + 2.5 * (dip_col >= 32.0).astype(np.float32)
    fp_all = np.zeros(N_te, dtype=np.float32)
    fp_all[col_idx] = fp_col
    dip_all = meta8["te_diag"]["dip_max"]

    # Estimate typical (w, h) of panels per COLOR frame for +/- 1 grid shift test
    frame_wh: dict[int, tuple[float, float]] = {}
    for fi in col_fids:
        ws, hs = [], []
        for p in te_polys[te_keys[fi]]:
            arr = np.asarray(p, dtype=np.float32)
            ws.append(float(arr[:, 0].max() - arr[:, 0].min()))
            hs.append(float(arr[:, 1].max() - arr[:, 1].min()))
        frame_wh[fi] = (float(np.median(ws)) if ws else 30.0, float(np.median(hs)) if hs else 45.0)

    verified_edges = []
    rejected_stats = collections.Counter()

    gc.log(f"[Step 1] Auditing {len(ctrk11['verified_edges'])} V11 candidate COLOR edges with anti-periodic-shift verification...")
    for fa, fb, M, _, _ in ctrk11["verified_edges"]:
        ka, kb = te_keys[fa], te_keys[fb]
        sa, ea = te_slices[ka]
        sb, eb = te_slices[kb]
        pa, pb = te_polys[ka], te_polys[kb]

        bij, med_err = v11ct._bijective_poly_matches(pa, pb, M, iou_min=iou_min)
        if len(bij) < min_bij or med_err >= max_med_err:
            rejected_stats["geom_fail"] += 1
            continue

        ias = np.array([x[0] for x in bij], dtype=np.int32)
        ibs = np.array([x[1] for x in bij], dtype=np.int32)
        fpa = fp_all[sa:ea]
        fpb = fp_all[sb:eb]
        va, vb = fpa[ias], fpb[ibs]
        if float(np.std(va)) < 1e-5 or float(np.std(vb)) < 1e-5:
            rejected_stats["low_std"] += 1
            continue
        r0 = float(np.corrcoef(va, vb)[0, 1])
        if not np.isfinite(r0) or r0 < min_r0:
            rejected_stats["low_r0"] += 1
            continue

        # Strong R8 ring overlap check: if R8 rings exist in overlap, require >=70% to match R8 rings!
        da_ov = dip_all[sa:ea][ias] >= 32.0
        db_ov = dip_all[sb:eb][ibs] >= 32.0
        n_r8 = int((da_ov | db_ov).sum())
        if n_r8 >= 1:
            r8_both = int((da_ov & db_ov).sum())
            r8_relaxed = int((((dip_all[sa:ea][ias] >= 20.0) & db_ov) | ((dip_all[sb:eb][ibs] >= 20.0) & da_ov)).sum())
            if max(r8_both, r8_relaxed) / n_r8 < 0.70:
                rejected_stats["r8_mismatch"] += 1
                continue

        # 4 shifted-grid correlations (+/-1 panel horizontally & vertically in B frame)
        mw, mh = frame_wh[fb]
        r_shifts = [
            _shifted_corr(pa, pb, M, fpa, fpb, +mw, 0.0),
            _shifted_corr(pa, pb, M, fpa, fpb, -mw, 0.0),
            _shifted_corr(pa, pb, M, fpa, fpb, 0.0, +mh),
            _shifted_corr(pa, pb, M, fpa, fpb, 0.0, -mh),
        ]
        max_r_shift = max(r_shifts)
        if (r0 - max_r_shift) < min_r_margin:
            rejected_stats["periodic_shift"] += 1
            continue

        verified_edges.append((fa, fb, M, bij, med_err, r0, r0 - max_r_shift))

    gc.log(
        f"[Step 1 Edge Filter] Kept {len(verified_edges)} / {len(ctrk11['verified_edges'])} edges | "
        f"Rejected={dict(rejected_stats)} ({time.time()-t0:.1f}s)"
    )

    # Sort edges by (r0, n_matches) descending and extract polygon links ordered by (edge_r0, iou)
    links = []
    for fa, fb, _, bij, med_err, r0, margin in verified_edges:
        sa = te_slices[te_keys[fa]][0]
        sb = te_slices[te_keys[fb]][0]
        for ia, ib, iou in bij:
            if iou >= iou_min:
                links.append((r0, iou, sa + ia, sb + ib))
    links.sort(key=lambda x: (-x[0], -x[1]))

    parent: dict[int, int] = {}
    comp_frames: dict[int, set[int]] = {}
    comp_size: dict[int, int] = {}
    for fi in col_fids:
        s, e = te_slices[te_keys[fi]]
        for gi in range(s, e):
            parent[gi] = gi
            comp_frames[gi] = {fi}
            comp_size[gi] = 1

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    merged_links = 0
    for _, _, ga, gb in links:
        ra, rb = find(ga), find(gb)
        if ra == rb:
            continue
        if comp_frames[ra].isdisjoint(comp_frames[rb]) and (comp_size[ra] + comp_size[rb] <= max_track_len):
            if comp_size[ra] < comp_size[rb]:
                ra, rb = rb, ra
            parent[rb] = ra
            comp_frames[ra] |= comp_frames[rb]
            comp_size[ra] += comp_size[rb]
            del comp_frames[rb]
            del comp_size[rb]
            merged_links += 1

    tracks_dict: dict[int, list[int]] = collections.defaultdict(list)
    for gi in parent:
        tracks_dict[find(gi)].append(gi)
    tracks_color_v12 = [sorted(v) for v in tracks_dict.values() if len(v) >= 2]
    linked_polys = sum(len(t) for t in tracks_color_v12)
    lens = [len(t) for t in tracks_color_v12]

    # Verify 0 duplicate-frame tracks
    row_frame = {}
    for fi in col_fids:
        s, e = te_slices[te_keys[fi]]
        for gi in range(s, e):
            row_frame[gi] = fi
    dup_frame_trks = sum(1 for t in tracks_color_v12 if len({row_frame[x] for x in t}) != len(t))
    linked_frames = len({row_frame[x] for t in tracks_color_v12 for x in t})

    # R8 Ring Track Purity Check
    v7_all = np.full(N_te, -9.0, dtype=np.float32)
    v7_all[col_idx] = v7_col
    purities = []
    for t in tracks_color_v12:
        arr = np.asarray(t, dtype=np.int32)
        if int((dip_all[arr] >= 32.0).sum()) >= 1:
            is_pos_r8 = (dip_all[arr] >= 20.0) | (v7_all[arr] >= -3.5)
            purities.append(float(is_pos_r8.mean()))

    med_r8_purity = float(np.median(purities)) if purities else 0.0
    mean_r8_purity = float(np.mean(purities)) if purities else 0.0

    # Specific check for 160:49 & 290:75
    gi160 = te_slices["test/IR/image/test_160.jpg"][0] + 49
    gi290 = te_slices["test/IR/image/test_290.jpg"][0] + 75
    def _chk(gi_t):
        for t in tracks_color_v12:
            if gi_t in t:
                arr = np.asarray(t)
                return len(t), int((dip_all[arr] >= 20.0).sum()), int((v7_all[arr] >= -3.5).sum())
        return 1, int(dip_all[gi_t] >= 20.0), int(v7_all[gi_t] >= -3.5)

    p160 = _chk(gi160)
    p290 = _chk(gi290)

    gc.log(
        f"[Step 1 DONE in {time.time()-t0:.1f}s] Clean tracks={len(tracks_color_v12)} | "
        f"Linked polys={linked_polys}/16390 ({linked_frames}/200 frames) | max_len={max(lens) if lens else 0} | dup_frame_trks={dup_frame_trks}"
    )
    gc.log(
        f"  [R8 Ring Purity] n_r8_tracks={len(purities)} | med_purity={med_r8_purity:.4f} | mean_purity={mean_r8_purity:.4f} | "
        f"160:49(len={p160[0]}, dip>=20:{p160[1]}, v7>=-3.5:{p160[2]}) | 290:75(len={p290[0]}, dip>=20:{p290[1]}, v7>=-3.5:{p290[2]})"
    )

    out = {
        "verified_edges": [(fa, fb, M, len(bij), err, r0, marg) for fa, fb, M, bij, err, r0, marg in verified_edges],
        "tracks_color_v12": tracks_color_v12,
        "linked_frames": linked_frames,
        "linked_polys": linked_polys,
        "dup_frame_trks": dup_frame_trks,
        "purity_stats": {
            "n_r8_tracks": len(purities),
            "med_r8_purity": med_r8_purity,
            "mean_r8_purity": mean_r8_purity,
            "p160": p160,
            "p290": p290,
        },
    }
    out_p = ART12 / "v12_clean_color_tracks.pkl"
    with out_p.with_suffix(".tmp").open("wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(out_p.with_suffix(".tmp"), out_p)
    return out


if __name__ == "__main__":
    build_clean_color_tracks()
