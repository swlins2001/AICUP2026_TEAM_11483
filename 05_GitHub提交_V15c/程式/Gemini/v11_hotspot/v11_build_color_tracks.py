"""V11 Step 3: Build Vignette-Free High-Coverage Multi-View Flight Graph for 200 Test COLOR Frames."""
from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCH_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache", "torch"))

import argparse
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
V11_DIR = Path(__file__).resolve().parent
for _p in (str(CODE_DIR), str(V11_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

import gemini_common as gc
import v11_build_fullframe_data as v11d

ART11 = CODE_DIR / "artifacts_v11"
SCRATCH_DIR = (Path(__file__).resolve().parents[3] / "產出" / "gemini" / "audit_scratch")
H_IR, W_IR = 512, 640


def _ch1_to_u8(ch1: np.ndarray, fg: np.ndarray) -> np.ndarray:
    """Convert vignette-free Ch1 residual to high-contrast uint8 for keypoint matching."""
    u8 = np.clip(np.round((ch1 + 0.6) / 1.6 * 255.0), 0, 255).astype(np.uint8)
    u8[~fg] = 0
    return u8


def _match_descriptors(des_a: np.ndarray | None, des_b: np.ndarray | None, kp_a: Any, kp_b: Any, norm: int, ratio: float = 0.76) -> tuple[np.ndarray, np.ndarray]:
    if des_a is None or des_b is None or len(des_a) < 8 or len(des_b) < 8:
        return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
    bf = cv2.BFMatcher(norm)
    raw = bf.knnMatch(des_a, des_b, k=2)
    pa, pb = [], []
    for pair in raw:
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
            pa.append(kp_a[pair[0].queryIdx].pt)
            pb.append(kp_b[pair[0].trainIdx].pt)
    if not pa:
        return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
    return np.asarray(pa, dtype=np.float32), np.asarray(pb, dtype=np.float32)


def _bijective_poly_matches(
    polys_a: list[list[list[float]]],
    polys_b: list[list[list[float]]],
    M: np.ndarray,
    iou_min: float = 0.55,
) -> tuple[list[tuple[int, int, float]], float]:
    """Warp polygons A via 2x3 affine M into B frame and verify strict 1-to-1 IoU >= iou_min."""
    if not polys_a or not polys_b:
        return [], 999.0
    sh_b = [Polygon(p).buffer(0) for p in polys_b]
    cents_b = np.array([[sp.centroid.x, sp.centroid.y] for sp in sh_b], dtype=np.float32)
    areas_b = np.array([max(sp.area, 1.0) for sp in sh_b], dtype=np.float32)

    sh_a_warped = []
    cents_aw = []
    for p in polys_a:
        arr = np.asarray(p, dtype=np.float32)
        pw = cv2.transform(arr.reshape(1, -1, 2), M)[0]
        sp = Polygon(pw).buffer(0)
        sh_a_warped.append(sp)
        if not sp.is_empty:
            cents_aw.append([sp.centroid.x, sp.centroid.y])
        else:
            cents_aw.append([-1e5, -1e5])
    cents_aw = np.asarray(cents_aw, dtype=np.float32)

    # Candidate pairs by centroid distance < 32px
    best_a_for_b: dict[int, tuple[int, float, float]] = {}
    best_b_for_a: dict[int, tuple[int, float, float]] = {}
    for ia, sp_a in enumerate(sh_a_warped):
        if sp_a.is_empty or sp_a.area < 10.0:
            continue
        cx, cy = cents_aw[ia]
        dists = np.hypot(cents_b[:, 0] - cx, cents_b[:, 1] - cy)
        cands = np.where(dists < 35.0)[0]
        for ib in cands:
            sp_b = sh_b[int(ib)]
            if sp_b.is_empty:
                continue
            inter = sp_a.intersection(sp_b).area
            if inter <= 0.0:
                continue
            iou = float(inter / max(sp_a.area + areas_b[int(ib)] - inter, 1e-9))
            if iou >= iou_min:
                d = float(dists[int(ib)])
                if ia not in best_b_for_a or iou > best_b_for_a[ia][1]:
                    best_b_for_a[ia] = (int(ib), iou, d)
                if int(ib) not in best_a_for_b or iou > best_a_for_b[int(ib)][1]:
                    best_a_for_b[int(ib)] = (ia, iou, d)

    bijective = []
    cdists = []
    for ia, (ib, iou, d) in best_b_for_a.items():
        if ib in best_a_for_b and best_a_for_b[ib][0] == ia:
            bijective.append((ia, ib, iou))
            cdists.append(d)
    med_err = float(np.median(cdists)) if cdists else 999.0
    return bijective, med_err


def build_color_tracks(iou_min: float = 0.55, link_iou_min: float = 0.60) -> dict[str, Any]:
    t0 = time.time()
    ds = gc.load_dataset_index()
    with (ART11 / "v11_frame_index.pkl").open("rb") as f:
        idx = pickle.load(f)
    with (gc.ART_DIR / "test_polygons_v1.pkl").open("rb") as f:
        te_polys = pickle.load(f)
    te_t_rep = np.load(ART11 / "te_t_rep_512x640.npy", mmap_mode="r")

    te_keys = idx["te_keys"]
    te_slices = idx["te_slices"]
    te_precomp = idx["te_precomp"]
    te_is_color = idx["te_is_color"]
    col_fids = [fi for fi, c in enumerate(te_is_color) if c]
    N_te = sum(te_slices[k][1] - te_slices[k][0] for k in te_keys)
    by_eo = {m["frame"]: m["image"] for m in ds["test_frames"] if m["mod"] == "EO"}
    by_ir = {m["key"]: m for m in ds["test_frames"] if m["mod"] == "IR"}

    akaze = cv2.AKAZE_create()
    sift = cv2.SIFT_create(nfeatures=900)

    gc.log(f"[Step 3] Extracting vignette-free Ch1 & EO features on {len(col_fids)} COLOR frames...")
    feats: dict[int, dict[str, Any]] = {}
    for fi in col_fids:
        pc = te_precomp[fi]
        ch4 = v11d.build_4ch_fullframe(te_t_rep[fi], pc)
        u8_ch1 = _ch1_to_u8(ch4[1], pc["fg"])
        kp_ak, des_ak = akaze.detectAndCompute(u8_ch1, None)
        kp_si, des_si = sift.detectAndCompute(u8_ch1, None)

        # Also extract SIFT on resized paired EO for cross-check / fallback
        fr_name = by_ir[te_keys[fi]]["frame"]
        eo_im = gc.read_im(by_eo[fr_name])
        eo_gray = cv2.cvtColor(cv2.resize(eo_im, (W_IR, H_IR), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        kp_eo, des_eo = sift.detectAndCompute(eo_gray, None)

        feats[fi] = {
            "u8": u8_ch1,
            "kp_ak": kp_ak, "des_ak": des_ak,
            "kp_si": kp_si, "des_si": des_si,
            "kp_eo": kp_eo, "des_eo": des_eo,
            "n_p": pc["n_polys"],
        }

    # Prefilter fast with tight EO SIFT (unique solar-grid textures & markings, far fewer false repeating grid hits!)
    # Fallback to Ch1 AKAZE+SIFT only if EO RANSAC produces valid inliers or top-K candidate pairs
    eo_400 = {fi: (feats[fi]["kp_eo"][:400], feats[fi]["des_eo"][:400] if feats[fi]["des_eo"] is not None else None) for fi in col_fids}
    bf_l2 = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
    cand_pairs = []
    for i_idx, fa in enumerate(col_fids):
        ka, da = eo_400[fa]
        if da is None or len(da) < 15:
            continue
        for fb in col_fids[i_idx + 1 :]:
            kb, db = eo_400[fb]
            if db is None or len(db) < 15:
                continue
            matches = bf_l2.match(da, db)
            # Fast geometric consistency: cross-checked matches with distance < 160
            good_m = [m for m in matches if m.distance < 160.0]
            if len(good_m) >= 22:
                pa_e = np.array([ka[m.queryIdx].pt for m in good_m], dtype=np.float32)
                pb_e = np.array([kb[m.trainIdx].pt for m in good_m], dtype=np.float32)
                M, inl = cv2.estimateAffinePartial2D(pa_e, pb_e, method=cv2.RANSAC, ransacReprojThreshold=4.0, maxIters=500)
                if M is not None and inl is not None and int(inl.sum()) >= 14:
                    scale = float(np.hypot(M[0, 0], M[0, 1]))
                    ang = float(abs(np.degrees(np.arctan2(M[1, 0], M[0, 0]))))
                    if 0.85 <= scale <= 1.18 and ang < 25.0:
                        cand_pairs.append((fa, fb, int(inl.sum())))

    gc.log(f"[Step 3] Found {len(cand_pairs)} geometrically pre-verified COLOR pairs ({time.time()-t0:.1f}s)")

    verified_edges = []
    for fa, fb, _ in cand_pairs:
        pa_ak, pb_ak = _match_descriptors(feats[fa]["des_ak"], feats[fb]["des_ak"], feats[fa]["kp_ak"], feats[fb]["kp_ak"], cv2.NORM_HAMMING, 0.78)
        pa_si, pb_si = _match_descriptors(feats[fa]["des_si"], feats[fb]["des_si"], feats[fa]["kp_si"], feats[fb]["kp_si"], cv2.NORM_L2, 0.76)
        pts_a = np.vstack([pa_ak, pa_si]) if (len(pa_ak) and len(pa_si)) else (pa_si if len(pa_si) else pa_ak)
        pts_b = np.vstack([pb_ak, pb_si]) if (len(pb_ak) and len(pb_si)) else (pb_si if len(pb_si) else pb_ak)

        M_best = None
        bij_best: list[tuple[int, int, float]] = []
        err_best = 999.0

        for cand_pa, cand_pb in [
            (pts_a, pts_b),
            _match_descriptors(feats[fa]["des_eo"], feats[fb]["des_eo"], feats[fa]["kp_eo"], feats[fb]["kp_eo"], cv2.NORM_L2, 0.75),
        ]:
            if len(cand_pa) < 10:
                continue
            M, inl = cv2.estimateAffinePartial2D(cand_pa, cand_pb, method=cv2.RANSAC, ransacReprojThreshold=4.0, maxIters=2000, confidence=0.995)
            if M is None or inl is None or int(inl.sum()) < 8:
                continue
            scale = float(np.hypot(M[0, 0], M[0, 1]))
            ang = float(abs(np.degrees(np.arctan2(M[1, 0], M[0, 0]))))
            if not (0.85 <= scale <= 1.18 and ang < 25.0):
                continue
            bij, med_err = _bijective_poly_matches(te_polys[te_keys[fa]], te_polys[te_keys[fb]], M, iou_min=iou_min)
            if len(bij) >= 15 and med_err < 5.0 and len(bij) > len(bij_best):
                M_best = M
                bij_best = bij
                err_best = med_err

        if M_best is not None:
            verified_edges.append((fa, fb, M_best, bij_best, err_best))

    # Build strict connected tracks (forbidding two polygons from same frame in one track!)
    sa_base = {fi: te_slices[te_keys[fi]][0] for fi in col_fids}
    # Sort links by IoU descending and union only if frame sets are disjoint
    links = []
    for fa, fb, _, bij, _ in verified_edges:
        for ia, ib, iou in bij:
            if iou >= link_iou_min:
                links.append((iou, sa_base[fa] + ia, sa_base[fb] + ib, fa, fb))
    links.sort(key=lambda x: -x[0])

    parent: dict[int, int] = {}
    comp_frames: dict[int, set[int]] = {}
    poly_frame: dict[int, int] = {}
    for fi in col_fids:
        s, e = te_slices[te_keys[fi]]
        for gi in range(s, e):
            parent[gi] = gi
            comp_frames[gi] = {fi}
            poly_frame[gi] = fi

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    merged_links = 0
    for iou, ga, gb, _, _ in links:
        ra, rb = find(ga), find(gb)
        if ra == rb:
            continue
        if comp_frames[ra].isdisjoint(comp_frames[rb]):
            if len(comp_frames[ra]) < len(comp_frames[rb]):
                ra, rb = rb, ra
            parent[rb] = ra
            comp_frames[ra] |= comp_frames[rb]
            del comp_frames[rb]
            merged_links += 1

    tracks_dict: dict[int, list[int]] = collections.defaultdict(list)
    for gi in parent:
        tracks_dict[find(gi)].append(gi)
    tracks_color = [sorted(v) for v in tracks_dict.values() if len(v) >= 2]
    linked_polys = sum(len(t) for t in tracks_color)

    # Count linked frames
    f_parent = {fi: fi for fi in col_fids}
    def ffind(x: int) -> int:
        while f_parent[x] != x:
            f_parent[x] = f_parent[f_parent[x]]
            x = f_parent[x]
        return x
    for fa, fb, _, _, _ in verified_edges:
        ra, rb = ffind(fa), ffind(fb)
        if ra != rb:
            f_parent[ra] = rb
    fcomps = collections.defaultdict(list)
    for fi in col_fids:
        fcomps[ffind(fi)].append(fi)
    linked_frames = sum(len(v) for v in fcomps.values() if len(v) >= 2)
    top_fsizes = sorted([len(v) for v in fcomps.values()], reverse=True)[:15]

    gc.log(
        f"[Step 3 DONE in {time.time()-t0:.1f}s] Verified frame edges: {len(verified_edges)} | "
        f"Linked COLOR frames: {linked_frames}/200 (comps={len(fcomps)}, top={top_fsizes}) | "
        f"Linked COLOR polys: {linked_polys}/16390 in {len(tracks_color)} tracks (vs old strict: 4136 polys!)"
    )

    # Render 4-pair visual stitch verification image
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    # Pick 4 diverse edges sorted by match count
    edges_sorted = sorted(verified_edges, key=lambda x: -len(x[3]))
    pick_e = [edges_sorted[i] for i in np.linspace(0, max(0, len(edges_sorted) - 1), min(4, len(edges_sorted)), dtype=int)]
    rows = []
    for fa, fb, M, bij, med_err in pick_e:
        ima = gc.read_im(by_ir[te_keys[fa]]["image"])
        imb = gc.read_im(by_ir[te_keys[fb]]["image"])
        vis = imb.copy()
        # Draw target B polygons in thin cyan, warped A polygons in bright green
        for p in te_polys[te_keys[fb]]:
            cv2.polylines(vis, [np.round(np.asarray(p, dtype=np.float32)).astype(np.int32)], True, (255, 255, 0), 1)
        for p in te_polys[te_keys[fa]]:
            pw = cv2.transform(np.asarray(p, dtype=np.float32).reshape(1, -1, 2), M)[0]
            cv2.polylines(vis, [np.round(pw).astype(np.int32)], True, (0, 255, 0), 2)
        wa = cv2.warpAffine(ima, M, (W_IR, H_IR))
        blend = cv2.addWeighted(wa, 0.5, imb, 0.5, 0)
        tile_l = cv2.resize(blend, (420, 336))
        tile_r = cv2.resize(vis, (420, 336))
        cv2.putText(tile_l, f"{Path(te_keys[fa]).stem}->{Path(te_keys[fb]).stem} 50/50 blend", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2)
        cv2.putText(tile_r, f"bij={len(bij)} med_err={med_err:.2f}px (G=warpA C=B)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 0), 2)
        rows.append(np.hstack([tile_l, tile_r]))

    stitch_p = SCRATCH_DIR / "v11_step3_stitch_check.jpg"
    if rows:
        cv2.imencode(".jpg", np.vstack(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 88])[1].tofile(str(stitch_p))
        gc.log(f"[Step 3 Visual Audit] Saved -> {stitch_p}")

    out = {
        "verified_edges": [(fa, fb, M, len(bij), err) for fa, fb, M, bij, err in verified_edges],
        "tracks_color_v11": tracks_color,
        "linked_frames": linked_frames,
        "linked_polys": linked_polys,
        "stitch_audit_path": str(stitch_p),
    }
    out_p = ART11 / "v11_color_tracks.pkl"
    with out_p.with_suffix(".tmp").open("wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(out_p.with_suffix(".tmp"), out_p)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--iou-min", type=float, default=0.55)
    parser.add_argument("--link-iou-min", type=float, default=0.60)
    args = parser.parse_args()
    build_color_tracks(iou_min=args.iou_min, link_iou_min=args.link_iou_min)
