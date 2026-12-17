"""V5 Step 4: Export V5 Submission, Run Official Format Validation & Generate 3 Final Visual Audit Montages."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pickle
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from shapely.geometry import Polygon

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import gemini_common as gc

ART4 = CODE_DIR / "artifacts_v4"
ART5 = CODE_DIR / "artifacts_v5"
BASE_V3_FIX = gc.OUT_DIR / "summit_v3_formatfix_20261116_092600.json"
REPORT_DIR = gc.OUT_DIR / "validation_reports"
SCRATCH_DIR = (Path(__file__).resolve().parents[3] / "產出" / "gemini" / "audit_scratch")


def _poly_iou(pts_a: Any, pts_b: Any) -> float:
    pa = gc.as_polygon(pts_a)
    pb = gc.as_polygon(pts_b)
    if pa.is_empty or pb.is_empty:
        return 0.0
    inter = pa.intersection(pb).area
    uni = pa.area + pb.area - inter
    return float(inter / max(uni, 1e-9))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_context_crop(im: np.ndarray, pts: list[list[float]], color: tuple[int, int, int], scale: float = 2.4, out_size: int = 160) -> np.ndarray:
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
    cv2.polylines(vis, [poly_p.reshape(-1, 1, 2)], True, color, 1, cv2.LINE_AA)
    return vis


def render_v5_audit_montages(
    v5_sub: dict[str, list[dict[str, Any]]],
    v4_sub: dict[str, list[dict[str, Any]]] | None,
    ds: dict[str, Any],
    pack_ir: dict[str, Any],
    graphs: dict[str, Any],
    v4_data: dict[str, Any],
    fusion_res: dict[str, Any],
    te_polys: dict[str, list[list[list[float]]]],
) -> list[Path]:
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    by_key = {m["key"]: m for m in ds["test_frames"]}
    te_keys = pack_ir["te_keys"]
    te_slices = pack_ir["te_slices"]
    col_te = v4_data["col_te"].astype(bool)
    n_p_te = np.expm1(np.maximum(pack_ir["X_te"][:, 478], 0.0))
    cons_te = fusion_res["cons_te"]
    test_mask = fusion_res["test_mask"]
    saved: list[Path] = []

    # 1. v5_final_COLOR_fullframes.jpg (6 frames: test_069, test_119, test_168, test_211, test_328, test_501)
    ff_stems = ["test_069", "test_119", "test_168", "test_211", "test_328", "test_501"]
    tw, th = 720, 576
    ff_tiles = []
    for st in ff_stems:
        k = f"test/IR/image/{st}.jpg"
        im = gc.read_im(by_key[k]["image"])
        h, w = im.shape[:2]
        sx, sy = tw / float(w), th / float(h)
        vis = cv2.resize(im, (tw, th))
        v5_hs = [o for o in v5_sub[k] if o["label"] == "hotspot"]
        v4_hs = [o for o in v4_sub[k] if o["label"] == "hotspot"] if v4_sub else []
        # V4-only dropped in red
        dropped = 0
        for o4 in v4_hs:
            if not any(_poly_iou(o4["points"], o5["points"]) >= 0.5 for o5 in v5_hs):
                pts = (np.array(o4["points"]) * [sx, sy]).astype(np.int32)
                cv2.polylines(vis, [pts], True, (0, 0, 255), 2)
                dropped += 1
        # V5 in green
        for o5 in v5_hs:
            pts = (np.array(o5["points"]) * [sx, sy]).astype(np.int32)
            cv2.polylines(vis, [pts], True, (0, 255, 0), 2)
        cv2.putText(vis, f"{st} V5={len(v5_hs)} (grn) | V4={len(v4_hs)} drop={dropped} (red)", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        ff_tiles.append(vis)
    p1 = SCRATCH_DIR / "v5_final_COLOR_fullframes.jpg"
    cv2.imencode(".jpg", np.vstack([np.hstack(ff_tiles[:3]), np.hstack(ff_tiles[3:])]), [int(cv2.IMWRITE_JPEG_QUALITY), 90])[1].tofile(str(p1))
    saved.append(p1)

    # 2. v5_final_COLOR_borderline.jpg: 12 lowest-scoring ACCEPTED (top 2 rows) & 12 highest-scoring REJECTED (bottom 2 rows)
    row_map: list[tuple[str, int]] = []
    for k in te_keys:
        s, e = te_slices[k]
        for i in range(e - s):
            row_map.append((k, i))

    col_acc = np.flatnonzero(col_te & test_mask)
    col_acc = col_acc[np.argsort(cons_te[col_acc])][:12]
    col_rej = np.flatnonzero(col_te & (~test_mask))
    col_rej = col_rej[np.argsort(-cons_te[col_rej])][:12]

    tile_sz = 160
    img_cache: dict[str, np.ndarray] = {}
    rows_b = []
    for is_acc, group_idx in [(True, col_acc), (False, col_rej)]:
        t_color = (0, 255, 0) if is_acc else (0, 140, 255)
        tag_prefix = "ACC" if is_acc else "REJ"
        tiles = []
        for r_idx in group_idx:
            k, pi = row_map[int(r_idx)]
            if k not in img_cache:
                img_cache[k] = gc.read_im(by_key[k]["image"])
            crop = _extract_context_crop(img_cache[k], te_polys[k][pi], t_color, scale=2.4, out_size=tile_sz)
            cv2.putText(crop, f"{tag_prefix} {cons_te[int(r_idx)]:.3f} {Path(k).stem}", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
            tiles.append(crop)
        while len(tiles) < 12:
            tiles.append(np.zeros((tile_sz, tile_sz, 3), dtype=np.uint8))
        rows_b.append(np.hstack(tiles[:6]))
        rows_b.append(np.hstack(tiles[6:12]))
    p2 = SCRATCH_DIR / "v5_final_COLOR_borderline.jpg"
    cv2.imencode(".jpg", np.vstack(rows_b), [int(cv2.IMWRITE_JPEG_QUALITY), 90])[1].tofile(str(p2))
    saved.append(p2)

    # 3. v5_final_MONO_audit.jpg: Comp 00 (2), Comp 07 (2), MONO_CLOSE (2), MONO_MED (2) paired IR + EO
    row_to_frame = np.empty(len(col_te), dtype=object)
    for k, (s, e) in te_slices.items():
        row_to_frame[s:e] = k
    parent = {k: k for k in te_keys}
    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    for grp_l in graphs["IR"]["te_tracks_wide"]:
        if len(grp_l) > 1:
            fs = list({row_to_frame[i] for i in grp_l})
            for j in range(1, len(fs)):
                union(fs[0], fs[j])
    comps = collections.defaultdict(list)
    for k in te_keys:
        comps[find(k)].append(k)

    def _top_from(keys_list: list[str], n_pick: int, anchor: str | None = None) -> list[str]:
        scored = sorted(keys_list, key=lambda k: float(cons_te[te_slices[k][0] : te_slices[k][1]].max()) if te_slices[k][1] > te_slices[k][0] else 0.0, reverse=True)
        out_k = [anchor] if anchor and anchor in keys_list else []
        for k in scored:
            if k not in out_k:
                out_k.append(k)
            if len(out_k) >= n_pick:
                break
        return out_k

    comp00 = _top_from(comps[find("test/IR/image/test_009.jpg")], 2, "test/IR/image/test_009.jpg")
    comp07 = _top_from(comps[find("test/IR/image/test_021.jpg")], 2, "test/IR/image/test_021.jpg")
    mc_keys = _top_from([k for k in te_keys if te_slices[k][1] > te_slices[k][0] and (not col_te[te_slices[k][0]]) and n_p_te[te_slices[k][0]] < 12], 2)
    mm_keys = _top_from([k for k in te_keys if te_slices[k][1] > te_slices[k][0] and (not col_te[te_slices[k][0]]) and 12 <= n_p_te[te_slices[k][0]] < 28], 2)

    mono_items = (
        [("Comp00", k) for k in comp00]
        + [("Comp07", k) for k in comp07]
        + [("MONO_CLOSE", k) for k in mc_keys]
        + [("MONO_MED", k) for k in mm_keys]
    )
    mw, mh = 480, 360
    canvas_m = np.zeros((len(mono_items) * mh, 2 * mw, 3), dtype=np.uint8)
    for r_i, (tag, k) in enumerate(mono_items):
        for col_i, kk in enumerate((k, k.replace("/IR/", "/EO/"))):
            im = gc.read_im(by_key[kk]["image"])
            h, w = im.shape[:2]
            sx, sy = mw / float(w), mh / float(h)
            vis = cv2.resize(im, (mw, mh))
            for o in v5_sub[kk]:
                if o["label"] in ("hotspot", "crack"):
                    pts = (np.array(o["points"]) * [sx, sy]).astype(np.int32)
                    cv2.polylines(vis, [pts], True, (0, 255, 0), 2)
            s, e = te_slices[k]
            mx = float(cons_te[s:e].max()) if (col_i == 0 and e > s) else 0.0
            n_det = sum(1 for o in v5_sub[kk] if o["label"] in ("hotspot", "crack"))
            lbl = f"{tag} {Path(kk).stem} {kk.split('/')[1]} det={n_det}" + (f" max={mx:.3f}" if col_i == 0 else "")
            cv2.putText(vis, lbl, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 255, 255), 1)
            canvas_m[r_i * mh : (r_i + 1) * mh, col_i * mw : (col_i + 1) * mw] = vis
    p3 = SCRATCH_DIR / "v5_final_MONO_audit.jpg"
    cv2.imencode(".jpg", canvas_m, [int(cv2.IMWRITE_JPEG_QUALITY), 88])[1].tofile(str(p3))
    saved.append(p3)
    return saved


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ds = gc.load_dataset_index()
    with (gc.ART_DIR / "features_IR_v1.pkl").open("rb") as f:
        pack_ir = pickle.load(f)
    with (gc.ART_DIR / "test_polygons_v1.pkl").open("rb") as f:
        te_polys = pickle.load(f)
    with (gc.ART_DIR / "flight_graphs_v1.pkl").open("rb") as f:
        graphs = pickle.load(f)
    with (ART4 / "v4_ir_data.pkl").open("rb") as f:
        v4_data = pickle.load(f)
    with (ART5 / "v5_fusion_results.pkl").open("rb") as f:
        fusion_res = pickle.load(f)

    assert BASE_V3_FIX.exists(), f"Missing {BASE_V3_FIX}"
    base_data = json.loads(BASE_V3_FIX.read_text(encoding="utf-8"))

    # Load latest V4 submission for visual diff overlay if present
    v4_files = sorted(gc.OUT_DIR.glob("summit_v4_*.json"))
    v4_data_sub = json.loads(v4_files[-1].read_text(encoding="utf-8")) if v4_files else None

    test_mask = fusion_res["test_mask"]
    te_causes = fusion_res["cause_ir"]["te_cause"]
    te_slices = pack_ir["te_slices"]
    te_keys_set = set(pack_ir["te_keys"])

    v5_sub: dict[str, list[dict[str, Any]]] = {}
    min_align_iou = 1.0
    eo_cracks = 0

    for k in ds["test_keys"]:
        objs = base_data[k]
        if "/EO/" in k:
            v5_sub[k] = [dict(o) for o in objs]
            eo_cracks += sum(1 for o in objs if o["label"] == "crack")
        else:
            assert k in te_keys_set, f"Missing IR key {k}"
            s, e = te_slices[k]
            f_mask = test_mask[s:e]
            f_causes = te_causes[s:e]
            polys_k = te_polys[k]
            assert len(objs) == len(polys_k) == len(f_mask), f"Count mismatch {k}: base={len(objs)} poly={len(polys_k)} mask={len(f_mask)}"
            new_objs = []
            for o, p_raw, is_hs, c_name in zip(objs, polys_k, f_mask, f_causes):
                iou = _poly_iou(o["points"], p_raw)
                if iou < min_align_iou:
                    min_align_iou = iou
                assert iou > 0.99, f"Polygon alignment IoU={iou:.4f} <= 0.99 on {k}"
                if bool(is_hs):
                    new_objs.append({
                        "label": "hotspot",
                        "points": o["points"],
                        "reason": gc.REASONS[c_name],
                    })
                else:
                    new_objs.append({
                        "label": "solar_panel",
                        "points": o["points"],
                    })
            v5_sub[k] = new_objs

    ts = gc.stamp()
    out_json = gc.OUT_DIR / f"summit_v5_ens_{ts}_v5.json"
    text_payload = json.dumps(v5_sub, ensure_ascii=False, indent=2, allow_nan=False)
    with out_json.open("w", encoding="utf-8", newline="\n") as f:
        f.write(text_payload)

    ok_official, official_msg = gc.check_submission_official(out_json, ds["kit_dir"])

    dims = {}
    by_key = {m["key"]: m for m in ds["test_frames"]}
    for k in ds["test_keys"]:
        im = gc.read_im(by_key[k]["image"])
        dims[k] = (im.shape[1], im.shape[0])

    invalid_shapely = 0
    oob_cnt = 0
    lbl_cnt = collections.Counter()
    sub_cnt = collections.Counter()
    for k in ds["test_keys"]:
        w, h = dims[k]
        for o in v5_sub[k]:
            lbl_cnt[o["label"]] += 1
            if o["label"] in ("crack", "hotspot"):
                sub_cnt[gc.subtype(o["label"], o.get("reason"))] += 1
            pts = o["points"]
            for x, y in pts:
                if not (0.0 <= float(x) < float(w) and 0.0 <= float(y) < float(h)):
                    oob_cnt += 1
            p = Polygon(pts)
            if not p.is_valid:
                invalid_shapely += 1

    raw_bytes = out_json.read_bytes()
    has_bom = raw_bytes.startswith(b"\xef\xbb\xbf")
    crlf_cnt = raw_bytes.count(b"\r\n")
    lf_cnt = raw_bytes.count(b"\n") - crlf_cnt

    montage_paths = render_v5_audit_montages(v5_sub, v4_data_sub, ds, pack_ir, graphs, v4_data, fusion_res, te_polys)

    report_path = REPORT_DIR / f"validation_report_v5_{ts}.txt"
    m_full = fusion_res["eval_full"]["metrics"]
    report_lines = [
        "========================================================================================",
        "AI CUP 2026 SOLAR V5 SUBMISSION EXPORT & AUDIT REPORT",
        "========================================================================================",
        f"Submission Path   : {out_json}",
        f"File Size         : {len(raw_bytes):,} bytes ({len(raw_bytes)/(1024*1024):.2f} MiB)",
        f"SHA-256           : {_sha256(out_json)}",
        f"UTF-8 BOM         : {has_bom} | CRLF={crlf_cnt} | LF={lf_cnt}",
        f"Min Poly Align IoU: {min_align_iou:.6f}",
        f"Invalid Shapely   : {invalid_shapely} | OOB vertices={oob_cnt}",
        f"EO Cracks         : {eo_cracks} (exact lock with V2/V3/V4)",
        f"Label Counts      : {dict(lbl_cnt)}",
        f"Root-Cause Counts : {dict(sub_cnt)} ({len(sub_cnt)}/6 covered)",
        f"Official Checker  : ok={ok_official}",
        official_msg.strip(),
        "",
        f"Full 2,092-Frame LOGO OOF F1_TIoU = {m_full['F1_TIoU']:.5f} (ProjScore={0.7*m_full['F1_TIoU']+0.3:.5f})",
        f"  solar_panel={m_full['solar_panel']['F1']:.5f} crack={m_full['crack']['F1']:.5f} hotspot={m_full['hotspot']['F1']:.5f}",
        "",
        "Visual Audit Montages:",
        *[f"  - {p}" for p in montage_paths],
        "========================================================================================",
    ]
    report_text = "\n".join(report_lines) + "\n"
    report_path.write_text(report_text, encoding="utf-8")
    print(report_text)

    if not ok_official or invalid_shapely > 0 or oob_cnt > 0 or len(sub_cnt) < 6 or eo_cracks != 48:
        raise RuntimeError("V5 export failed strict audit checks!")


if __name__ == "__main__":
    main()
