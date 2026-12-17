"""V4 Step 4: Export V4 Submission, Run Official Format Validation & Generate 5 Visual Audit Montages."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pickle
import subprocess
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
BASE_V3_FIX = gc.OUT_DIR / "summit_v3_formatfix_20261116_092600.json"
V1_SUB = gc.OUT_DIR / "summit_v1_s2trk_e88_i54_20261115_192113_v1.json"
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


def render_audit_montages(
    v4_sub: dict[str, list[dict[str, Any]]],
    v1_sub: dict[str, list[dict[str, Any]]],
    ds: dict[str, Any],
    pack_ir: dict[str, Any],
    v4_data: dict[str, Any],
    fusion_res: dict[str, Any],
    te_polys: dict[str, list[list[list[float]]]],
) -> list[Path]:
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    by_key = {m["key"]: m for m in ds["test_frames"]}
    te_keys = pack_ir["te_keys"]
    te_slices = pack_ir["te_slices"]
    col_te = v4_data["col_te"]
    n_p_te = np.expm1(np.maximum(pack_ir["X_te"][:, 478], 0.0))
    cons_te = fusion_res["cons_te"]
    test_mask = fusion_res["test_mask"]
    cons_thr = float(fusion_res["cons_thr"])

    saved: list[Path] = []

    def _draw_ir_grid(keys: list[str], out_name: str, cols: int = 3, tw: int = 480, th: int = 360):
        if not keys:
            return
        rows = (len(keys) + cols - 1) // cols
        canvas = np.zeros((rows * th, cols * tw, 3), dtype=np.uint8)
        for idx, k in enumerate(keys):
            im = gc.read_im(by_key[k]["image"])
            h, w = im.shape[:2]
            sx, sy = tw / w, th / h
            vis = cv2.resize(im, (tw, th))
            for o in v4_sub[k]:
                pts = (np.array(o["points"]) * [sx, sy]).astype(np.int32)
                if o["label"] == "solar_panel":
                    cv2.polylines(vis, [pts], True, (110, 110, 110), 1)
            for o in v1_sub[k]:
                if o["label"] == "hotspot":
                    pts = (np.array(o["points"]) * [sx, sy]).astype(np.int32)
                    cv2.polylines(vis, [pts], True, (255, 100, 0), 3)
            for o in v4_sub[k]:
                if o["label"] == "hotspot":
                    pts = (np.array(o["points"]) * [sx, sy]).astype(np.int32)
                    cv2.polylines(vis, [pts], True, (0, 255, 0), 2)
            n1 = sum(1 for o in v1_sub[k] if o["label"] == "hotspot")
            n4 = sum(1 for o in v4_sub[k] if o["label"] == "hotspot")
            cv2.putText(vis, f"{Path(k).stem} n={len(v4_sub[k])} v1={n1} v4={n4}", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1)
            r, c = divmod(idx, cols)
            canvas[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = vis
        p = SCRATCH_DIR / out_name
        cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])[1].tofile(str(p))
        saved.append(p)

    def _draw_pair_grid(keys: list[str], out_name: str, tw: int = 480, th: int = 360):
        if not keys:
            return
        canvas = np.zeros((len(keys) * th, 2 * tw, 3), dtype=np.uint8)
        for row, k in enumerate(keys):
            for col, kk in enumerate((k, k.replace("/IR/", "/EO/"))):
                im = gc.read_im(by_key[kk]["image"])
                h, w = im.shape[:2]
                sx, sy = tw / w, th / h
                vis = cv2.resize(im, (tw, th))
                for o in v1_sub[kk]:
                    if o["label"] in ("hotspot", "crack"):
                        pts = (np.array(o["points"]) * [sx, sy]).astype(np.int32)
                        cv2.polylines(vis, [pts], True, (255, 100, 0), 3)
                for o in v4_sub[kk]:
                    if o["label"] in ("hotspot", "crack"):
                        pts = (np.array(o["points"]) * [sx, sy]).astype(np.int32)
                        cv2.polylines(vis, [pts], True, (0, 255, 0), 2)
                s, e = te_slices[k]
                mx_sc = float(cons_te[s:e].max()) if (col == 0 and e > s) else 0.0
                n_hs = sum(1 for o in v4_sub[kk] if o["label"] in ("hotspot", "crack"))
                tag = f"{Path(kk).stem} {kk.split('/')[1]} n={len(v4_sub[kk])} pred={n_hs}" + (f" max={mx_sc:.2f}" if col == 0 else "")
                cv2.putText(vis, tag, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
                canvas[row * th : (row + 1) * th, col * tw : (col + 1) * tw] = vis
        p = SCRATCH_DIR / out_name
        cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])[1].tofile(str(p))
        saved.append(p)

    # 1. v4_audit_COLOR.jpg (12 COLOR frames sorted by score / diversity)
    col_ks = [k for k in te_keys if te_slices[k][1] > te_slices[k][0] and col_te[te_slices[k][0]]]
    col_with_pred = [k for k in col_ks if any(o["label"] == "hotspot" for o in v4_sub[k])]
    step_c = max(1, len(col_with_pred) // 12)
    sel_col = (col_with_pred[::step_c][:12] if col_with_pred else col_ks[:: max(1, len(col_ks) // 12)][:12])
    _draw_ir_grid(sel_col, "v4_audit_COLOR.jpg", cols=3)

    # 2. v4_audit_MONO_CLOSE.jpg (top-scoring & V4-predicted MONO_CLOSE paired IR+EO)
    close_ks = [k for k in te_keys if te_slices[k][1] > te_slices[k][0] and (not col_te[te_slices[k][0]]) and n_p_te[te_slices[k][0]] < 12]
    close_ks.sort(key=lambda k: float(cons_te[te_slices[k][0] : te_slices[k][1]].max()), reverse=True)
    _draw_pair_grid(close_ks[:8], "v4_audit_MONO_CLOSE.jpg")

    # 3. v4_audit_MONO_MED.jpg
    med_ks = [k for k in te_keys if te_slices[k][1] > te_slices[k][0] and (not col_te[te_slices[k][0]]) and 12 <= n_p_te[te_slices[k][0]] < 28]
    med_ks.sort(key=lambda k: float(cons_te[te_slices[k][0] : te_slices[k][1]].max()), reverse=True)
    _draw_pair_grid(med_ks[:8], "v4_audit_MONO_MED.jpg")

    # 4. v4_audit_C02_WIDE.jpg (MONO_WIDE + C02 frames)
    wide_ks = [k for k in te_keys if te_slices[k][1] > te_slices[k][0] and (not col_te[te_slices[k][0]]) and n_p_te[te_slices[k][0]] >= 50]
    wide_ks.sort(key=lambda k: float(cons_te[te_slices[k][0] : te_slices[k][1]].max()), reverse=True)
    _draw_ir_grid(wide_ks[:12], "v4_audit_C02_WIDE.jpg", cols=3)

    # 5. v4_audit_borderline.jpg: 12 just-above-threshold & 12 just-below-threshold COLOR crops (RGB + Ch0 + Ch2)
    tensors_te = np.load(ART4 / "v4_tensors_te.npy", mmap_mode="r")
    row_map: list[tuple[str, int]] = []
    for k in te_keys:
        s, e = te_slices[k]
        for i in range(e - s):
            row_map.append((k, i))

    col_idx = np.flatnonzero(col_te)
    above = col_idx[cons_te[col_idx] >= cons_thr]
    above = above[np.argsort(cons_te[above] - cons_thr)][:12]
    below = col_idx[cons_te[col_idx] < cons_thr]
    below = below[np.argsort(cons_thr - cons_te[below])][:12]

    cw, ch = 64, 96
    # 4 rows: [Above RGB, Above Ch0/Ch2, Below RGB, Below Ch0/Ch2], 12 cols
    canvas_b = np.zeros((4 * ch, 12 * cw * 2, 3), dtype=np.uint8)
    for grp_row, idxs in enumerate((above, below)):
        for ci, r_idx in enumerate(idxs):
            k, pi = row_map[int(r_idx)]
            im = gc.read_im(by_key[k]["image"])
            rgb = gc.crop_module_rectified(im, te_polys[k][pi], out_w=cw, out_h=ch, pad=1.05)
            ten = cv2.resize(tensors_te[int(r_idx)], (cw, ch))
            ch0_vis = cv2.cvtColor(ten[:, :, 0], cv2.COLOR_GRAY2BGR)
            ch2_vis = cv2.cvtColor(ten[:, :, 2], cv2.COLOR_GRAY2BGR)
            sc_v = float(cons_te[int(r_idx)])
            tag_col = (0, 255, 0) if grp_row == 0 else (0, 165, 255)
            cv2.putText(rgb, f"{sc_v:.2f}", (2, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, tag_col, 1)
            cv2.putText(ch0_vis, "Ch0", (2, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
            cv2.putText(ch2_vis, "Ch2", (2, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)

            x0 = ci * cw * 2
            y_rgb = grp_row * 2 * ch
            y_ch = (grp_row * 2 + 1) * ch
            canvas_b[y_rgb : y_rgb + ch, x0 : x0 + cw] = rgb
            canvas_b[y_rgb : y_rgb + ch, x0 + cw : x0 + 2 * cw] = ch0_vis
            canvas_b[y_ch : y_ch + ch, x0 : x0 + cw] = ch2_vis
            # blank or repeat Ch1
            canvas_b[y_ch : y_ch + ch, x0 + cw : x0 + 2 * cw] = cv2.cvtColor(ten[:, :, 1], cv2.COLOR_GRAY2BGR)

    pb = SCRATCH_DIR / "v4_audit_borderline.jpg"
    cv2.imencode(".jpg", canvas_b, [int(cv2.IMWRITE_JPEG_QUALITY), 90])[1].tofile(str(pb))
    saved.append(pb)
    return saved


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ds = gc.load_dataset_index()
    with (gc.ART_DIR / "features_IR_v1.pkl").open("rb") as f:
        pack_ir = pickle.load(f)
    with (gc.ART_DIR / "test_polygons_v1.pkl").open("rb") as f:
        te_polys = pickle.load(f)
    with (ART4 / "v4_ir_data.pkl").open("rb") as f:
        v4_data = pickle.load(f)
    with (ART4 / "v4_fusion_results.pkl").open("rb") as f:
        fusion_res = pickle.load(f)

    assert BASE_V3_FIX.exists(), f"Missing {BASE_V3_FIX}"
    base_data = json.loads(BASE_V3_FIX.read_text(encoding="utf-8"))
    v1_data = json.loads(V1_SUB.read_text(encoding="utf-8"))

    test_mask = fusion_res["test_mask"]
    te_causes = fusion_res["cause_ir"]["te_cause"]
    te_slices = pack_ir["te_slices"]
    te_keys_set = set(pack_ir["te_keys"])

    v4_sub: dict[str, list[dict[str, Any]]] = {}
    min_align_iou = 1.0
    eo_cracks = 0

    for k in ds["test_keys"]:
        objs = base_data[k]
        if "/EO/" in k:
            v4_sub[k] = [dict(o) for o in objs]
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
            v4_sub[k] = new_objs

    tc = float(fusion_res.get("cons_thr_close", fusion_res["cons_thr"]))
    tw = float(fusion_res.get("cons_thr_wide", fusion_res["cons_thr"]))
    thr_tag = f"c{int(round(tc * 100))}_w{int(round(tw * 100))}"
    ts = gc.stamp()
    out_json = gc.OUT_DIR / f"summit_v4_logo_e88_{thr_tag}_{ts}_v4.json"
    text_payload = json.dumps(v4_sub, ensure_ascii=False, indent=2, allow_nan=False)
    with out_json.open("w", encoding="utf-8", newline="\n") as f:
        f.write(text_payload)

    ok_official, official_msg = gc.check_submission_official(out_json, ds["kit_dir"])

    # Strict audit: Shapely validity, key order, byte size, reason strings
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
        for o in v4_sub[k]:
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

    montage_paths = render_audit_montages(v4_sub, v1_data, ds, pack_ir, v4_data, fusion_res, te_polys)

    report_path = REPORT_DIR / f"validation_report_v4_{ts}.txt"
    m_full = fusion_res["eval_full"]["metrics"]
    report_lines = [
        "========================================================================================",
        "AI CUP 2026 SOLAR V4 SUBMISSION EXPORT & AUDIT REPORT",
        "========================================================================================",
        f"Submission Path   : {out_json}",
        f"File Size         : {len(raw_bytes):,} bytes ({len(raw_bytes)/(1024*1024):.2f} MiB)",
        f"SHA-256           : {_sha256(out_json)}",
        f"UTF-8 BOM         : {has_bom} | CRLF={crlf_cnt} | LF={lf_cnt}",
        f"Min Poly Align IoU: {min_align_iou:.6f}",
        f"Invalid Shapely   : {invalid_shapely} | OOB vertices={oob_cnt}",
        f"EO Cracks         : {eo_cracks} (exact lock with V2/V3)",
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
        raise RuntimeError("V4 export failed strict audit checks!")


if __name__ == "__main__":
    main()
