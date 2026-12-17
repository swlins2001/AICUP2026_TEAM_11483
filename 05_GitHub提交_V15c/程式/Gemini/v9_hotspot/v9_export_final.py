"""V9 Step B2: Merge V9 Hotspot + Upgraded EO Solar Panel Polygons -> Official Check & Export."""
from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCH_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache", "torch"))

import argparse
import collections
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry import Polygon

CODE_DIR = Path(__file__).resolve().parents[1]
for _p in (str(CODE_DIR),):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

import gemini_common as gc
import gemini_run as gr

ART9 = CODE_DIR / "artifacts_v9"
BASE_V3_FIX = gc.OUT_DIR / "summit_v3_formatfix_20261116_092600.json"
REPORT_DIR = gc.OUT_DIR / "validation_reports"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _poly_iou(pts_a: Any, pts_b: Any) -> float:
    pa = gc.as_polygon(pts_a)
    pb = gc.as_polygon(pts_b)
    if pa.is_empty or pb.is_empty:
        return 0.0
    inter = pa.intersection(pb).area
    return float(inter / max(pa.area + pb.area - inter, 1e-9))


def main(force_v3_eo: bool = False) -> None:
    t0 = time.time()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ds = gc.load_dataset_index()

    with (gc.ART_DIR / "test_polygons_v1.pkl").open("rb") as f:
        v1_te_polys = pickle.load(f)
    with (gc.ART_DIR / "oof_polygons_v1.pkl").open("rb") as f:
        v1_oof_polys = pickle.load(f)
    with (gc.ART_DIR / "features_EO_v1.pkl").open("rb") as f:
        pack_eo = pickle.load(f)
    with (gc.ART_DIR / "features_IR_v1.pkl").open("rb") as f:
        pack_ir = pickle.load(f)
    with (gc.ART_DIR / "models_results_v1.pkl").open("rb") as f:
        mres_v1 = pickle.load(f)
    with (ART9 / "v9_hotspot_results.pkl").open("rb") as f:
        hs_res = pickle.load(f)

    base_data = json.loads(BASE_V3_FIX.read_text(encoding="utf-8"))
    eo_rep_p = ART9 / "v9_eo_seg_report.json"
    eo_te_p = ART9 / "v9_eo_test_polys.pkl"
    eo_oof_p = ART9 / "v9_eo_oof_polys.pkl"

    use_v9_eo = False
    eo_rep: dict[str, Any] = {}
    if not force_v3_eo and eo_rep_p.exists() and eo_te_p.exists():
        eo_rep = json.loads(eo_rep_p.read_text(encoding="utf-8"))
        use_v9_eo = bool(eo_rep.get("passed_gate", False))

    gc.log(f"V9 Final Export: use_v9_eo={use_v9_eo} (gate={eo_rep.get('passed_gate', False)}, EO_OOF_F1={eo_rep.get('overall', {}).get('F1', 0.0):.5f})")

    v9_eo_te = pickle.loads(eo_te_p.read_bytes()) if use_v9_eo else {}
    te_slices_ir = pack_ir["te_slices"]
    test_mask = hs_res["test_mask"]
    te_cause_final = hs_res["te_cause_final"]
    by_key_te = {m["key"]: m for m in ds["test_frames"]}

    v9_sub: dict[str, list[dict[str, Any]]] = {}
    eo_cracks = 0
    matched_cracks = 0
    fallback_cracks = 0

    for k in ds["test_keys"]:
        objs_v3 = base_data[k]
        im = gc.read_im(by_key_te[k]["image"])
        h_im, w_im = im.shape[:2]

        if "/EO/" in k:
            if not use_v9_eo:
                v9_sub[k] = [dict(o) for o in objs_v3]
                eo_cracks += sum(1 for o in objs_v3 if o["label"] == "crack")
            else:
                raw_items = [{"label": "solar_panel", "points": p} for p in v9_eo_te[k]]
                san_items = gc.sanitize_polygons_for_submission(raw_items, w_im, h_im)
                crack_objs = [o for o in objs_v3 if o["label"] == "crack"]
                used_idx: set[int] = set()
                drop_idx: set[int] = set()
                extra_cracks: list[dict[str, Any]] = []

                for co in crack_objs:
                    best_i, best_iou = -1, -1.0
                    for idx_p, item in enumerate(san_items):
                        if idx_p in used_idx:
                            continue
                        iou = _poly_iou(co["points"], item["points"])
                        if iou > best_iou:
                            best_iou, best_i = iou, idx_p
                    if best_iou >= 0.50 and best_i >= 0:
                        san_items[best_i] = {"label": "crack", "points": san_items[best_i]["points"], "reason": co["reason"]}
                        used_idx.add(best_i)
                        matched_cracks += 1
                    else:
                        for idx_p, item in enumerate(san_items):
                            if idx_p not in used_idx and _poly_iou(co["points"], item["points"]) > 0.35:
                                drop_idx.add(idx_p)
                        extra_cracks.append({"label": "crack", "points": co["points"], "reason": co["reason"]})
                        fallback_cracks += 1

                final_eo = [item for idx_p, item in enumerate(san_items) if idx_p not in drop_idx] + extra_cracks
                if len(final_eo) > 500:
                    cr_only = [x for x in final_eo if x["label"] == "crack"]
                    sp_only = [x for x in final_eo if x["label"] == "solar_panel"][: 500 - len(cr_only)]
                    final_eo = sp_only + cr_only
                v9_sub[k] = final_eo
                eo_cracks += sum(1 for o in final_eo if o["label"] == "crack")
        else:
            s, e = te_slices_ir[k]
            f_mask = test_mask[s:e]
            f_causes = te_cause_final[s:e]
            polys_k = v1_te_polys[k]
            new_objs = []
            for o, p_raw, is_hs, c_name in zip(objs_v3, polys_k, f_mask, f_causes):
                assert _poly_iou(o["points"], p_raw) > 0.99
                if bool(is_hs):
                    new_objs.append({"label": "hotspot", "points": o["points"], "reason": gc.REASONS[c_name]})
                else:
                    new_objs.append({"label": "solar_panel", "points": o["points"]})
            v9_sub[k] = new_objs

    # Evaluate FULL 2,092-Frame OOF score cleanly
    if use_v9_eo and eo_oof_p.exists():
        v9_eo_oof = pickle.loads(eo_oof_p.read_bytes())
        by_key_tr = {m["key"]: m for m in ds["train_frames"]}
        eo_oof_pred: dict[str, list[dict[str, Any]]] = {}
        for k_e in pack_eo["tr_keys"]:
            s_e, e_e = pack_eo["tr_slices"][k_e]
            m_tr = by_key_tr[k_e]
            im_tr = gc.read_im(m_tr["image"])
            h_tr, w_tr = im_tr.shape[:2]
            san_e = gc.sanitize_polygons_for_submission([{"label": "solar_panel", "points": p} for p in v9_eo_oof[k_e]], w_tr, h_tr)
            cr_mask_e = mres_v1["EO"]["s2"]["consensus_mask"][s_e:e_e]
            cr_cause_e = mres_v1["EO"]["cause"]["oof_cause"][s_e:e_e]
            cr_polys_v1 = [v1_oof_polys[k_e][j] for j in range(e_e - s_e) if cr_mask_e[j]]
            cr_reasons = [gc.REASONS[cr_cause_e[j]] for j in range(e_e - s_e) if cr_mask_e[j]]
            used_e, drop_e, extra_e = set(), set(), []
            for cp, cr_rsn in zip(cr_polys_v1, cr_reasons):
                bi, biou = -1, -1.0
                for idx_p, item in enumerate(san_e):
                    if idx_p not in used_e:
                        iou = _poly_iou(cp, item["points"])
                        if iou > biou:
                            biou, bi = iou, idx_p
                if biou >= 0.50 and bi >= 0:
                    san_e[bi] = {"label": "crack", "points": san_e[bi]["points"], "reason": cr_rsn}
                    used_e.add(bi)
                else:
                    for idx_p, item in enumerate(san_e):
                        if idx_p not in used_e and _poly_iou(cp, item["points"]) > 0.35:
                            drop_e.add(idx_p)
                    extra_e.append({"label": "crack", "points": cp, "reason": cr_rsn})
            eo_oof_pred[k_e] = ([it for idx_p, it in enumerate(san_e) if idx_p not in drop_e] + extra_e)[:500]
        ir_oof_pred = gr.build_predictions_dict(
            [m for m in ds["train_frames"] if m["mod"] == "IR"],
            v1_oof_polys,
            {"EO": pack_eo, "IR": pack_ir},
            {"EO": mres_v1["EO"]["s2"]["consensus_mask"], "IR": hs_res["nested_mask"]},
            {"EO": mres_v1["EO"]["cause"]["oof_cause"], "IR": hs_res["oof_cause"]},
            is_train=True,
        )
        pred_oof = {**eo_oof_pred, **ir_oof_pred}
    else:
        pred_oof = gr.build_predictions_dict(
            ds["train_frames"],
            v1_oof_polys,
            {"EO": pack_eo, "IR": pack_ir},
            {"EO": mres_v1["EO"]["s2"]["consensus_mask"], "IR": hs_res["nested_mask"]},
            {"EO": mres_v1["EO"]["cause"]["oof_cause"], "IR": hs_res["oof_cause"]},
            is_train=True,
        )

    eval_full = gc.evaluate_predictions(ds["train_frames"], pred_oof)
    mf = eval_full["metrics"]
    proj = 0.70 * mf["F1_TIoU"] + 0.30 * 1.0

    tag = "dual" if use_v9_eo else "hotspot"
    ts = gc.stamp()
    out_json = gc.OUT_DIR / f"summit_v9_{tag}_{ts}_v9.json"
    with out_json.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(v9_sub, ensure_ascii=False, indent=2, allow_nan=False))

    ok_official, official_msg = gc.check_submission_official(out_json, ds["kit_dir"])

    invalid_shapely = 0
    oob_cnt = 0
    lbl_cnt = collections.Counter()
    sub_cnt = collections.Counter()
    for k in ds["test_keys"]:
        im = gc.read_im(by_key_te[k]["image"])
        h, w = im.shape[:2]
        for o in v9_sub[k]:
            lbl_cnt[o["label"]] += 1
            if o["label"] in ("crack", "hotspot"):
                sub_cnt[gc.subtype(o["label"], o.get("reason"))] += 1
            for x, y_v in o["points"]:
                if not (0.0 <= float(x) < float(w) and 0.0 <= float(y_v) < float(h)):
                    oob_cnt += 1
            if not Polygon(o["points"]).is_valid:
                invalid_shapely += 1

    raw_bytes = out_json.read_bytes()
    has_bom = raw_bytes.startswith(b"\xef\xbb\xbf")
    crlf_cnt = raw_bytes.count(b"\r\n")
    report_path = REPORT_DIR / f"validation_report_v9_{ts}.txt"
    rep = "\n".join([
        "========================================================================================",
        "AI CUP 2026 SOLAR V9 SUBMISSION EXPORT & AUDIT REPORT",
        "========================================================================================",
        f"Submission Path   : {out_json}",
        f"File Size         : {len(raw_bytes):,} bytes ({len(raw_bytes)/(1024*1024):.2f} MiB)",
        f"SHA-256           : {_sha256(out_json)}",
        f"BOM={has_bom} | CRLF={crlf_cnt} | InvalidShapely={invalid_shapely} | OOB={oob_cnt}",
        f"EO Mode           : {'V9 ResUNet34 640x960' if use_v9_eo else 'V3 ModuleNet'} (matched_cracks={matched_cracks}, fallback={fallback_cracks})",
        f"EO Cracks         : {eo_cracks}",
        f"Label Counts      : {dict(lbl_cnt)}",
        f"Root-Cause Counts : {dict(sub_cnt)} ({len(sub_cnt)}/6 covered)",
        f"Hotspot Params    : t_col={hs_res['best_t_col']:.3f}, tw_mono={hs_res['tw_mono']:.3f}, tc_close={hs_res['tc_cons']:.3f}, r34_ok={hs_res['r34_ok']}",
        f"COLOR Metrics     : trk_corr={hs_res['col_trk_corr']:.4f} | Top1200_agree={hs_res['col_top1200_agree']:.4f} | g_bins={hs_res['col_gbins']}",
        f"Full LOGO OOF     : F1_TIoU={mf['F1_TIoU']:.5f} | ProjScore={proj:.5f} | CauseCov={eval_full['cause_coverage']:.2f} | panel={mf['solar_panel']['F1']:.5f} crack={mf['crack']['F1']:.5f} hotspot={mf['hotspot']['F1']:.5f}",
        f"Official Checker  : ok={ok_official}",
        official_msg.strip(),
        "========================================================================================",
    ]) + "\n"
    report_path.write_text(rep, encoding="utf-8")
    print(rep)

    if not ok_official or invalid_shapely > 0 or oob_cnt > 0 or len(sub_cnt) < 6 or eo_cracks != 48:
        raise RuntimeError("V9 export failed strict audit checks!")
    gc.log(f"V9 Step B2 finished cleanly in {time.time()-t0:.1f}s -> {out_json}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force-v3-eo", action="store_true")
    args = parser.parse_args()
    main(force_v3_eo=args.force_v3_eo)
