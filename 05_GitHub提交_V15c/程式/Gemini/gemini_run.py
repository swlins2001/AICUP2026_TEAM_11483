"""Step 5: End-to-End OOF Official Metric Verification & Submission Builder."""
from __future__ import annotations

import argparse
import collections
import os
import pickle
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2

import gemini_common as gc
import gemini_geometry as gg
import gemini_features as gf
import gemini_models as gm


def _get_image_dims(frames: list[dict[str, Any]], workers: int = 6) -> dict[str, tuple[int, int]]:
    def _one(m):
        im = gc.read_im(m["image"])
        return m["key"], (im.shape[1], im.shape[0])

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(_one, frames))


def build_predictions_dict(
    frames: list[dict[str, Any]],
    polys_by_key: dict[str, list[list[list[float]]]],
    packs: dict[str, dict[str, Any]],
    masks_by_mod: dict[str, Any],
    causes_by_mod: dict[str, list[str]],
    is_train: bool,
    dims_by_key: dict[str, tuple[int, int]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Assemble submission/evaluation dict matching official JSON schema."""
    slice_field = "tr_slices" if is_train else "te_slices"
    pred_by_key: dict[str, list[dict[str, Any]]] = {}

    for m in frames:
        key = m["key"]
        mod = m["mod"]
        polys = polys_by_key.get(key, [])
        s, e = packs[mod][slice_field][key]
        assert (e - s) == len(polys), f"Slice length mismatch for {key}: {e-s} vs {len(polys)}"

        mask_sub = masks_by_mod[mod][s:e]
        cause_sub = causes_by_mod[mod][s:e]
        anom_lbl = gc.ANOM_LABEL[mod]

        items: list[dict[str, Any]] = []
        for pts, is_anom, c_name in zip(polys, mask_sub, cause_sub):
            if bool(is_anom):
                items.append({
                    "label": anom_lbl,
                    "points": pts,
                    "reason": gc.REASONS[c_name],
                })
            else:
                items.append({
                    "label": "solar_panel",
                    "points": pts,
                })

        if dims_by_key is not None:
            w, h = dims_by_key[key]
        else:
            w, h = m["width"], m["height"]
        pred_by_key[key] = gc.sanitize_polygons_for_submission(items, w, h)
    return pred_by_key


def run_all(
    min_tiou_for_submit: float = 0.850,
    force_submit: bool = False,
    refresh_models: bool = False,
    workers: int = 6,
) -> dict[str, Any]:
    ds = gc.load_dataset_index()
    gg.run_localization_pipeline(refresh=False, workers=workers)
    gf.run_feature_pipeline(refresh=False, workers=workers)
    models_res = gm.run_models_pipeline(refresh=refresh_models, keep_graphs=True, workers=workers)

    with (gc.ART_DIR / "oof_polygons_v1.pkl").open("rb") as f:
        oof_polys = pickle.load(f)
    with (gc.ART_DIR / "test_polygons_v1.pkl").open("rb") as f:
        test_polys = pickle.load(f)
    with (gc.ART_DIR / "features_EO_v1.pkl").open("rb") as f:
        pack_eo = pickle.load(f)
    with (gc.ART_DIR / "features_IR_v1.pkl").open("rb") as f:
        pack_ir = pickle.load(f)
    packs = {"EO": pack_eo, "IR": pack_ir}

    # Evaluate strict Nested-CV OOF predictions on ALL 2,092 train frames
    oof_masks_nested = {
        "EO": models_res["EO"]["s2"]["nested_mask"],
        "IR": models_res["IR"]["s2"]["nested_mask"],
    }
    oof_causes = {
        "EO": models_res["EO"]["cause"]["oof_cause"],
        "IR": models_res["IR"]["cause"]["oof_cause"],
    }
    pred_oof_nested = build_predictions_dict(
        ds["train_frames"], oof_polys, packs, oof_masks_nested, oof_causes, is_train=True
    )
    eval_nested = gc.evaluate_predictions(ds["train_frames"], pred_oof_nested)

    # Also evaluate Consensus OOF predictions (using final test policy thresholds)
    oof_masks_cons = {
        "EO": models_res["EO"]["s2"]["consensus_mask"],
        "IR": models_res["IR"]["s2"]["consensus_mask"],
    }
    pred_oof_cons = build_predictions_dict(
        ds["train_frames"], oof_polys, packs, oof_masks_cons, oof_causes, is_train=True
    )
    eval_cons = gc.evaluate_predictions(ds["train_frames"], pred_oof_cons)

    # Also evaluate 5-Fold Frame-Stratified OOF predictions (diagnostic on seen plants)
    oof_masks_fg = {
        "EO": models_res["EO"]["s2"]["frame_cv_mask"],
        "IR": models_res["IR"]["s2"]["frame_cv_mask"],
    }
    pred_oof_fg = build_predictions_dict(
        ds["train_frames"], oof_polys, packs, oof_masks_fg, oof_causes, is_train=True
    )
    eval_fg = gc.evaluate_predictions(ds["train_frames"], pred_oof_fg)

    m_n = eval_nested["metrics"]
    m_c = eval_cons["metrics"]
    m_f = eval_fg["metrics"]
    proj_nested = 0.70 * m_n["F1_TIoU"] + 0.30 * 1.0
    proj_cons = 0.70 * m_c["F1_TIoU"] + 0.30 * 1.0
    proj_fg = 0.70 * m_f["F1_TIoU"] + 0.30 * 1.0

    gc.log("==========================================================")
    gc.log(
        f"OFFICIAL OOF (STRICT NESTED CV): F1_TIoU={m_n['F1_TIoU']:.5f} | ProjScore={proj_nested:.5f} | CauseCov={eval_nested['cause_coverage']:.2f}"
    )
    gc.log(
        f"  solar_panel={m_n['solar_panel']['F1']:.5f} (R={m_n['solar_panel']['recall']:.4f}, P={m_n['solar_panel']['precision']:.4f}, {m_n['solar_panel']['predictions']}/{m_n['solar_panel']['GT']})"
    )
    gc.log(
        f"  crack      ={m_n['crack']['F1']:.5f} (R={m_n['crack']['recall']:.4f}, P={m_n['crack']['precision']:.4f}, {m_n['crack']['predictions']}/{m_n['crack']['GT']})"
    )
    gc.log(
        f"  hotspot    ={m_n['hotspot']['F1']:.5f} (R={m_n['hotspot']['recall']:.4f}, P={m_n['hotspot']['precision']:.4f}, {m_n['hotspot']['predictions']}/{m_n['hotspot']['GT']})"
    )
    gc.log(
        f"OFFICIAL OOF (CONSENSUS PARAMS): F1_TIoU={m_c['F1_TIoU']:.5f} | ProjScore={proj_cons:.5f} | CauseCov={eval_cons['cause_coverage']:.2f}"
    )
    gc.log(
        f"  cons detail: panel={m_c['solar_panel']['F1']:.5f} crack={m_c['crack']['F1']:.5f}({m_c['crack']['predictions']}/{m_c['crack']['GT']}) hotspot={m_c['hotspot']['F1']:.5f}({m_c['hotspot']['predictions']}/{m_c['hotspot']['GT']})"
    )
    gc.log(
        f"OFFICIAL OOF (5-FRAME STRATIFIED): F1_TIoU={m_f['F1_TIoU']:.5f} | ProjScore={proj_fg:.5f} | CauseCov={eval_fg['cause_coverage']:.2f}"
    )
    gc.log(
        f"  5-frame detail: panel={m_f['solar_panel']['F1']:.5f} crack={m_f['crack']['F1']:.5f}({m_f['crack']['predictions']}/{m_f['crack']['GT']}) hotspot={m_f['hotspot']['F1']:.5f}({m_f['hotspot']['predictions']}/{m_f['hotspot']['GT']})"
    )
    gc.log(f"  Cause matches (nested): {eval_nested['cause_matches']} | Subtype correct: {eval_nested['subtype_correct']}")
    gc.log("Per-group F1_TIoU (Nested CV):")
    for grp, gm_res in sorted(eval_nested["groups"].items()):
        gc.log(
            f"  {grp}: panel={gm_res['solar_panel']['F1']:.4f} "
            f"crack={gm_res['crack']['F1']:.4f}({gm_res['crack']['predictions']}/{gm_res['crack']['GT']}) "
            f"hotspot={gm_res['hotspot']['F1']:.4f}({gm_res['hotspot']['predictions']}/{gm_res['hotspot']['GT']})"
        )
    gc.log("==========================================================")

    report = {
        "nested": eval_nested,
        "consensus": eval_cons,
        "frame_cv": eval_fg,
        "proj_score_nested_if_text1": proj_nested,
        "proj_score_cons_if_text1": proj_cons,
        "proj_score_frame_cv_if_text1": proj_fg,
        "params": {
            "EO": models_res["EO"]["s2"]["params"],
            "IR": models_res["IR"]["s2"]["params"],
        },
        "cause_oof_acc": {
            "EO": models_res["EO"]["cause"]["oof_acc"],
            "IR": models_res["IR"]["cause"]["oof_acc"],
        },
    }
    try:
        gc.save_json(gc.ART_DIR / "oof_evaluation_v3.json", report)
    except PermissionError:
        gc.save_json(gm._V3_SCRATCH_DIR / "oof_evaluation_v3.json", report)

    if eval_cons["cause_coverage"] < 1.0 or eval_nested["cause_coverage"] < 1.0:
        gc.log("WARNING: cause_coverage < 1.0 on OOF! Halting submission export.")
        return {"report": report, "submission": None}

    best_tiou = max(m_n["F1_TIoU"], m_c["F1_TIoU"])
    if best_tiou < min_tiou_for_submit and not force_submit:
        gc.log(
            f"HOLDING SUBMISSION: max(Nested, Consensus) F1_TIoU={best_tiou:.5f} < min_tiou_for_submit={min_tiou_for_submit:.5f}. Tune before submitting."
        )
        return {"report": report, "submission": None}

    # Build Test Predictions
    test_dims = _get_image_dims(ds["test_frames"], workers=workers)
    te_masks = {
        "EO": models_res["EO"]["s2"]["test_mask"],
        "IR": models_res["IR"]["s2"]["test_mask"],
    }
    te_causes = {
        "EO": models_res["EO"]["cause"]["te_cause"],
        "IR": models_res["IR"]["cause"]["te_cause"],
    }
    test_pred = build_predictions_dict(
        ds["test_frames"], test_polys, packs, te_masks, te_causes, is_train=False, dims_by_key=test_dims
    )

    # Order keys identically to test_images.csv
    ordered_test = {k: test_pred[k] for k in ds["test_keys"]}
    lbl_counts = collections.Counter(p["label"] for rows in ordered_test.values() for p in rows)
    cause_counts = collections.Counter(
        gc.subtype(p["label"], p.get("reason"))
        for rows in ordered_test.values()
        for p in rows
        if p["label"] in ("crack", "hotspot")
    )
    te_cov = len(cause_counts) / float(len(gc.CAUSES))
    gc.log(f"Test label counts: {dict(lbl_counts)}")
    gc.log(f"Test subtype counts ({len(cause_counts)}/{len(gc.CAUSES)}, cov={te_cov:.2f}): {dict(cause_counts)}")
    if len(cause_counts) < len(gc.CAUSES) and not force_submit:
        raise RuntimeError(f"Test cause_coverage < 1.0 ({len(cause_counts)}/{len(gc.CAUSES)}): {dict(cause_counts)}")

    pe = models_res["EO"]["s2"]["params"]
    pi = models_res["IR"]["s2"]["params"]
    tag_e = f"e{int(round(pe['thr']*100))}"
    tag_i = f"i{int(round(pi['thr']*100))}"
    sub_name = f"summit_v3_s2trk_{tag_e}_{tag_i}_{gc.stamp()}_v3.json"
    sub_path = gc.OUT_DIR / sub_name
    gc.save_json(sub_path, ordered_test)

    ok, msg = gc.check_submission_official(sub_path, ds["kit_dir"])
    gc.log(f"Official checker ({sub_path.name}): ok={ok}\n{msg.strip()}")
    if not ok:
        raise RuntimeError(f"Submission failed official checker: {msg}")

    zip_path = sub_path.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(sub_path, arcname=sub_path.name)
    gc.log(f"Saved companion zip: {zip_path.name} ({zip_path.stat().st_size / 1024.0:.1f} KB)")

    test_summary = {
        "submission": str(sub_path),
        "zip": str(zip_path),
        "test_label_counts": dict(lbl_counts),
        "test_subtype_counts": dict(cause_counts),
        "test_cause_coverage": te_cov,
        "checker_ok": ok,
    }
    try:
        gc.save_json(gc.ART_DIR / "test_summary_v3.json", test_summary)
    except PermissionError:
        gc.save_json(gm._V3_SCRATCH_DIR / "test_summary_v3.json", test_summary)
    return {"report": report, "submission": str(sub_path), "test_summary": test_summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-tiou", type=float, default=0.850)
    parser.add_argument("--force", "--force-submit", dest="force", action="store_true")
    parser.add_argument("--refresh-models", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run_all(
        min_tiou_for_submit=args.min_tiou,
        force_submit=args.force,
        refresh_models=args.refresh_models,
        workers=args.workers,
    )
