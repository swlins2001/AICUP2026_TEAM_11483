"""V9 Part B Hybrid Check: Blend ResNet34-UNet (640x960) + ModuleNet (512x768) through gemini_geometry.localize_pair."""
from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCH_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache", "torch"))

import collections
import json
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

CODE_DIR = Path(__file__).resolve().parents[1]
SEG_DIR = Path(__file__).resolve().parent
CHATGPT_DIR = CODE_DIR.parent / "ChatGPT"
for _p in (str(CODE_DIR), str(SEG_DIR), str(CHATGPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

import gemini_common as gc
import gemini_geometry as gg
import solar_v2_seg as v2s
from v9_train_eo_seg import FH_EO, FW_EO, IM_MEAN, IM_STD, ResUNet34Seg, resize_eo

ART9 = CODE_DIR / "artifacts_v9"
SCRATCH_DIR = (Path(__file__).resolve().parents[3] / "產出" / "gemini" / "audit_scratch")


def _img_hw(path: str | Path) -> tuple[int, int]:
    with Image.open(path) as im:
        w, h = im.size
    return int(h), int(w)


def _proj_640_to_512(p0_640: np.ndarray, h0: int, w0: int) -> np.ndarray:
    s640 = min(FW_EO / float(w0), FH_EO / float(h0))
    w640, h640 = int(round(w0 * s640)), int(round(h0 * s640))
    s512 = min(v2s.FW / float(w0), v2s.FH / float(h0))
    w512, h512 = int(round(w0 * s512)), int(round(h0 * s512))
    valid = p0_640[:h640, :w640]
    resized = cv2.resize(valid, (w512, h512), interpolation=cv2.INTER_AREA)
    out = np.zeros((v2s.FH, v2s.FW), dtype=np.uint8)
    out[:h512, :w512] = np.clip(np.round(resized * 255.0), 0, 255).astype(np.uint8)
    return out


def _blend_u8(r34_u8: np.ndarray, v2_u8: np.ndarray, w_r34: float) -> np.ndarray:
    if w_r34 <= 0.0:
        return np.asarray(v2_u8, dtype=np.uint8)
    if w_r34 >= 1.0:
        return np.asarray(r34_u8, dtype=np.uint8)
    b = w_r34 * r34_u8.astype(np.float32) + (1.0 - w_r34) * np.asarray(v2_u8, dtype=np.float32)
    return np.clip(np.round(b), 0, 255).astype(np.uint8)


def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = gc.load_dataset_index()

    tr_frames = ds["train_frames"]
    ir_tr_by_frame = {m["frame"]: i for i, m in enumerate(tr_frames) if m["mod"] == "IR"}
    eo_tr_list = [(i_eo, m, ir_tr_by_frame[m["frame"]]) for i_eo, m in enumerate(tr_frames) if m["mod"] == "EO"]
    n_eo = len(eo_tr_list)
    gc.log(f"Loaded {n_eo} paired EO Train frames (device={device})")

    # Load cached 640x960 RGB tensors (matching eo_frames order in v9_train_eo_seg.py)
    eo_npy = np.load(ART9 / "eo_train_640x960.npy", mmap_mode="r")
    assert eo_npy.shape[0] == n_eo, f"Mismatch {eo_npy.shape[0]} vs {n_eo}"

    r34_oof_512 = np.zeros((n_eo, v2s.FH, v2s.FW), dtype=np.uint8)
    for fold in range(3):
        val_ids = [k for k, (_, m, _) in enumerate(eo_tr_list) if gc.GROUP_TO_FOLD[m["group"]] == fold]
        ck = torch.load(ART9 / f"eo_seg_r34_fold{fold}.pt", map_location="cpu", weights_only=False)
        net = ResUNet34Seg(pretrained=False).to(device)
        net.load_state_dict({k: v.float() for k, v in ck["state"].items()})
        net.eval()
        with torch.inference_mode():
            for i0 in range(0, len(val_ids), 4):
                chunk = val_ids[i0 : i0 + 4]
                xs = []
                hws = []
                for k in chunk:
                    rgb = eo_npy[k, :, :, :3].astype(np.float32) / 255.0
                    xs.append(((rgb - IM_MEAN) / IM_STD).transpose(2, 0, 1).astype(np.float32))
                    hws.append(_img_hw(eo_tr_list[k][1]["image"]))
                xt = torch.from_numpy(np.stack(xs)).to(device)
                xt_f = torch.flip(xt, dims=[-1])
                with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
                    p0 = 0.5 * (net(xt)[:, 0].float().sigmoid() + torch.flip(net(xt_f)[:, 0].float().sigmoid(), dims=[-1]))
                p0_np = p0.cpu().numpy()
                for b, k in enumerate(chunk):
                    r34_oof_512[k] = _proj_640_to_512(p0_np[b], hws[b][0], hws[b][1])
        del net
        torch.cuda.empty_cache()
        gc.log(f"[Fold {fold}] Computed 2x TTA OOF 512x768 maps for {len(val_ids)} frames ({time.time()-t0:.1f}s)")

    oof_maps = np.load(gg.V2_ART / "oof_seg_probability.npy", mmap_mode="r")

    def _eval_one(k: int, w_r34: float):
        i_eo, m_eo, i_ir = eo_tr_list[k]
        m_ir = tr_frames[i_ir]
        im_eo = gc.read_im(m_eo["image"])
        im_ir = gc.read_im(m_ir["image"])
        p_eo = _blend_u8(r34_oof_512[k], oof_maps[i_eo], w_r34)
        p_ir = np.asarray(oof_maps[i_ir], dtype=np.uint8)
        eo_polys, _, _ = gg.localize_pair(im_eo, im_ir, p_eo, p_ir)
        st = gc.tiou_stats(
            [{"label": "solar_panel", "points": s["points"]} for s in m_eo["evaluation_gt"]],
            [{"label": "solar_panel", "points": p} for p in eo_polys],
        )
        return m_eo["key"], m_eo["group"], eo_polys, st

    sample_ids = list(range(0, n_eo, 5))  # 210 frames
    sample_f1s: dict[float, float] = {}
    for w in (0.0, 0.45, 0.65, 1.00):
        with ThreadPoolExecutor(max_workers=4) as pool:
            res_s = list(pool.map(lambda kk: _eval_one(kk, w), sample_ids))
        agg_s = gc.aggregate([r[3] for r in res_s])["solar_panel"]
        sample_f1s[w] = float(agg_s["F1"])
        gc.log(f"[210-Frame Sample] w_r34={w:.2f} -> F1={agg_s['F1']:.5f} (R={agg_s['recall']:.4f}, P={agg_s['precision']:.4f}, pred={agg_s['predictions']}/GT={agg_s['GT']})")

    best_w = max((0.45, 0.65, 1.00), key=lambda w: sample_f1s[w])
    gc.log(f"Running FULL {n_eo}-frame EO OOF check at best w_r34={best_w:.2f}...")

    oof_polys: dict[str, list[list[list[float]]]] = {}
    stats_all = []
    stats_grp: dict[str, list[Any]] = collections.defaultdict(list)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for k_e, grp_e, polys, st in pool.map(lambda kk: _eval_one(kk, best_w), range(n_eo)):
            oof_polys[k_e] = polys
            stats_all.append(st)
            stats_grp[grp_e].append(st)

    overall = gc.aggregate(stats_all)["solar_panel"]
    per_grp = {g: gc.aggregate(lst)["solar_panel"] for g, lst in sorted(stats_grp.items())}
    gc.log(f"\n=== V9 HYBRID EO FULL OOF (w_r34={best_w:.2f}): F1={overall['F1']:.5f} (R={overall['recall']:.4f}, P={overall['precision']:.4f}, pred={overall['predictions']}/GT={overall['GT']}) ===")
    for g, d_g in per_grp.items():
        gc.log(f"  {g}: F1={d_g['F1']:.4f} (R={d_g['recall']:.4f}, P={d_g['precision']:.4f}, pred={d_g['predictions']:5d} / GT={d_g['GT']:5d})")

    gate_checks = {
        "overall_ge_0.830": bool(overall["F1"] >= 0.830),
        "G04_ge_0.970": bool(per_grp["G04"]["F1"] >= 0.970),
        "G10_ge_0.865": bool(per_grp["G10"]["F1"] >= 0.865),
        "G02_gt_0.7752": bool(per_grp["G02"]["F1"] > 0.7752),
    }
    passed_gate = all(gate_checks.values())
    gc.log(f"Hybrid Gate Checks: {gate_checks} -> passed_gate={passed_gate}")

    hybrid_rep: dict[str, Any] = {
        "best_w_r34": best_w,
        "sample_f1s": {str(k): v for k, v in sample_f1s.items()},
        "overall": overall,
        "groups": per_grp,
        "gate_checks": gate_checks,
        "passed_gate": passed_gate,
    }
    gc.save_json(ART9 / "v9_eo_hybrid_eval.json", hybrid_rep)

    if not passed_gate:
        gc.log("Hybrid EO did NOT pass acceptance gate; keeping v9_eo_seg_report.json passed_gate=False (Part A hotspot-only ship).")
        seg_rep_p = ART9 / "v9_eo_seg_report.json"
        if seg_rep_p.exists():
            seg_rep = json.loads(seg_rep_p.read_text(encoding="utf-8"))
            seg_rep["passed_gate"] = False
            seg_rep["hybrid_eval"] = hybrid_rep
            gc.save_json(seg_rep_p, seg_rep)
        return

    # Gate PASSED -> Run 3-fold Test inference + gg.localize_pair + visual audit!
    te_frames = ds["test_frames"]
    ir_te_by_frame = {m["frame"]: i for i, m in enumerate(te_frames) if m["mod"] == "IR"}
    eo_te_list = [(i_eo, m, ir_te_by_frame[m["frame"]]) for i_eo, m in enumerate(te_frames) if m["mod"] == "EO"]
    n_te = len(eo_te_list)
    r34_te_512 = np.zeros((n_te, v2s.FH, v2s.FW), dtype=np.uint8)

    models = []
    for fold in range(3):
        ck = torch.load(ART9 / f"eo_seg_r34_fold{fold}.pt", map_location="cpu", weights_only=False)
        net = ResUNet34Seg(pretrained=False).to(device)
        net.load_state_dict({k: v.float() for k, v in ck["state"].items()})
        net.eval()
        models.append(net)

    with torch.inference_mode():
        for i0 in range(0, n_te, 4):
            chunk = eo_te_list[i0 : i0 + 4]
            xs = []
            hws = []
            for _, m, _ in chunk:
                im = gc.read_im(m["image"])
                hws.append(im.shape[:2])
                pad, _, _ = resize_eo(im)
                rgb = pad[:, :, ::-1].astype(np.float32) / 255.0
                xs.append(((rgb - IM_MEAN) / IM_STD).transpose(2, 0, 1).astype(np.float32))
            xt = torch.from_numpy(np.stack(xs)).to(device)
            xt_f = torch.flip(xt, dims=[-1])
            pm = torch.zeros((len(chunk), FH_EO, FW_EO), dtype=torch.float32, device=device)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
                for mdl in models:
                    pm += 0.5 * (mdl(xt)[:, 0].float().sigmoid() + torch.flip(mdl(xt_f)[:, 0].float().sigmoid(), dims=[-1])) / 3.0
            pm_np = pm.cpu().numpy()
            for b in range(len(chunk)):
                r34_te_512[i0 + b] = _proj_640_to_512(pm_np[b], hws[b][0], hws[b][1])

    for mdl in models:
        del mdl
    torch.cuda.empty_cache()

    test_maps = np.load(gc.ART_DIR / "test_seg_probability_v1.npy", mmap_mode="r")

    def _te_one(k: int):
        i_eo, m_eo, i_ir = eo_te_list[k]
        m_ir = te_frames[i_ir]
        im_eo = gc.read_im(m_eo["image"])
        im_ir = gc.read_im(m_ir["image"])
        p_eo = _blend_u8(r34_te_512[k], test_maps[i_eo], best_w)
        p_ir = np.asarray(test_maps[i_ir], dtype=np.uint8)
        eo_polys, _, _ = gg.localize_pair(im_eo, im_ir, p_eo, p_ir)
        return m_eo["key"], eo_polys

    test_polys: dict[str, list[list[list[float]]]] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for k_e, polys in pool.map(_te_one, range(n_te)):
            test_polys[k_e] = polys

    with (gc.ART_DIR / "test_polygons_v1.pkl").open("rb") as f:
        v1_test = pickle.load(f)

    by_len_te = sorted([m for _, m, _ in eo_te_list], key=lambda m: -len(v1_test.get(m["key"], [])))
    pick_stems: list[str] = []
    for m in by_len_te:
        st = Path(m["key"]).stem
        if st not in pick_stems and len(v1_test.get(m["key"], [])) >= 80:
            pick_stems.append(st)
        if len(pick_stems) >= 3:
            break
    for st in ("test_001", "test_046"):
        if st not in pick_stems and len(pick_stems) < 5:
            pick_stems.append(st)

    rows_v = []
    by_te_k = {m["key"]: m for _, m, _ in eo_te_list}
    for st in pick_stems[:5]:
        k_e = f"test/EO/image/{st}.jpg"
        im = gc.read_im(by_te_k[k_e]["image"])
        h0, w0 = im.shape[:2]
        sx, sy = 640.0 / w0, 480.0 / h0
        v1_vis = cv2.resize(im, (640, 480))
        v9_vis = v1_vis.copy()
        for p in v1_test[k_e]:
            cv2.polylines(v1_vis, [(np.asarray(p, np.float32) * [sx, sy]).astype(np.int32)], True, (0, 255, 255), 1)
        for p in test_polys[k_e]:
            cv2.polylines(v9_vis, [(np.asarray(p, np.float32) * [sx, sy]).astype(np.int32)], True, (0, 255, 0), 1)
        cv2.putText(v1_vis, f"{st} V1 ModuleNet n={len(v1_test[k_e])}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        cv2.putText(v9_vis, f"{st} V9 Hybrid(w={best_w:.2f}) n={len(test_polys[k_e])}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        rows_v.append(np.hstack([v1_vis, v9_vis]))

    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    audit_img = SCRATCH_DIR / "v9_audit_eo_seg_frames.jpg"
    cv2.imencode(".jpg", np.vstack(rows_v), [int(cv2.IMWRITE_JPEG_QUALITY), 88])[1].tofile(str(audit_img))

    rep = {
        "overall": overall,
        "groups": per_grp,
        "w_r34": best_w,
        "sample_f1s": {str(k): v for k, v in sample_f1s.items()},
        "gate_checks": gate_checks,
        "audit_img": str(audit_img),
        "passed_gate": True,
    }
    gc.save_json(ART9 / "v9_eo_seg_report.json", rep)

    oof_cache = ART9 / "v9_eo_oof_polys.pkl"
    with oof_cache.with_suffix(".tmp").open("wb") as f:
        pickle.dump(oof_polys, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(oof_cache.with_suffix(".tmp"), oof_cache)

    test_cache = ART9 / "v9_eo_test_polys.pkl"
    with test_cache.with_suffix(".tmp").open("wb") as f:
        pickle.dump(test_polys, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(test_cache.with_suffix(".tmp"), test_cache)

    gc.log(f"V9 Hybrid EO Test extraction finished in {time.time()-t0:.1f}s -> {audit_img}")


if __name__ == "__main__":
    main()
