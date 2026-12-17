"""AI CUP 2026 Solar Panel Defect Detection — Common Utilities & Official Metric."""
from __future__ import annotations

import collections
import csv
import json
import os
import pickle
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

# Configure cache/thread env before importing scientific stacks
CODE_DIR = Path(__file__).resolve().parent
ROOT_DIR = CODE_DIR.parents[1]
ART_DIR = CODE_DIR / "artifacts_v1"
OUT_DIR = ROOT_DIR / "產出" / "gemini"
CACHE_DIR = CODE_DIR / ".cache"

for _d in (ART_DIR, OUT_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR / "mpl"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(CACHE_DIR / "yolo"))

import cv2
import numpy as np
import shapely
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

CLASSES = ["solar_panel", "crack", "hotspot"]
MODS = ["EO", "IR"]
ANOM_LABEL = {"EO": "crack", "IR": "hotspot"}

CAUSES = [
    "crack_deep",
    "crack_surface",
    "hotspot_module",
    "hotspot_internal",
    "hotspot_string",
    "hotspot_cell",
]
EO_CAUSES = ["crack_deep", "crack_surface"]
IR_CAUSES = ["hotspot_module", "hotspot_internal", "hotspot_string", "hotspot_cell"]

REASONS = {
    "crack_deep": "模組板破裂，導電路徑因結構受損而受到影響。",
    "crack_surface": "模組表面出現局部破損，屬實體結構損傷。",
    "hotspot_module": "推測為模組板破裂造成導電路徑受損及局部電阻增加，進而產生異常發熱。",
    "hotspot_internal": "推測可能因內部隱裂、電性異常或局部電阻增加，導致異常發熱產生。",
    "hotspot_string": "推測可能旁路二極體導通/異常或部分電池串工作異常。",
    "hotspot_cell": "電池片局部異常高溫，推測裂紋造成導電路徑受損及局部電阻增加，進而產生異常發熱。",
}

# Reproducible 3-fold GroupKFold assignment balanced across both crack & hotspot groups
GROUP_TO_FOLD = {
    "G04": 0, "G06": 0, "G09": 0, "G12": 0,
    "G01": 1, "G05": 1, "G08": 1, "G11": 1,
    "G02": 2, "G03": 2, "G07": 2, "G10": 2,
}


def stamp() -> str:
    return datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S")


def log(*args: Any) -> None:
    print(datetime.now().strftime("%H:%M:%S"), *args, flush=True)


def save_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def read_im(path: str | Path) -> np.ndarray:
    buf = np.fromfile(str(path), dtype=np.uint8)
    im = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError(f"Cannot decode image: {path}")
    return im


def resolve_paths() -> dict[str, Any]:
    data = next((ROOT_DIR / n for n in ["資料", "資料集"] if (ROOT_DIR / n).is_dir()), None)
    if data is None:
        raise FileNotFoundError(f"Cannot find 資料 or 資料集 under {ROOT_DIR}")
    train_dir = next(p for p in data.rglob("train") if (p / "EO" / "label").is_dir())
    test_dir = next(p for p in data.rglob("test") if (p / "EO" / "image").is_dir())
    kit_dir = next(data.rglob("make_submission.py")).parent
    groups_csv = next(data.rglob("train_groups.csv"))
    with groups_csv.open(encoding="utf-8-sig") as f:
        groupmap = {r["frame_id"]: r["group"] for r in csv.DictReader(f)}
    with (kit_dir / "test_images.csv").open(encoding="utf-8-sig") as f:
        test_keys = [r["filename"] for r in csv.DictReader(f)]
    if len(set(test_keys)) != len(test_keys):
        raise ValueError("Duplicate keys in test_images.csv")
    return {
        "data": data,
        "train": train_dir,
        "test": test_dir,
        "kit": kit_dir,
        "groupmap": groupmap,
        "test_keys": test_keys,
    }


def subtype(label: str, reason: str | None) -> str:
    r = reason or ""
    if label == "solar_panel":
        return "normal"
    if label == "crack":
        return "crack_deep" if any(w in r for w in ["導電", "電流", "電性", "內部", "貫穿"]) else "crack_surface"
    if any(w in r for w in ["二極體", "電池串", "整串", "該串", "條狀"]):
        return "hotspot_string"
    if any(w in r for w in ["單一電池片", "單片電池", "該片電池", "電池片局部", "該電池片", "電池片上", "該處電池片", "裂紋"]):
        return "hotspot_cell"
    if any(w in r for w in ["模組板", "板破", "板龜", "板已", "結構破"]):
        return "hotspot_module"
    return "hotspot_internal"


def as_polygon(points: Any) -> Polygon:
    a = np.asarray(points, dtype=float)
    if len(a) == 2:
        (x0, y0), (x1, y1) = a
        a = np.array([
            [min(x0, x1), min(y0, y1)],
            [max(x0, x1), min(y0, y1)],
            [max(x0, x1), max(y0, y1)],
            [min(x0, x1), max(y0, y1)],
        ])
    p = Polygon(a)
    if not p.is_valid:
        p = p.buffer(0)
    return p


def overlaps(pred: list[Polygon], gt: list[Polygon]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not pred or not gt:
        return (
            np.zeros((len(pred), len(gt)), np.float64),
            np.zeros((len(pred), len(gt)), np.float64),
            np.array([p.area for p in pred], np.float64),
            np.array([g.area for g in gt], np.float64),
        )
    pa = np.array(pred, dtype=object)
    ga = np.array(gt, dtype=object)
    inter = shapely.area(shapely.intersection(pa[:, None], ga[None, :]))
    ap = shapely.area(pa)
    ag = shapely.area(ga)
    iou = inter / np.maximum(ap[:, None] + ag[None, :] - inter, 1e-9)
    return inter, iou, ap, ag


def tiou_stats(gt: list[dict], pred: list[dict]) -> dict[str, list[float | int]]:
    """Exact localization TIoU statistics matching official evaluation kit section 5."""
    stats: dict[str, list[float | int]] = {}
    for c in CLASSES:
        g = [as_polygon(x["points"]) for x in gt if x["label"] == c]
        p = [as_polygon(x["points"]) for x in pred if x["label"] == c]
        inter, iou, ap, ag = overlaps(p, g)
        r = 0.0
        s = np.zeros(len(p), dtype=np.float64)
        if len(p) and len(g):
            bp = inter.argmax(0)
            r = float(sum(iou[bp[j], j] * inter[bp[j], j] / max(ag[j], 1e-9) for j in range(len(g))))
            bg = inter.argmax(1)
            for i, j in enumerate(bg):
                if inter[i, j] <= 0:
                    continue
                other = [g[k] for k in range(len(g)) if k != j and inter[i, k] > 0]
                if other:
                    o = p[i].intersection(unary_union(other).difference(g[j])).area / max(ap[i], 1e-9)
                else:
                    o = 0.0
                s[i] = iou[i, j] * max(0.0, 1.0 - o)
            for j in range(len(g)):
                inds = np.where(bg == j)[0]
                if len(inds) > 1:
                    keep = inds[np.argmax(s[inds])]
                    for i in inds:
                        if i != keep:
                            s[i] = 0.0
        stats[c] = [r, float(s.sum()), len(g), len(p)]
    return stats


def aggregate(stats_list: list[dict[str, list[float | int]]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    f1s: list[float] = []
    for c in CLASSES:
        r, s, ng, npred = np.sum([x[c] for x in stats_list], axis=0)
        recall = float(r / ng) if ng else 0.0
        precision = float(s / npred) if npred else 0.0
        f1 = float(2 * recall * precision / (recall + precision)) if (recall + precision) > 0 else 0.0
        result[c] = {
            "recall": recall,
            "precision": precision,
            "F1": f1,
            "GT": int(ng),
            "predictions": int(npred),
        }
        if ng or npred:
            f1s.append(f1)
    result["F1_TIoU"] = float(np.mean(f1s)) if f1s else 0.0
    return result


def evaluate_predictions(
    frames: list[dict[str, Any]],
    pred_by_key: dict[str, list[dict[str, Any]]],
    classes_for_mean: tuple[str, ...] = ("solar_panel", "crack", "hotspot"),
) -> dict[str, Any]:
    """Compute full official TIoU metrics + root-cause match coverage across frames."""
    stats_all: list[dict[str, Any]] = []
    stats_by_group: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    cause_matches = collections.Counter()
    subtype_correct = collections.Counter()
    gt_cause_counts = collections.Counter()

    for m in frames:
        gt = m["evaluation_gt"]
        pred = pred_by_key.get(m["key"], [])
        st = tiou_stats(gt, pred)
        stats_all.append(st)
        stats_by_group[m["split_group"]].append(st)

        for g in gt:
            if g["label"] in ("crack", "hotspot"):
                gt_cause_counts[subtype(g["label"], g.get("reason"))] += 1

        # Match anomaly predictions to GT (IoU >= 0.5, greedy by IoU, matching official text scorer)
        for cls in ("crack", "hotspot"):
            gt_c = [g for g in gt if g["label"] == cls]
            pr_c = [p for p in pred if p["label"] == cls]
            if not gt_c or not pr_c:
                continue
            gp = [as_polygon(x["points"]) for x in gt_c]
            pp = [as_polygon(x["points"]) for x in pr_c]
            _, ious, _, _ = overlaps(pp, gp)
            pairs = []
            for pi in range(len(pp)):
                for gi in range(len(gp)):
                    if ious[pi, gi] >= 0.5:
                        pairs.append((float(ious[pi, gi]), pi, gi))
            pairs.sort(reverse=True)
            used_p, used_g = set(), set()
            for _, pi, gi in pairs:
                if pi in used_p or gi in used_g:
                    continue
                used_p.add(pi)
                used_g.add(gi)
                gt_sub = subtype(cls, gt_c[gi].get("reason"))
                pr_sub = subtype(cls, pr_c[pi].get("reason"))
                cause_matches[gt_sub] += 1
                if gt_sub == pr_sub:
                    subtype_correct[gt_sub] += 1

    agg = aggregate(stats_all)
    used_f1 = [agg[c]["F1"] for c in classes_for_mean if (agg[c]["GT"] or agg[c]["predictions"])]
    agg["F1_TIoU"] = float(np.mean(used_f1)) if used_f1 else 0.0

    groups_out = {g: aggregate(lst) for g, lst in sorted(stats_by_group.items())}
    matched_causes = sum(1 for c in CAUSES if cause_matches[c] > 0)
    cause_cov = matched_causes / len(CAUSES)
    return {
        "metrics": agg,
        "groups": groups_out,
        "cause_matches": {c: int(cause_matches[c]) for c in CAUSES},
        "subtype_correct": {c: int(subtype_correct[c]) for c in CAUSES},
        "gt_causes": {c: int(gt_cause_counts[c]) for c in CAUSES},
        "cause_coverage": float(cause_cov),
    }


def _rebase_dataset_paths(ds: dict[str, Any]) -> dict[str, Any]:
    """[整理 2026-11-29] The cached index stores absolute image paths from the machine that built it.
    Re-point them at this checkout's 資料/ (same layout, derived from each frame's key) so the pipeline
    runs from any folder / machine. Only path strings change; labels, groups and folds are untouched."""
    paths = resolve_paths()
    for m in ds["train_frames"]:
        m["image"] = str(paths["train"] / m["mod"] / "image" / f"{m['frame']}.jpg")
    for m in ds["test_frames"]:
        m["image"] = str(paths["test"].parent / m["key"])
    ds["kit_dir"] = str(paths["kit"])
    missing = [m["image"] for m in ds["train_frames"] + ds["test_frames"] if not Path(m["image"]).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} dataset images not found under {paths['data']}, e.g. {missing[0]}")
    return ds


def load_dataset_index(refresh: bool = False) -> dict[str, Any]:
    """Load audited train & test frame metadata with reproducible GroupKFold assignments."""
    cache_path = ART_DIR / "dataset_index_v1.pkl"
    if cache_path.exists() and not refresh:
        with cache_path.open("rb") as f:
            return _rebase_dataset_paths(pickle.load(f))

    paths = resolve_paths()
    train_dir: Path = paths["train"]
    test_dir: Path = paths["test"]
    groupmap: dict[str, str] = paths["groupmap"]
    test_keys: list[str] = paths["test_keys"]

    # Check if ChatGPT's index_v2 exists so split_group matches 100% identically
    v2_idx_path = ROOT_DIR / "程式" / "ChatGPT" / "artifacts_v2.0.0" / "index_v2.json"
    v2_split_map: dict[str, tuple[str, int]] = {}
    if v2_idx_path.exists():
        v2_obj = json.loads(v2_idx_path.read_text(encoding="utf-8"))
        for m in v2_obj["frames"]:
            v2_split_map[m["key"]] = (m["split_group"], int(m["fold"]))

    train_frames: list[dict[str, Any]] = []
    for mod in MODS:
        for lbl_path in sorted((train_dir / mod / "label").glob("*.json")):
            stem = lbl_path.stem
            im_path = train_dir / mod / "image" / f"{stem}.jpg"
            im = read_im(im_path)
            h, w = im.shape[:2]
            raw_json = json.loads(lbl_path.read_text(encoding="utf-8-sig"))
            group = groupmap[stem]
            key = f"train/{mod}/image/{stem}.jpg"
            if key in v2_split_map:
                split_group, fold = v2_split_map[key]
            else:
                split_group = group
                fold = GROUP_TO_FOLD.get(group, 0)

            eval_gt = []
            clean_gt = []
            seen = set()
            for j, s in enumerate(raw_json.get("shapes", [])):
                lbl = str(s.get("label", "")).strip()
                if lbl not in CLASSES or (mod == "EO" and lbl == "hotspot") or (mod == "IR" and lbl == "crack"):
                    continue
                pts_arr = np.asarray(s.get("points", []), dtype=float)
                if pts_arr.ndim != 2 or pts_arr.shape[1] != 2 or len(pts_arr) < 3 or not np.isfinite(pts_arr).all():
                    continue
                reason = str(s.get("reason") or "").replace("\u200b", "").replace("\ufeff", "").strip()
                eval_gt.append({"label": lbl, "points": pts_arr.tolist(), "reason": reason})

                poly = as_polygon(pts_arr)
                clipped = poly.intersection(box(0, 0, w - 1, h - 1))
                if clipped.is_empty or clipped.area < 16 or clipped.geom_type != "Polygon":
                    continue
                cpts = np.round(np.asarray(clipped.exterior.coords[:-1]), 4).tolist()
                ckey = (lbl, tuple(map(tuple, np.round(cpts, 2))))
                if ckey in seen:
                    continue
                seen.add(ckey)
                clean_gt.append({
                    "label": lbl,
                    "points": cpts,
                    "reason": reason,
                    "cause": subtype(lbl, reason),
                    "source_object": j,
                })

            train_frames.append({
                "key": key,
                "image": str(im_path),
                "mod": mod,
                "frame": stem,
                "group": group,
                "split_group": split_group,
                "fold": fold,
                "width": w,
                "height": h,
                "gt": clean_gt,
                "evaluation_gt": eval_gt,
            })

    test_frames: list[dict[str, Any]] = []
    for key in test_keys:
        # key format: test/EO/image/test_0001.jpg
        parts = key.split("/")
        mod = parts[1]
        stem = Path(parts[-1]).stem
        im_path = test_dir.parent / key
        test_frames.append({
            "key": key,
            "image": str(im_path),
            "mod": mod,
            "frame": stem,
        })

    dataset = {
        "train_frames": train_frames,
        "test_frames": test_frames,
        "test_keys": test_keys,
        "kit_dir": str(paths["kit"]),
    }
    with cache_path.with_suffix(".tmp").open("wb") as f:
        pickle.dump(dataset, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(cache_path.with_suffix(".tmp"), cache_path)
    log(f"Saved dataset_index_v1.pkl: {len(train_frames)} train frames, {len(test_frames)} test frames")
    return dataset


def polygon_quad(points: Any) -> np.ndarray:
    p = np.asarray(points, np.float32)
    hull = cv2.convexHull(p).reshape(-1, 2)
    if len(hull) != 4:
        hull = cv2.boxPoints(cv2.minAreaRect(hull))
    center = hull.mean(0)
    hull = hull[np.argsort(np.arctan2(hull[:, 1] - center[1], hull[:, 0] - center[0]))]
    hull = np.roll(hull, -np.argmin(hull.sum(1)), 0)
    if np.linalg.norm(hull[1] - hull[0]) > np.linalg.norm(hull[2] - hull[1]):
        hull = np.roll(hull, -1, 0)
    return hull.astype(np.float32)


def normalize_ir_frame(im: np.ndarray) -> np.ndarray:
    """Contrast-normalized 3-channel uint8 view of IR frame preserving within-frame deltaT."""
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    fg_mask = im.max(2) > 6
    fg = gray[fg_mask]
    if len(fg) < 64:
        return im
    lo, hi = np.quantile(fg, [0.01, 0.99])
    span = max(float(hi - lo), 18.0)
    norm = np.clip((gray.astype(np.float32) - lo) * 230.0 / span + 12.0, 0, 255).astype(np.uint8)
    norm[~fg_mask] = 0
    return cv2.cvtColor(norm, cv2.COLOR_GRAY2BGR)


def crop_module_rectified(im: np.ndarray, points: Any, out_w: int = 96, out_h: int = 144, pad: float = 1.02) -> np.ndarray:
    q = polygon_quad(points)
    center = q.mean(0)
    q = center + (q - center) * pad
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], np.float32)
    return cv2.warpPerspective(im, cv2.getPerspectiveTransform(q, dst), (out_w, out_h), flags=cv2.INTER_LINEAR)


def check_submission_official(sub_path: str | Path, kit_dir: str | Path | None = None) -> tuple[bool, str]:
    if kit_dir is None:
        kit_dir = resolve_paths()["kit"]
    kit_dir = Path(kit_dir)
    cmd = [
        sys.executable,
        str(kit_dir / "make_submission.py"),
        "--check",
        str(sub_path),
        "--test-images",
        str(kit_dir / "test_images.csv"),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return res.returncode == 0, res.stdout + "\n" + res.stderr


def sanitize_polygons_for_submission(items: list[dict[str, Any]], width: int, height: int) -> list[dict[str, Any]]:
    """Enforce platform limits deterministically (<=500 objs/img, 3..100 vertices, finite, valid Shapely Polygon)."""
    clean: list[dict[str, Any]] = []
    for obj in items:
        pts = np.asarray(obj["points"], dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3 or not np.isfinite(pts).all():
            continue
        pts[:, 0] = np.clip(pts[:, 0], 0.0, float(width - 1))
        pts[:, 1] = np.clip(pts[:, 1], 0.0, float(height - 1))
        poly = as_polygon(pts)
        if poly.is_empty or poly.area < 12.0:
            continue
        if len(pts) > 100:
            simp = poly.simplify(1.5, preserve_topology=True)
            if simp.geom_type != "Polygon":
                continue
            pts = np.asarray(simp.exterior.coords[:-1])
            if len(pts) > 100:
                pts = cv2.boxPoints(cv2.minAreaRect(pts.astype(np.float32)))
        pts_list = [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in pts]
        row: dict[str, Any] = {
            "label": str(obj["label"]),
            "points": pts_list,
        }
        if obj["label"] in ("crack", "hotspot"):
            row["reason"] = str(obj.get("reason") or REASONS["crack_deep" if obj["label"] == "crack" else "hotspot_internal"]).strip()[:500]
        clean.append(row)
    if len(clean) > 500:
        # Keep anomalies first, then largest panels
        clean.sort(key=lambda r: (0 if r["label"] != "solar_panel" else 1, -as_polygon(r["points"]).area))
        clean = clean[:500]
    return clean


if __name__ == "__main__":
    ds = load_dataset_index(refresh=False)
    eo_n = sum(1 for m in ds["train_frames"] if m["mod"] == "EO")
    ir_n = sum(1 for m in ds["train_frames"] if m["mod"] == "IR")
    gt_counts = collections.Counter(s["label"] for m in ds["train_frames"] for s in m["evaluation_gt"])
    log(f"Audit OK: EO={eo_n}, IR={ir_n}, test={len(ds['test_frames'])}, GT={dict(gt_counts)}")
