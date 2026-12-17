"""Does the black de-identification mask (everything outside GT polygons is filled black) reveal which modules were
labelled hotspot? For every train IR GT module: fraction of black pixels in a thin ring just outside / inside its polygon.
Reports AUC hotspot-vs-panel per feature, overall and per group.
python b22_seam_probe.py"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TR = ROOT / "資料/Train/9_16_train_set/train/IR"


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    r = allv.argsort().argsort() + 1.0
    # average ranks for ties
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r)
    r = (sums / cnt)[inv]
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def feats(im, poly):
    h, w = im.shape[:2]
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1)
    k = np.ones((3, 3), np.uint8)
    out2 = cv2.dilate(m, k, iterations=2) - m
    in2 = m - cv2.erode(m, k, iterations=2)
    black = im.max(2) < 25
    f = {}
    f["out_black"] = black[out2 > 0].mean() if out2.any() else 0
    f["in_black"] = black[in2 > 0].mean() if in2.any() else 0
    # inner ring darker than module body (dark outline drawn inside)
    g = im.astype(np.float32).mean(2)
    body = (cv2.erode(m, k, iterations=4) > 0)
    f["in_rel"] = (g[in2 > 0].mean() / max(g[body].mean(), 1)) if body.any() and in2.any() else 1
    return f


def main():
    grp = {r["frame_id"]: r["group"] for r in csv.DictReader(open(ROOT / "資料/test/SolarDefectDataset_supplement/train_groups.csv", encoding="utf-8"))}
    data = defaultdict(lambda: defaultdict(list))
    for lf in sorted((TR / "label").glob("*.json")):
        d = json.load(open(lf, encoding="utf-8"))
        if not any(s["label"] == "hotspot" for s in d["shapes"]):
            continue
        im = cv2.imdecode(np.fromfile(str(TR / "image" / (lf.stem + ".jpg")), np.uint8), cv2.IMREAD_COLOR)
        g = grp[lf.stem]
        for s in d["shapes"]:
            if len(s["points"]) < 3:
                continue
            f = feats(im, np.array(s["points"], np.float32))
            for k, v in f.items():
                data[(g, k)][s["label"]].append(v)
                data[("ALL", k)][s["label"]].append(v)
    for key in sorted(data):
        d = data[key]
        print(key, "n_hs", len(d["hotspot"]), "n_pan", len(d["solar_panel"]),
              f"mean hs {np.mean(d['hotspot']):.3f} pan {np.mean(d['solar_panel']):.3f}  AUC {auc(d['hotspot'], d['solar_panel']):.3f}")


if __name__ == "__main__":
    main()
