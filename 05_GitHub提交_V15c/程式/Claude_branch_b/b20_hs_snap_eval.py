"""Hotspot polygon snapping, OOF simulation on train IR.
For every GT hotspot module the 'detected' polygon is the existing (refined base) module polygon with the highest IoU to it
(= what the classifier would label hotspot). Variants replace that polygon by the segmentation instance that best matches it
(IoU >= T), optionally only in frames with < K existing modules. Official TIoU on the hotspot class (geometry part only).
python b20_hs_snap_eval.py"""
import csv
import json
import pickle
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

import b17_post as bp
from b9_refine import refine
from b9_tiou import TIoU, to_poly
from b17_seg_train import TR, frames, read

ROOT = Path(__file__).resolve().parents[2]
ART = Path(__file__).resolve().parent / "artifacts_b"


def best(q, cands):
    bi, bv = None, 0.0
    for i, c in enumerate(cands):
        if not q.intersects(c):
            continue
        a = q.intersection(c).area
        v = a / (q.area + c.area - a)
        if v > bv:
            bi, bv = i, v
    return bi, bv


def main():
    fr = frames("IR")
    oofp = np.load(ART / "seg_IR_oof.npy", mmap_mode="r")
    base = pickle.load(open(ROOT / "程式/Gemini/artifacts_v1/oof_polygons_v1.pkl", "rb"))
    grp = {r["frame_id"]: r["group"] for r in csv.DictReader(open(ROOT / "資料/test/SolarDefectDataset_supplement/train_groups.csv", encoding="utf-8"))}
    TS = (0.1, 0.2, 0.3, 0.4)
    acc = defaultdict(TIoU)
    nch = defaultdict(int)
    for i, f in enumerate(fr):
        d = json.load(open(TR / "IR/label" / (f["img"].stem + ".json"), encoding="utf-8"))
        hs = [s["points"] for s in d["shapes"] if s["label"] == "hotspot"]
        if not hs:
            continue
        im = read(f["img"])
        h, w = im.shape[:2]
        b = base[f"train/IR/image/{f['img'].name}"]
        r = refine(im, b, grow=1, off=-0.5) if len(b) >= 30 else b
        R = [to_poly(p) for p in r]
        prob = cv2.resize(oofp[i].astype(np.float32) / 255, (w, h), interpolation=cv2.INTER_LINEAR)
        n = bp.instances(prob)
        N = [to_poly(p) for p in n]
        g = grp[f["img"].stem]
        det = []
        for gt in hs:
            j, v = best(to_poly(gt), R)
            if j is not None and v >= 0.3:
                det.append(j)
        variants = {"ref": [r[j] for j in det]}
        for t in TS:
            for gate in ("all", "k45"):
                out = []
                for j in det:
                    k, v = best(R[j], N)
                    # merge-style (as for panels): keep the old polygon where it agrees (IoU >= 0.6), replace only
                    # a disagreeing one by its best instance if that still overlaps it with IoU >= t
                    use = k is not None and t <= v < 0.6 and (gate == "all" or len(r) < 45)
                    out.append(n[k] if use else r[j])
                    nch[(f"t{t}_{gate}")] += use
                variants[f"t{t}_{gate}"] = out
        for tag, pr in variants.items():
            acc[(tag, "ALL")].add(hs, pr)
            acc[(tag, g)].add(hs, pr)
    tags = ["ref"] + [f"t{t}_{gt}" for t in TS for gt in ("all", "k45")]
    print("changed:", dict(nch))
    for gname in ["ALL"] + sorted({k[1] for k in acc} - {"ALL"}):
        print(f"{gname:4s} n={acc[('ref', gname)].ng:4d} np={acc[('ref', gname)].np:4d} " +
              " | ".join(f"{t} {acc[(t, gname)].f1()[0]:.4f}" for t in tags), flush=True)


if __name__ == "__main__":
    main()
