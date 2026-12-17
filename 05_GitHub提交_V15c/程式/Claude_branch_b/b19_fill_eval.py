"""'fill' merge: keep every existing polygon, add a new (segmentation) polygon only where no existing polygon covers it
(max fraction of the new polygon covered by any old polygon < COV). OOF evaluation per group.
python b19_fill_eval.py <EO|IR> [step]"""
import csv
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from shapely.strtree import STRtree

import b17_post as bp
from b9_refine import refine
from b9_tiou import TIoU, to_poly
from b17_seg_train import frames, read

ROOT = Path(__file__).resolve().parents[2]
ART = Path(__file__).resolve().parent / "artifacts_b"


def fill(old, new, cov=0.2):
    if not old:
        return list(new)
    O = [to_poly(p) for p in old]
    tree = STRtree(O)
    out = list(old)
    for p in new:
        q = to_poly(p)
        if q.area <= 0:
            continue
        c = max([q.intersection(O[i]).area / q.area for i in tree.query(q)] or [0.0])
        if c < cov:
            out.append(p)
    return out


def main():
    mod = sys.argv[1]
    step = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    fr = frames(mod)
    oofp = np.load(ART / f"seg_{mod}_oof.npy", mmap_mode="r")
    base = pickle.load(open(ROOT / "程式/Gemini/artifacts_v1/oof_polygons_v1.pkl", "rb"))
    grp = {r["frame_id"]: r["group"] for r in csv.DictReader(open(ROOT / "資料/test/SolarDefectDataset_supplement/train_groups.csv", encoding="utf-8"))}
    cfg = {"EO": (2, -0.5), "IR": (1, -0.5)}[mod]
    acc = defaultdict(TIoU)
    done = [i for i in range(len(fr)) if oofp[i].max() > 0][::step]
    KS = (20, 30, 45, 60, 80, 120)
    tags = ("ref", "m60") + tuple(f"k{k}" for k in KS) + tuple(f"a{a}" for a in (800, 1200, 1800, 2500))
    for i in done:
        f = fr[i]
        im = read(f["img"])
        h, w = im.shape[:2]
        prob = cv2.resize(oofp[i].astype(np.float32) / 255, (w, h), interpolation=cv2.INTER_LINEAR)
        b = base[f"train/{mod}/image/{f['img'].name}"]
        r = refine(im, b, grow=cfg[0], off=cfg[1]) if len(b) >= 30 else b
        n = bp.instances(prob)
        m60 = bp.merge(r, n, 0.6)
        v = {"ref": r, "m60": m60}
        for k in KS:  # gate by module count of the existing polygons
            v[f"k{k}"] = m60 if len(r) < k else r
        med = np.median([to_poly(p).area for p in r]) if r else 0
        for a in (800, 1200, 1800, 2500):  # gate by median existing module area
            v[f"a{a}"] = m60 if med >= a else r
        g = grp[f["img"].stem]
        gts = [p.tolist() for p in f["polys"]]
        for t, pr in v.items():
            acc[(t, "ALL")].add(gts, pr)
            acc[(t, g)].add(gts, pr)
    for g in ["ALL"] + sorted({k[1] for k in acc} - {"ALL"}):
        print(f"{g:4s} n_gt={acc[('ref', g)].ng:5d}  " + " | ".join(f"{t} {acc[(t, g)].f1()[0]:.4f}" for t in tags), flush=True)


if __name__ == "__main__":
    main()
