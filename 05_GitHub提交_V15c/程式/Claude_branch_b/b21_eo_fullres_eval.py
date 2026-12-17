"""EO: full-resolution vs half-resolution-round-trip probability maps, OOF (each frame predicted by the fold model
that did not see it). Variants: ref (refined base), half_m60 (= current export), full_m60, full_new.
python b21_eo_fullres_eval.py [step]"""
import csv
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

import b17_post as bp
from b9_refine import refine
from b9_tiou import TIoU
from b17_seg_train import ART, Net, frames, predict, read

ROOT = Path(__file__).resolve().parents[2]


def main():
    step = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    fr = frames("EO")
    base = pickle.load(open(ROOT / "程式/Gemini/artifacts_v1/oof_polygons_v1.pkl", "rb"))
    grp = {r["frame_id"]: r["group"] for r in csv.DictReader(open(ROOT / "資料/test/SolarDefectDataset_supplement/train_groups.csv", encoding="utf-8"))}
    nets = {}
    for f in range(4):
        n = Net(pretrained=False).cuda()
        n.load_state_dict(torch.load(ART / f"seg_EO_fold{f}.pt", map_location="cuda", weights_only=True))
        nets[f] = n.eval()
    acc = defaultdict(TIoU)
    tags = ("ref", "half_m60", "full_m60", "full_new", "full_m70")
    idx = list(range(len(fr)))[::step]
    for t, i in enumerate(idx):
        f = fr[i]
        im = read(f["img"])
        h, w = im.shape[:2]
        p = predict(nets[f["fold"]], im, 1.0).transpose(1, 2, 0)
        ph = cv2.resize(cv2.resize(p, (w // 2, h // 2), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
        b = base[f"train/EO/image/{f['img'].name}"]
        r = refine(im, b, grow=2, off=-0.5) if len(b) >= 30 else b
        nh = bp.instances(ph)
        nf = bp.instances(p)
        v = {"ref": r, "half_m60": bp.merge(r, nh, 0.6), "full_m60": bp.merge(r, nf, 0.6), "full_new": nf, "full_m70": bp.merge(r, nf, 0.7)}
        g = grp[f["img"].stem]
        gts = [q.tolist() for q in f["polys"]]
        for k, pr in v.items():
            acc[(k, "ALL")].add(gts, pr)
            acc[(k, g)].add(gts, pr)
        if t % 100 == 0:
            print(t, len(idx), " | ".join(f"{k} {acc[(k, 'ALL')].f1()[0]:.4f}" for k in tags), flush=True)
    for g in ["ALL"] + sorted({k[1] for k in acc} - {"ALL"}):
        print(f"{g:4s} n_gt={acc[('ref', g)].ng:5d}  " + " | ".join(f"{k} {acc[(k, g)].f1()[0]:.4f}" for k in tags), flush=True)


if __name__ == "__main__":
    main()
