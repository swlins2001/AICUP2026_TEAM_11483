"""Instances from (fg, core, edge) probability maps + OOF evaluation against the current polygons.
instances(prob) : core > TC connected components = seeds; watershed on edge probability inside fg > TF; one quad each.
python b17_post.py <EO|IR> [step] [TF TC] -> official-rule TIoU (all GT modules, class-agnostic) per group:
  base = oof_polygons_v1 (current pipeline), ref = base + b9 edge refinement, new = segmentation instances"""
import csv
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from b9_refine import refine
from b9_tiou import TIoU, to_poly
from shapely.strtree import STRtree
from b17_seg_train import frames, read

ROOT = Path(__file__).resolve().parents[2]
ART = Path(__file__).resolve().parent / "artifacts_b"


def quad(m):
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    a = cv2.contourArea(c)
    if a < 20:
        return None
    h = cv2.convexHull(c)
    per = cv2.arcLength(h, True)
    for eps in (0.01, 0.02, 0.03, 0.045, 0.06):
        q = cv2.approxPolyDP(h, eps * per, True)
        if len(q) <= 4:
            break
    q = q.reshape(-1, 2).astype(np.float32)
    if len(q) != 4 or abs(cv2.contourArea(q)) < 0.8 * a:
        q = cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float32)
    # pixel-centre -> pixel-edge: push each vertex 0.5 px outward
    ctr = q.mean(0)
    d = q - ctr
    return q + d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-6) * 0.5


BG, FIT, MASKS, CORE_S = 0.1, "core", None, 0.62
import os
FG_REFINE, GROW, OFF = True, int(os.environ.get("GROW", 3)), float(os.environ.get("OFF", -0.5))


def contour(m):
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) < 20:
        return None
    q = cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2).astype(np.float32)
    if len(q) < 3:
        return None
    ctr = q.mean(0)
    d = q - ctr
    return q + d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-6) * 0.5


def instances(prob, tf=0.5, tc=0.5, min_rel=0.15):
    """prob: HxWx3 float (fg, core, edge) at original resolution -> list of 4-point polygons"""
    fg = prob[:, :, 0] >= tf
    core = ((prob[:, :, 1] >= tc) & fg).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(core, connectivity=4)
    if n <= 1:
        return []
    areas = st[1:, cv2.CC_STAT_AREA]
    keep = np.flatnonzero(areas >= max(15, min_rel * np.median(areas))) + 1
    if FIT == "core":
        # the core target is the module shrunk by CORE about its centre -> re-expand each core quad
        out = []
        for k in keep:
            q = quad((lab == k).astype(np.uint8))
            if q is None:
                continue
            c = q.mean(0)
            out.append((c + (q - c) / CORE_S).tolist())
        if FG_REFINE and out:
            # exact outline from the (very accurate) fg map; expanded cores only decide which module owns a pixel
            out = refine(np.where(fg, 255, 0).astype(np.uint8), out, grow=GROW, off=OFF)
        return out
    markers = np.zeros(lab.shape, np.int32)
    markers[prob[:, :, 0] < BG] = 1
    for j, k in enumerate(keep):
        markers[lab == k] = j + 2
    elev = np.round(np.clip(prob[:, :, 2] * 0.7 + (1 - prob[:, :, 0]) * 0.3, 0, 1) * 255).astype(np.uint8)
    ws = cv2.watershed(cv2.merge([elev, elev, elev]), markers)
    out = []
    for j in range(len(keep)):
        m = ((ws == j + 2) & fg).astype(np.uint8)
        if MASKS is not None:
            MASKS.append(m)
        q = quad(m) if FIT == "quad" else contour(m)
        if q is not None:
            out.append(q.tolist())
    return out


def main():
    mod = sys.argv[1]
    step = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    tf, tc = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else (0.5, 0.5)
    fr = frames(mod)
    oofp = np.load(ART / f"seg_{mod}_oof.npy", mmap_mode="r")
    base = pickle.load(open(ROOT / "程式/Gemini/artifacts_v1/oof_polygons_v1.pkl", "rb"))
    grp = {r["frame_id"]: r["group"] for r in csv.DictReader(open(ROOT / "資料/test/SolarDefectDataset_supplement/train_groups.csv", encoding="utf-8"))}
    cfg = {"EO": (2, -0.5), "IR": (1, -0.5)}[mod]
    acc = defaultdict(TIoU)
    done = [i for i in range(len(fr)) if oofp[i].max() > 0][::step]
    print(f"{len(done)} frames with OOF maps")
    for i in done:
        f = fr[i]
        im = read(f["img"])
        h, w = im.shape[:2]
        prob = cv2.resize(oofp[i].astype(np.float32) / 255, (w, h), interpolation=cv2.INTER_LINEAR)
        key = f"train/{mod}/image/{f['img'].name}"
        b = base[key]
        r = refine(im, b, grow=cfg[0], off=cfg[1]) if len(b) >= 30 else b
        n = instances(prob, tf, tc)
        g = grp[f["img"].stem]
        gts = [p.tolist() for p in f["polys"]]
        variants = {"base": b, "ref": r, "new": n, "m85": merge(r, n), "m70": merge(r, n, 0.7), "m60": merge(r, n, 0.6),
                    "m70eq": r if len(n) == len(b) else merge(r, n, 0.7)}
        for tag, pr in variants.items():
            acc[(tag, "ALL")].add(gts, pr)
            acc[(tag, g)].add(gts, pr)
    for g in ["ALL"] + sorted({k[1] for k in acc} - {"ALL"}):
        s = " | ".join(f"{t} {acc[(t, g)].f1()[0]:.4f}" for t in ("base", "ref", "new", "m85", "m70", "m60", "m70eq"))
        print(f"{g:4s} n_gt={acc[('base', g)].ng:5d}  {s}")


def merge(old, new, thr=0.85):
    """module-wise: where an old polygon agrees with a new one (IoU >= thr) keep the old one, else take the new one"""
    if not old or not new:
        return new or old
    O = [to_poly(p) for p in old]
    tree = STRtree(O)
    out = []
    for p in new:
        q = to_poly(p)
        best, bi = 0.0, None
        for i in tree.query(q):
            a = q.intersection(O[i]).area
            u = q.area + O[i].area - a
            if u > 0 and a / u > best:
                best, bi = a / u, i
        out.append(old[bi] if best >= thr else p)
    return out


if __name__ == "__main__":
    main()
