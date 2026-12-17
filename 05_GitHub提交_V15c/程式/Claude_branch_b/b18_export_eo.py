"""Replace EO solar_panel polygons of a submission with segmentation-based module polygons (b17), merged module-wise:
a new polygon that agrees with an existing one (IoU >= THR) keeps the existing polygon, otherwise the new one is used;
existing panels without any new counterpart are dropped (same rule as validated on train OOF: EO 0.834 -> 0.875).
EO cracks and all IR objects are left untouched; new polygons overlapping a crack are not added.
Test probabilities = mean of the 4 fold models, passed through the same half-resolution round trip as the OOF maps.
python b18_export_eo.py <submission.json> [THR]"""
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

import b17_post as bp
from b17_seg_train import ART, Net, predict, read
from b9_tiou import to_poly

ROOT = Path(__file__).resolve().parents[2]
FULLRES = os.environ.get("FULLRES", "0") == "1"  # skip the half-resolution round trip (b21 OOF check)
KIT = ROOT / "資料/test/author-kit_1012"
TE = ROOT / "資料/test/9_30_test_set"


def main():
    src = Path(sys.argv[1])
    thr = float(sys.argv[2]) if len(sys.argv) > 2 else 0.6
    sub = json.load(open(src, encoding="utf-8"))
    nets = []
    for f in range(4):
        n = Net(pretrained=False).cuda()
        n.load_state_dict(torch.load(ART / f"seg_EO_fold{f}.pt", map_location="cuda"))
        nets.append(n.eval())
    c = Counter()
    keys = [k for k in sub if "/EO/" in k]
    for t, k in enumerate(keys):
        im = read(TE / k)
        h, w = im.shape[:2]
        p = np.mean([predict(n, im, 1.0) for n in nets], axis=0).transpose(1, 2, 0)
        if not FULLRES:
            p = cv2.resize(cv2.resize(p, (w // 2, h // 2), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
        objs = sub[k]
        cracks = [o for o in objs if o["label"] != "solar_panel"]
        old = [o["points"] for o in objs if o["label"] == "solar_panel"]
        new = bp.instances(p)
        merged = bp.merge(old, new, thr)
        cp = [to_poly(o["points"]) for o in cracks]
        keep = []
        for q in merged:
            qq = to_poly(q)
            if any(qq.intersects(x) and qq.intersection(x).area / qq.union(x).area > 0.3 for x in cp):
                c["dropped_on_crack"] += 1
                continue
            keep.append(q)
        olds = {json.dumps(q) for q in old}
        c["kept_old"] += sum(json.dumps(q) in olds for q in keep)
        c["new_poly"] += sum(json.dumps(q) not in olds for q in keep)
        c["old_panels"] += len(old)
        c["out_panels"] += len(keep)
        sub[k] = cracks + [{"label": "solar_panel", "points": [[float(x), float(y)] for x, y in q]} for q in keep]
        if t % 100 == 0:
            print(t, k, len(old), "->", len(keep), flush=True)
    print(dict(c))
    out = src.with_name(src.stem + ("_eofull" if FULLRES else "_eoseg") + f"{int(thr*100)}.json")
    for v in sub.values():  # short coordinates (the long-float file was refused by the upload page)
        for o in v:
            o["points"] = [[round(float(x), 2), round(float(y), 2)] for x, y in o["points"]]
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(sub, fh, ensure_ascii=False, allow_nan=False)
    print("->", out)
    r = subprocess.run([sys.executable, str(KIT / "make_submission.py"), "--check", str(out), "--test-images", str(KIT / "test_images.csv")],
                       capture_output=True, text=True, encoding="utf-8")
    print(r.stdout[-400:], r.stderr[-300:], "exit", r.returncode)


if __name__ == "__main__":
    main()
