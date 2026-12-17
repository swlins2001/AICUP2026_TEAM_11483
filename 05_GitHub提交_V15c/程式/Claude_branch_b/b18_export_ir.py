"""IR counterpart of b18_export_eo.py: replace IR solar_panel polygons with segmentation-based module polygons (b17 IR models),
merged module-wise with the existing ones (keep old polygon where IoU >= THR, else take the new one).
IR hotspots (and anything that is not solar_panel) are left untouched; new panels overlapping a hotspot (IoU > 0.3) are not added.
EO objects are left untouched. Test probabilities = mean of the 4 fold models at up=2 (same as the full-resolution IR OOF maps).
Frames whose existing panel count is >= K keep their polygons unchanged (OOF: ref 0.9337 -> k45 0.9388).
python b18_export_ir.py <submission.json> [THR=0.6] [GROW=2] [K=45]"""
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import b17_post as bp
from b17_seg_train import ART, Net, predict, read
from b9_tiou import to_poly

ROOT = Path(__file__).resolve().parents[2]
KIT = ROOT / "資料/test/author-kit_1012"
TE = ROOT / "資料/test/9_30_test_set"


def main():
    src = Path(sys.argv[1])
    thr = float(sys.argv[2]) if len(sys.argv) > 2 else 0.6
    bp.GROW = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    K = int(sys.argv[4]) if len(sys.argv) > 4 else 45
    sub = json.load(open(src, encoding="utf-8"))
    nets = []
    for f in range(4):
        n = Net(pretrained=False).cuda()
        n.load_state_dict(torch.load(ART / f"seg_IR_fold{f}.pt", map_location="cuda"))
        nets.append(n.eval())
    c = Counter()
    keys = [k for k in sub if "/IR/" in k]
    for t, k in enumerate(keys):
        im = read(TE / k)
        p = np.mean([predict(n, im, 2.0) for n in nets], axis=0).transpose(1, 2, 0)
        objs = sub[k]
        others = [o for o in objs if o["label"] != "solar_panel"]
        old = [o["points"] for o in objs if o["label"] == "solar_panel"]
        if len(old) >= K:  # dense small-module frames (G02/G12-like): the existing polygons are better (OOF k45 gate)
            c["gated_frames"] += 1
            continue
        new = bp.instances(p)
        merged = bp.merge(old, new, thr)
        hp = [to_poly(o["points"]) for o in others]
        keep = []
        for q in merged:
            qq = to_poly(q)
            if any(qq.intersects(x) and qq.intersection(x).area / qq.union(x).area > 0.3 for x in hp):
                c["dropped_on_hotspot"] += 1
                continue
            keep.append(q)
        olds = {json.dumps(q) for q in old}
        c["kept_old"] += sum(json.dumps(q) in olds for q in keep)
        c["new_poly"] += sum(json.dumps(q) not in olds for q in keep)
        c["old_panels"] += len(old)
        c["out_panels"] += len(keep)
        sub[k] = others + [{"label": "solar_panel", "points": [[round(float(x), 2), round(float(y), 2)] for x, y in q]} for q in keep]
        if t % 100 == 0:
            print(t, k, len(old), "->", len(keep), flush=True)
    print(dict(c))
    out = src.with_name(src.stem + f"_irseg{int(thr*100)}.json")
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(sub, fh, ensure_ascii=False, allow_nan=False)
    print("->", out)
    r = subprocess.run([sys.executable, str(KIT / "make_submission.py"), "--check", str(out), "--test-images", str(KIT / "test_images.csv")],
                       capture_output=True, text=True, encoding="utf-8")
    print(r.stdout[-400:], r.stderr[-300:], "exit", r.returncode)


if __name__ == "__main__":
    main()
