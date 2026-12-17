"""Apply black-mask edge refinement (b9_refine) to a submission: only frames with >= MINN objects (wide field),
EO: grow=2 off=-0.5, IR: grow=1 off=-0.5 (chosen on train OOF, validated on two disjoint frame samples).
Labels / reasons / order preserved.  Writes <name>_edge.json next to the input and runs the official check."""
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from b9_refine import refine

ROOT = Path(__file__).resolve().parents[2]
KIT = ROOT / "資料/test/author-kit_1012"
MINN = 30
CFG = {"EO": (2, -0.5), "IR": (1, -0.5)}


def main(src):
    src = Path(src)
    sub = json.load(open(src, encoding="utf-8"))
    c = Counter()
    for k, objs in sub.items():
        if len(objs) < MINN:
            continue
        mod = k.split("/")[1]
        img = cv2.imdecode(np.fromfile(str(ROOT / "資料/test/9_30_test_set" / k), np.uint8), 1)
        grow, off = CFG[mod]
        new = refine(img, [o["points"] for o in objs], grow=grow, off=off)
        for o, q in zip(objs, new):
            if KEEP_CRACK and o["label"] == "crack":
                c[(mod, "crack", "kept(--keep-crack)")] += 1
                continue
            if q is not o["points"]:
                o["points"] = [[float(x), float(y)] for x, y in q]
                c[(mod, o["label"], "refined")] += 1
            else:
                c[(mod, o["label"], "kept")] += 1
    out = src.with_name(src.stem + "_edge.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False, allow_nan=False)
    print(dict(c))
    print("->", out)
    r = subprocess.run([sys.executable, str(KIT / "make_submission.py"), "--check", str(out), "--test-images", str(KIT / "test_images.csv")],
                       capture_output=True, text=True, encoding="utf-8")
    print(r.stdout[-700:], r.stderr[-300:], "exit", r.returncode)


KEEP_CRACK = "--keep-crack" in sys.argv  # LB 11/26: refining cracks cost crack 0.8915 -> 0.8794

if __name__ == "__main__":
    main(sys.argv[1])
