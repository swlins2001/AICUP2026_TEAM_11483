import collections
import pickle
from pathlib import Path

import numpy as np

ART = Path(__file__).resolve().parent / "artifacts_b"


def frames(rows):
    fr = collections.defaultdict(list)
    for r in rows:
        fr[r["key"]].append(r)
    return fr


tr = frames(pickle.load(open(ART / "mono_feats_train.pkl", "rb")))
te = frames(pickle.load(open(ART / "mono_feats_test.pkl", "rb")))
bins = [(0, 12), (12, 40), (40, 999)]
print("TRAIN")
for lo, hi in bins:
    pos, neg = [], []
    for k, ms in tr.items():
        if not lo <= len(ms) < hi:
            continue
        top = max(ms, key=lambda r: r["z_mx"])
        (pos if any(m["y"] for m in ms) else neg).append(top["z_mx"])
    q = lambda a: np.round(np.percentile(a, [10, 25, 50, 75, 90]), 1) if a else "-"
    print(f" n[{lo},{hi}) hs-frames {len(pos)} {q(pos)} | no-hs {len(neg)} {q(neg)}")
print("TEST")
for lo, hi in bins:
    a, v4 = [], []
    for k, ms in te.items():
        if not lo <= len(ms) < hi:
            continue
        top = max(ms, key=lambda r: r["z_mx"])
        a.append(top["z_mx"])
        v4.append(sum(m["v4_label"] == "hotspot" for m in ms))
    a = np.array(a)
    print(f" n[{lo},{hi}) frames {len(a)} topz q10..90 {np.round(np.percentile(a, [10, 25, 50, 75, 90]), 1)} "
          f"| >2:{(a > 2).sum()} >3:{(a > 3).sum()} >5:{(a > 5).sum()} | V4 hs {sum(v4)} in {sum(1 for x in v4 if x)} frames")
