"""Compare two submission JSONs object by object.

usage: python tools/compare_subs.py A.json B.json
Reports: identical? per-label counts, hotspot set differences (by image + rounded polygon),
and how many objects differ only by coordinate rounding (<0.01 px).
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path


def _key(o: dict) -> tuple:
    return tuple((round(float(x), 1), round(float(y), 1)) for x, y in o["points"])


def main(a_p: str, b_p: str) -> None:
    a = json.loads(Path(a_p).read_text(encoding="utf-8"))
    b = json.loads(Path(b_p).read_text(encoding="utf-8"))
    print(f"A={a_p}\nB={b_p}")
    ka, kb = set(a), set(b)
    print(f"images A={len(ka)} B={len(kb)} common={len(ka & kb)}")
    ca, cb = collections.Counter(), collections.Counter()
    hs_only_a, hs_only_b = [], []
    reason_diff = 0
    exact = True
    for k in sorted(ka & kb):
        oa, ob = a[k], b[k]
        for o in oa:
            ca[o["label"]] += 1
        for o in ob:
            cb[o["label"]] += 1
        if oa != ob:
            exact = False
        ha = {_key(o): o.get("reason") for o in oa if o["label"] == "hotspot"}
        hb = {_key(o): o.get("reason") for o in ob if o["label"] == "hotspot"}
        for p in ha.keys() - hb.keys():
            hs_only_a.append((k, p))
        for p in hb.keys() - ha.keys():
            hs_only_b.append((k, p))
        reason_diff += sum(1 for p in ha.keys() & hb.keys() if ha[p] != hb[p])
    print(f"byte-identical objects: {exact}")
    print(f"label counts A={dict(ca)}\nlabel counts B={dict(cb)}")
    print(f"hotspots only in A: {len(hs_only_a)} | only in B: {len(hs_only_b)} | same polygon, different reason: {reason_diff}")
    for name, lst in (("A-only", hs_only_a), ("B-only", hs_only_b)):
        per_img = collections.Counter(k for k, _ in lst)
        if per_img:
            print(f"  {name} top images: {per_img.most_common(8)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
