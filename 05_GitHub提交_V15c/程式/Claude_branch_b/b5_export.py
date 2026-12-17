"""Branch B v5 step 2: export submission.

Base = V4 submission (solar_panel / crack / MONO hotspots unchanged).
Change: on the 200 Ironbow COLOR IR frames, every module whose local hot-cell contrast >= THR is
relabelled solar_panel -> hotspot (same polygon, so no duplicate in the panel class).
Then runs the official format check.
"""
from __future__ import annotations

import argparse
import collections
import json
import pickle
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V4 = ROOT / "產出" / "gemini" / "summit_v4_logo_e88_c48_w68_20261125_095331_v4.json"
ART = Path(__file__).resolve().parent / "artifacts_b"
KIT = ROOT / "資料" / "test" / "author-kit_1012"
REASON_CELL = "推測可能因內部隱裂、電性異常或局部電阻增加，導致異常發熱產生。"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thr", type=float, default=50.0)
    ap.add_argument("--dedge", type=float, default=3.5)
    a = ap.parse_args()
    sub = json.load(open(V4, encoding="utf-8"))
    rows = pickle.load(open(ART / "color_blobs.pkl", "rb"))  # from b5_color_blobs.py
    flip = collections.defaultdict(set)
    for r in rows:
        if r["v4_label"] == "solar_panel" and r["contrast"] >= a.thr and r["dedge"] >= a.dedge:
            flip[r["key"]].add(r["idx"])
    n = 0
    for k, idxs in flip.items():
        objs = sub[k]
        hs = [objs[i] for i in sorted(idxs)]
        for o in hs:
            o["label"] = "hotspot"
            o["reason"] = REASON_CELL
            n += 1
        # keep panels first, hotspots after (order only matters for tie-breaks)
        sub[k] = [o for o in objs if o["label"] == "solar_panel"] + [o for o in objs if o["label"] != "solar_panel"]
    cnt = collections.Counter(o["label"] for v in sub.values() for o in v)
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S")
    out = ROOT / "產出" / "branch_b" / f"summit_v5_colorcell_t{int(a.thr)}_{stamp}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False, allow_nan=False)
    print("flipped", n, "counts", dict(cnt), "->", out)
    r = subprocess.run([sys.executable, str(KIT / "make_submission.py"), "--check", str(out),
                        "--test-images", str(KIT / "test_images.csv")], capture_output=True, text=True, encoding="utf-8")
    print(r.stdout[-1500:], r.stderr[-800:], "exit", r.returncode)


if __name__ == "__main__":
    main()
