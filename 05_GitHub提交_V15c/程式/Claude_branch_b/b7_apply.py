"""Branch B v6: apply merged-polygon splitting to a submission (default: v5 t50).
solar_panel / hotspot polygons with area > RATIO x (frame 75th-pct object area) are split by b7_split.
For a split hotspot, the hottest piece (highest 99th-pct brightness) stays hotspot, the rest become solar_panel.
Cracks are left untouched.  Writes 產出/branch_b/summit_v6_split_*.json, runs the official check, and saves a
list of split cases to artifacts_b/split_log.pkl for auditing."""
import argparse
import collections
import glob
import json
import pickle
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np

from b7_split import as_poly, split_polygon

ROOT = Path(__file__).resolve().parents[2]
ART = Path(__file__).resolve().parent / "artifacts_b"
KIT = ROOT / "資料/test/author-kit_1012"


def hot_level(img, q):
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(np.array(q)).astype(np.int32)], 1)
    v = img.max(2)[m > 0] if img.ndim == 3 else img[m > 0]
    return float(np.percentile(v, 99)) if v.size else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=None)
    ap.add_argument("--ratio", type=float, default=1.7)
    a = ap.parse_args()
    base = Path(a.base) if a.base else sorted(glob.glob(str(ROOT / "產出/branch_b/summit_v5_colorcell_t50_*.json")))[-1]
    sub = json.load(open(base, encoding="utf-8"))
    log, cnt = [], collections.Counter()
    for k, objs in sub.items():
        if len(objs) < 3:
            continue
        areas = np.array([abs(cv2.contourArea(as_poly(o["points"]))) for o in objs])
        ref = float(np.percentile(areas, 75))
        big = [j for j, o in enumerate(objs) if o["label"] in ("solar_panel", "hotspot") and areas[j] > a.ratio * ref]
        if not big:
            continue
        img = cv2.imdecode(np.fromfile(str(ROOT / "資料/test/9_30_test_set" / k), np.uint8), 1)
        new = []
        for j, o in enumerate(objs):
            if j not in big:
                new.append(o)
                continue
            pieces = split_polygon(img, o["points"], ref)
            if not pieces:
                new.append(o)
                cnt[(o["label"], "kept")] += 1
                continue
            cnt[(o["label"], "split")] += 1
            cnt[(o["label"], "pieces")] += len(pieces)
            if o["label"] == "hotspot":
                hot = int(np.argmax([hot_level(img, q) for q in pieces]))
                for i, q in enumerate(pieces):
                    new.append({"label": "hotspot", "points": q, "reason": o["reason"]} if i == hot else {"label": "solar_panel", "points": q})
            else:
                for q in pieces:
                    new.append({"label": "solar_panel", "points": q})
            log.append((k, o["label"], o["points"], pieces))
        # panels first then anomalies (same convention as v5)
        sub[k] = [o for o in new if o["label"] == "solar_panel"] + [o for o in new if o["label"] != "solar_panel"]
    pickle.dump(log, open(ART / "split_log.pkl", "wb"))
    tot = collections.Counter(o["label"] for v in sub.values() for o in v)
    if max(len(v) for v in sub.values()) > 500:
        raise SystemExit("per-image object limit exceeded")
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S")
    out = ROOT / "產出/branch_b" / f"summit_v6_split_{stamp}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False, allow_nan=False)
    print("base", Path(base).name)
    print(dict(cnt))
    print("totals", dict(tot), "->", out)
    r = subprocess.run([sys.executable, str(KIT / "make_submission.py"), "--check", str(out), "--test-images", str(KIT / "test_images.csv")],
                       capture_output=True, text=True, encoding="utf-8")
    print(r.stdout[-800:], r.stderr[-400:], "exit", r.returncode)


if __name__ == "__main__":
    main()
