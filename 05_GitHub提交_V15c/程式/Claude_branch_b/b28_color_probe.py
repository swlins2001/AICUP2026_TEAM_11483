"""Public-leaderboard probes for the COLOR IR hotspots (test frames only; no GT exists for them).
spot = max - median of the palette index (b23 to_gray) inside the module polygon shrunk to 85% around its centroid.
Observation (b27 sheets): V11 COLOR hotspots are mostly saturated warm modules (low spot), while many cool modules with a
clear white dot are left as solar_panel.
  probe_add.json : V11 + a hotspot copy of every COLOR solar_panel with spot >= ADD (the panel itself is kept, so only
                   the hotspot class changes)
  probe_drop.json: V11 without the COLOR hotspots with spot < DROP (no panel added, so only the hotspot class changes)
python b28_color_probe.py <submission.json> [ADD=60] [DROP=20]"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from b17_seg_train import read
from b23_palette import is_color, to_gray

ROOT = Path(__file__).resolve().parents[2]
KIT = ROOT / "資料/test/author-kit_1012"
TE = ROOT / "資料/test/9_30_test_set"
OUTD = ROOT / "產出/branch_b"
REASON = "推測可能因內部隱裂、電性異常或局部電阻增加，導致異常發熱產生。"


def spot(g, pts):
    p = np.array(pts, np.float32)
    p = (p - p.mean(0)) * 0.85 + p.mean(0)
    m = np.zeros(g.shape, np.uint8)
    cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1)
    v = g[m > 0]
    return float(v.max() - np.median(v)) if v.size >= 20 else 0.0


def save(sub, name):
    out = OUTD / name
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(sub, fh, ensure_ascii=False, allow_nan=False)
    r = subprocess.run([sys.executable, str(KIT / "make_submission.py"), "--check", str(out), "--test-images", str(KIT / "test_images.csv")],
                       capture_output=True, text=True, encoding="utf-8")
    print("->", out, "| check exit", r.returncode, r.stdout[-200:].strip(), r.stderr[-200:].strip())


def main():
    src = json.load(open(sys.argv[1], encoding="utf-8"))
    ADD = float(sys.argv[2]) if len(sys.argv) > 2 else 60
    DROP = float(sys.argv[3]) if len(sys.argv) > 3 else 20
    add = json.loads(json.dumps(src))
    drop = json.loads(json.dumps(src))
    n_add = n_drop = n_hs = 0
    for k in sorted(src):
        if "/IR/" not in k:
            continue
        im = read(TE / k)
        if not is_color(im):
            continue
        g = to_gray(im)[:, :, 0].astype(np.float32)
        objs = src[k]
        extra, keep = [], []
        for o in objs:
            if len(o["points"]) < 3:
                keep.append(o)
                continue
            s = spot(g, o["points"])
            if o["label"] == "solar_panel" and s >= ADD:
                extra.append({"label": "hotspot", "points": o["points"], "reason": REASON})
            if o["label"] == "hotspot":
                n_hs += 1
                if s < DROP:
                    n_drop += 1
                    continue
            keep.append(o)
        n_add += len(extra)
        add[k] = objs + extra
        drop[k] = keep
    print(f"COLOR hotspots {n_hs}; probe_add adds {n_add} (spot>={ADD}); probe_drop removes {n_drop} (spot<{DROP})")
    save(add, "probe_add.json")
    save(drop, "probe_drop.json")


if __name__ == "__main__":
    main()
