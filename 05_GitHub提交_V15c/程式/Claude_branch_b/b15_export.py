"""Export a submission from self-training scores: base = V7_edge (MONO and EO untouched).
COLOR hotspot set = top-K COLOR modules by blended score  b = w*new + (1-w)*v7  (K defaults to V7's 1316 so that the
upload isolates the ranking change).  Also writes a visual audit of swapped modules (V7-only vs new-only).
python b15_export.py <selftrain.pkl> <w> [K]"""
import json
import pickle
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Gemini"))
import gemini_common as gc  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "產出/branch_b"
KIT = ROOT / "資料/test/author-kit_1012"
import os  # noqa: E402
ON_V8 = os.environ.get("BASE", "v7") == "v8"  # BASE=v8 -> start from V8_edge, its COLOR threshold 0.39, K=1081
BASE = OUT / ("summit_v8_ctx135_20261126_135425_v8_edge.json" if ON_V8 else "summit_v7_tarc_20261125_163942_v7_edge.json")
T_BASE = 0.39 if ON_V8 else 0.35
TE = ROOT / "資料/test/9_30_test_set"
pack = pickle.load(open(ROOT / "程式/Gemini/artifacts_v1/features_IR_v1.pkl", "rb"))
te_polys = pickle.load(open(ROOT / "程式/Gemini/artifacts_v1/test_polygons_v1.pkl", "rb"))
sts = [pickle.load(open(p, "rb")) for p in sys.argv[1].split(",")]  # several pkls -> mean of their scores
st = sts[0]
w = float(sys.argv[2])
K = int(sys.argv[3]) if len(sys.argv) > 3 else (1081 if ON_V8 else 1316)
col_idx, v7 = st["col_idx"], st["v7"]
new = np.mean([s["score"] for s in sts], axis=0)
b = w * new + (1 - w) * v7
sel = np.zeros(len(b), bool)
sel[np.argsort(-b)[:K]] = True
v7sel = v7 >= T_BASE
print(f"w={w} K={K}: kept from V7 {int((sel & v7sel).sum())}, dropped {int((~sel & v7sel).sum())}, added {int((sel & ~v7sel).sum())}")
row2 = {}
for k in pack["te_keys"]:
    s, e = pack["te_slices"][k]
    for i in range(e - s):
        row2[s + i] = (k, i)
sub = json.load(open(BASE, encoding="utf-8"))
REASON = gc.REASONS["hotspot_internal"]
for j, r in enumerate(col_idx):
    k, i = row2[int(r)]
    o = sub[k][i]
    if sel[j] and o["label"] != "hotspot":
        o["label"], o["reason"] = "hotspot", REASON
    elif not sel[j] and o["label"] == "hotspot":
        o["label"] = "solar_panel"
        o.pop("reason", None)
tag = f"selftrain_{'+'.join(Path(p).stem.replace('selftrain_', '') for p in sys.argv[1].split(','))}_w{w:g}_K{K}".replace(".", "p")
out = OUT / f"summit_v9_{tag}.json"
json.dump(sub, open(out, "w", encoding="utf-8"), ensure_ascii=False, allow_nan=False)
print("->", out.name, "hotspots", sum(o["label"] == "hotspot" for v in sub.values() for o in v))
p = subprocess.run([sys.executable, str(KIT / "make_submission.py"), "--check", str(out), "--test-images", str(KIT / "test_images.csv")],
                   capture_output=True, text=True, encoding="utf-8")
print(p.stdout[-330:], p.stderr[-300:], "exit", p.returncode)


def tiles(js, title):
    ims = []
    rng = np.random.RandomState(0)
    js = rng.permutation(js)[:30]
    for j in js:
        k, i = row2[int(col_idx[j])]
        im = cv2.imdecode(np.fromfile(str(TE / k), np.uint8), 1)
        pts = np.round(np.array(te_polys[k][i], np.float32)).astype(np.int32)
        H, W = im.shape[:2]
        x0, y0 = max(0, pts[:, 0].min() - 40), max(0, pts[:, 1].min() - 40)
        x1, y1 = min(W, pts[:, 0].max() + 41), min(H, pts[:, 1].max() + 41)
        v = im.copy()
        cv2.polylines(v, [pts], True, (0, 255, 0), 1)
        t = cv2.resize(v[y0:y1, x0:x1], (150, 150))
        cv2.putText(t, f"v7={v7[j]:.2f} n={new[j]:.2f}", (2, 12), 0, 0.36, (255, 255, 255), 1)
        ims.append(t)
    while len(ims) % 10:
        ims.append(np.zeros((150, 150, 3), np.uint8))
    g = np.vstack([np.hstack(ims[a:a + 10]) for a in range(0, len(ims), 10)])
    bar = np.zeros((24, g.shape[1], 3), np.uint8)
    cv2.putText(bar, title, (4, 17), 0, 0.55, (0, 255, 255), 1)
    return np.vstack([bar, g])


dropped = np.flatnonzero(~sel & v7sel)
added = np.flatnonzero(sel & ~v7sel)
if len(dropped) and len(added):
    a = tiles(dropped, f"DROPPED (V7 hotspot, now panel) n={len(dropped)}")
    c = tiles(added, f"ADDED (new hotspot) n={len(added)}")
    cv2.imencode(".jpg", np.vstack([a, c]), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(str(Path(__file__).parent / "artifacts_b" / f"audit_{tag}.jpg"))
    print("audit ->", f"artifacts_b/audit_{tag}.jpg")
