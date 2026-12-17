"""Visual review of the test COLOR IR frames: draw the submission's hotspot (red) and solar_panel (thin green) polygons,
write 3x3 contact sheets to artifacts_b/color_review/sheet_XX.jpg, plus per-frame stats (palette index of each module,
from b23 to_gray) to artifacts_b/color_review/stats.csv.
python b27_color_review.py <submission.json>"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from b17_seg_train import read
from b23_palette import is_color, to_gray

ROOT = Path(__file__).resolve().parents[2]
TE = ROOT / "資料/test/9_30_test_set"
OUT = Path(__file__).resolve().parent / "artifacts_b/color_review"


def mod_val(g, poly):
    m = np.zeros(g.shape, np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(poly)).astype(np.int32)], 1)
    v = g[m > 0]
    return (float(np.median(v)), float(np.percentile(v, 95))) if v.size else (0.0, 0.0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sub = json.load(open(sys.argv[1], encoding="utf-8"))
    tiles, rows = [], []
    for k in sorted(sub):
        if "/IR/" not in k:
            continue
        im = read(TE / k)
        if not is_color(im):
            continue
        g = to_gray(im)[:, :, 0]
        fg = g[g > 0]
        med = float(np.median(fg)) if fg.size else 0.0
        v = im.copy()
        nh = npn = 0
        hv, pv = [], []
        for o in sub[k]:
            if len(o["points"]) < 3:
                continue
            p = np.round(np.array(o["points"])).astype(np.int32)
            mv = mod_val(g, o["points"])
            if o["label"] == "hotspot":
                nh += 1
                hv.append(mv[1])
                cv2.polylines(v, [p], True, (255, 255, 0), 2)
            elif o["label"] == "solar_panel":
                npn += 1
                pv.append(mv[1])
                cv2.polylines(v, [p], True, (0, 255, 0), 1)
        fid = Path(k).stem
        cv2.putText(v, f"{fid} hs{nh} pn{npn}", (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        h, w = v.shape[:2]
        s = 600 / w
        tiles.append(cv2.resize(v, (600, int(h * s))))
        rows.append({"frame": fid, "n_hs": nh, "n_pan": npn, "frame_med": round(med, 1),
                     "hs_p95_med": round(float(np.median(hv)), 1) if hv else "",
                     "pan_p95_med": round(float(np.median(pv)), 1) if pv else "",
                     "pan_p95_max": round(float(np.max(pv)), 1) if pv else ""})
    th = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=0) for t in tiles]
    for s in range(0, len(tiles), 9):
        chunk = tiles[s:s + 9] + [np.zeros_like(tiles[0])] * (9 - len(tiles[s:s + 9]))
        sheet = np.vstack([np.hstack(chunk[r * 3:r * 3 + 3]) for r in range(3)])
        cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(str(OUT / f"sheet_{s // 9 + 1:02d}.jpg"))
    with open(OUT / "stats.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "colour frames,", (len(rows) + 8) // 9, "sheets")


if __name__ == "__main__":
    main()
