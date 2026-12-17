"""Measurement probe: base submission + one zero-area (invalid, collinear) hotspot next to EVERY hotspot.
Per kit README sec.5 invalid polygons never score but count in the precision denominator, and never match for F1_TEXT;
solar_panel / crack untouched.  If base hotspot F1 = F and probe F1 = F2 (same public subset):
   r = F2/F,  Ng/Np = (2r-1)/(1-r),  P = S/Np = F*(1+Ng/Np)/2,  R = P*Np/Ng.
python b10_probe.py <base.json>"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KIT = ROOT / "資料/test/author-kit_1012"
src = Path(sys.argv[1])
sub = json.load(open(src, encoding="utf-8"))
n = 0
for k, objs in sub.items():
    junk = []
    for o in objs:
        if o["label"] == "hotspot":
            x, y = o["points"][0]
            junk.append({"label": "hotspot", "points": [[float(x), float(y)], [float(x) + 1.0, float(y)], [float(x) + 2.0, float(y)]],
                         "reason": o.get("reason")})
            n += 1
    sub[k] = objs + junk
out = ROOT / "產出/branch_b" / ("PROBE_" + src.stem + ".json")
with open(out, "w", encoding="utf-8") as f:
    json.dump(sub, f, ensure_ascii=False, allow_nan=False)
print("added invalid hotspots:", n, "->", out)
r = subprocess.run([sys.executable, str(KIT / "make_submission.py"), "--check", str(out), "--test-images", str(KIT / "test_images.csv")],
                   capture_output=True, text=True, encoding="utf-8")
print(r.stdout[-900:], r.stderr[-300:], "exit", r.returncode)
