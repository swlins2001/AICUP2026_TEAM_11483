"""Score-tier measurement files on top of V7_edge (object order == V7 json == pack_ir te_slices for IR frames).
  drop <regime> <lo> <hi> : hotspot -> solar_panel for modules of regime with V7 cons in [lo,hi)
  add  <regime> <lo> <hi> : solar_panel -> hotspot (COLOR reason = hotspot_internal, as V7 does)
regime: COLOR | MONO_W | MONO_C
python b13_build.py drop COLOR 0.35 0.40"""
import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Gemini"))
import gemini_common as gc  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "產出/branch_b"
KIT = ROOT / "資料/test/author-kit_1012"
BASE = OUT / "summit_v7_tarc_20261125_163942_v7_edge.json"
pack = pickle.load(open(ROOT / "程式/Gemini/artifacts_v1/features_IR_v1.pkl", "rb"))
fus = pickle.load(open(ROOT / "程式/Gemini/artifacts_v7/v7_fusion_results.pkl", "rb"))
col = pickle.load(open(ROOT / "程式/Gemini/artifacts_v4/v4_ir_data.pkl", "rb"))["col_te"]
n_p = np.expm1(np.maximum(pack["X_te"][:, 478], 0.0))
reg = np.where(col, "COLOR", np.where(n_p >= 28, "MONO_W", "MONO_C"))
cons, causes = fus["cons_te"], fus["te_cause_final"]

mode, R, lo, hi = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
sub = json.load(open(BASE, encoding="utf-8"))
n = 0
for k in pack["te_keys"]:
    s, e = pack["te_slices"][k]
    objs = sub[k]
    assert len(objs) == e - s, k
    for i, o in enumerate(objs):
        r = s + i
        if reg[r] != R or not (lo <= cons[r] < hi):
            continue
        if mode == "drop" and o["label"] == "hotspot":
            o["label"] = "solar_panel"
            o.pop("reason", None)
            n += 1
        elif mode == "add" and o["label"] == "solar_panel":
            o["label"] = "hotspot"
            o["reason"] = gc.REASONS["hotspot_internal" if R == "COLOR" else causes[r]]
            n += 1
tot = sum(o["label"] == "hotspot" for v in sub.values() for o in v)
out = OUT / f"TEST_v7e_{mode}-{R}-{lo:g}-{hi:g}.json"
json.dump(sub, open(out, "w", encoding="utf-8"), ensure_ascii=False, allow_nan=False)
print(f"{mode} {R} [{lo},{hi}): changed {n}; total hotspots {tot} -> {out.name}")
p = subprocess.run([sys.executable, str(KIT / "make_submission.py"), "--check", str(out), "--test-images", str(KIT / "test_images.csv")],
                   capture_output=True, text=True, encoding="utf-8")
print(p.stdout[-330:], p.stderr[-300:], "exit", p.returncode)
