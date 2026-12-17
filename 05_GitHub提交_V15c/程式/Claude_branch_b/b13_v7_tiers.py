"""Inspect V7 (Gemini line): align fused scores (v7_fusion_results.pkl cons_te / test_mask) with the V7 json,
print hotspot counts per regime and per score tier."""
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
V7 = ROOT / "產出/branch_b/summit_v7_tarc_20261125_163942_v7.json"
pack = pickle.load(open(ROOT / "程式/Gemini/artifacts_v1/features_IR_v1.pkl", "rb"))
fus = pickle.load(open(ROOT / "程式/Gemini/artifacts_v7/v7_fusion_results.pkl", "rb"))
col = pickle.load(open(ROOT / "程式/Gemini/artifacts_v4/v4_ir_data.pkl", "rb"))["col_te"]
n_p = np.expm1(np.maximum(pack["X_te"][:, 478], 0.0))
print({k: v for k, v in fus.items() if k in ("best_t_col", "tw_mono", "tc_cons", "alpha_cons", "out_json")})
sub = json.load(open(V7, encoding="utf-8"))
cons, mask = fus["cons_te"], fus["test_mask"]
bad = 0
for k in pack["te_keys"]:
    s, e = pack["te_slices"][k]
    lab = [o["label"] == "hotspot" for o in sub[k]]
    if len(lab) != e - s or any(a != bool(b) for a, b in zip(lab, mask[s:e])):
        bad += 1
print("frames misaligned with fusion mask:", bad, "| json hotspots", sum(o["label"] == "hotspot" for v in sub.values() for o in v), "mask", int(mask.sum()))
print("labels:", Counter(o["label"] for v in sub.values() for o in v))
reg = np.where(col, "COLOR", np.where(n_p >= 28, "MONO_W", "MONO_C"))
for r in ("COLOR", "MONO_W", "MONO_C"):
    m = reg == r
    print(r, "hotspots", int((mask & m).sum()), "modules", int(m.sum()))
    edges = {"COLOR": [0.25, 0.30, 0.325, 0.35, 0.375, 0.40, 0.45, 0.5, 0.6, 0.8, 1.01],
             "MONO_W": [0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 1.01], "MONO_C": [0.35, 0.4, 0.46, 0.5, 0.6, 0.8, 1.01]}[r]
    for a, b in zip(edges[:-1], edges[1:]):
        t = m & (cons >= a) & (cons < b)
        print(f"   [{a:.3f},{b:.3f}) n={int(t.sum()):5d}  of which hotspot={int((t & mask).sum())}")
