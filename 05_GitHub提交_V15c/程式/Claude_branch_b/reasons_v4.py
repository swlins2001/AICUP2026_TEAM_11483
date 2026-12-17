import collections
import json
import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
d = json.load(open(ROOT / "產出/gemini/summit_v4_logo_e88_c48_w68_20261125_095331_v4.json", encoding="utf-8"))
col = set(pickle.load(open(Path(__file__).parent / "artifacts_b/color_scores.pkl", "rb"))["color"])
c, m = collections.Counter(), collections.Counter()
for k, v in d.items():
    for o in v:
        if o["label"] != "solar_panel":
            (c if k in col else m)[(o["label"], o["reason"])] += 1
print("COLOR", c)
print("OTHER", m)
