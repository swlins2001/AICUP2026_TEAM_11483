"""Branch B V6 export.
Base = V4.  COLOR IR frames: hotspot = V4 hotspots (set a) + modules also flagged by V1 and by the v5 detector (set b)
+ modules whose hot dot stands out from the module's OWN median heat (peak_abs - level >= T) with annulus contrast >= A.
Everything else on COLOR frames stays solar_panel.  MONO / EO unchanged.  Then merged-polygon splitting (b7_apply).
Rationale (public-LB set fit, see b8_fit.py): v5's new picks had TIoU quality ~0.16 vs 0.4-0.6 for a/b; the good sets
are dots that are much brighter than their (darker) module, which peak-level captures."""
import argparse
import json
import pickle
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ART = Path(__file__).resolve().parent / "artifacts_b"
V4 = ROOT / "產出/gemini/summit_v4_logo_e88_c48_w68_20261125_095331_v4.json"
REASON_CELL = "推測可能因內部隱裂、電性異常或局部電阻增加，導致異常發熱產生。"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=float, default=80)
    ap.add_argument("--A", type=float, default=40)
    a = ap.parse_args()
    sub = json.load(open(V4, encoding="utf-8"))
    rows = pickle.load(open(ART / "color_rows_sets.pkl", "rb"))
    c = Counter()
    for r in rows:
        o = sub[r["key"]][r["idx"]]
        if o["label"] == "hotspot":
            c["a_kept"] += 1
            continue
        add = r["set"] == "b" or (r["dot_minus_level"] >= a.T and r["bcon"] >= a.A)
        if add:
            o["label"], o["reason"] = "hotspot", REASON_CELL
            c["added_" + r["set"]] += 1
    for k in sub:
        sub[k] = [o for o in sub[k] if o["label"] == "solar_panel"] + [o for o in sub[k] if o["label"] != "solar_panel"]
    tmp = ART / f"v6_pre_split_T{int(a.T)}_A{int(a.A)}.json"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False, allow_nan=False)
    print(dict(c), "hotspots", sum(o["label"] == "hotspot" for v in sub.values() for o in v))
    subprocess.run([sys.executable, str(Path(__file__).parent / "b7_apply.py"), "--base", str(tmp)], check=True,
                   cwd=str(Path(__file__).parent))


if __name__ == "__main__":
    main()
