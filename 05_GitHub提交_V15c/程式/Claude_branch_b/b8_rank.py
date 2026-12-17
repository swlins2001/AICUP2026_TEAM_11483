"""Composition of COLOR selections by the module-relative dot score (peak_abs - module median level)."""
import pickle
from collections import Counter
from pathlib import Path

ART = Path(__file__).resolve().parent / "artifacts_b"
rows = pickle.load(open(ART / "color_rows_sets.pkl", "rb"))
for T in [60, 70, 75, 80, 85, 90, 100]:
    for A in [0, 40, 50]:
        sel = [r for r in rows if r["dot_minus_level"] >= T and r["bcon"] >= A]
        c = Counter(r["set"] for r in sel)
        print(f"T={T:3d} A={A:2d} n={len(sel):4d}", dict(c))
