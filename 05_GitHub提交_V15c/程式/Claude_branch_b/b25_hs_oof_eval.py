"""OOF evaluation of the full-frame hotspot model (b24): per GT module score -> AUC and detection F1
(count-based: TP/FP/FN on GT modules, geometry perfect) per group, at one global threshold chosen on all groups
and at each group's own best threshold. Gemini V1 train OOF hotspot TIoU-F1 for reference: ALL 0.876, G01 0.805,
G02 0.843, G03 0.905, G04 0.982 (includes its polygon IoU ~0.95).
python b25_hs_oof_eval.py"""
import pickle
from pathlib import Path

import numpy as np

from b22_seam_probe import auc

ART = Path(__file__).resolve().parent / "artifacts_b"


def f1_at(y, s, t):
    p = s >= t
    tp = (p & y).sum()
    return 2 * tp / max(p.sum() + y.sum(), 1)


def main():
    R = pickle.load(open(ART / "hs_oof.pkl", "rb"))
    for key in ("mean", "p90", "max"):
        y = np.array([r["hs"] for r in R])
        s = np.array([r[key] for r in R])
        ts = np.linspace(0.05, 0.95, 91)
        best_t = ts[np.argmax([f1_at(y, s, t) for t in ts])]
        print(f"== {key}: global thr {best_t:.2f}  ALL AUC {auc(s[y], s[~y]):.4f} F1 {f1_at(y, s, best_t):.4f}")
        for g in sorted({r["group"] for r in R}):
            sel = np.array([r["group"] == g for r in R])
            yy, ss = y[sel], s[sel]
            if yy.sum() == 0:
                fp = (ss >= best_t).sum()
                if fp:
                    print(f"   {g} no GT hotspots, false alarms at global thr: {fp} / {sel.sum()} modules")
                continue
            bt = max(f1_at(yy, ss, t) for t in ts)
            print(f"   {g} n_hs {yy.sum():4d} n_mod {sel.sum():6d} AUC {auc(ss[yy], ss[~yy]):.4f}  F1@global {f1_at(yy, ss, best_t):.4f}  F1@own-best {bt:.4f}")


if __name__ == "__main__":
    main()
