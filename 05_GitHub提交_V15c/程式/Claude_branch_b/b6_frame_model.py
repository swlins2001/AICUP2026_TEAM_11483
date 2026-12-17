"""Branch B v6: MONO frame-level "has hotspot" model + argmax-module localisation.

Candidate per frame = module with max z_mx (top1) and the runner-up (top2, for 2-hotspot string frames).
Label = candidate module is a GT hotspot.  Features are frame-relative (no absolute site cues except n_mod).
LightGBM, Leave-One-Group-Out CV on train groups; reports precision/recall of selected candidates vs all GT
hotspots.  Writes artifacts_b/mono_cands_test.pkl with test candidate probabilities.
"""
import collections
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np

ART = Path(__file__).resolve().parent / "artifacts_b"
F = ["z_mx", "z_med", "z_p90", "hot_frac", "mx_minus_p90", "area_rel", "n_mod", "mad_mx", "gap12", "gap23", "cand_rank", "log_nmod"]


def build(rows, train):
    fr = collections.defaultdict(list)
    for r in rows:
        fr[r["key"]].append(r)
    out = []
    for k, ms in fr.items():
        ms = sorted(ms, key=lambda r: -r["z_mx"])
        z = [m["z_mx"] for m in ms] + [0, 0, 0]
        for ci in range(min(2, len(ms))):
            m = dict(ms[ci])
            m["gap12"] = z[0] - z[1]
            m["gap23"] = z[1] - z[2]
            m["cand_rank"] = ci
            m["log_nmod"] = np.log1p(m["n_mod"])
            if train:
                m["n_hs_frame"] = sum(x["y"] for x in ms)
            out.append(m)
    return out


def main():
    tr = build(pickle.load(open(ART / "mono_feats_train.pkl", "rb")), True)
    te = build(pickle.load(open(ART / "mono_feats_test.pkl", "rb")), False)
    X = np.array([[c[f] for f in F] for c in tr], np.float32)
    y = np.array([c["y"] for c in tr])
    g = np.array([c["group"] for c in tr])
    n_gt = sum(1 for r in pickle.load(open(ART / "mono_feats_train.pkl", "rb")) if r["y"])
    params = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=10,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
    oof = np.zeros(len(y))
    for gg in np.unique(g):
        te_m = g == gg
        mdl = lgb.LGBMClassifier(**params).fit(X[~te_m], y[~te_m])
        oof[te_m] = mdl.predict_proba(X[te_m])[:, 1]
    print("LOGO candidates", len(y), "pos", y.sum(), "of GT", n_gt)
    for t in [0.3, 0.4, 0.5, 0.6, 0.7]:
        sel = oof >= t
        tp = (sel & (y == 1)).sum()
        P, R = tp / max(sel.sum(), 1), tp / n_gt
        print(f"t={t}: preds {sel.sum()} tp {tp} P={P:.3f} R={R:.3f} F1~{2*P*R/max(P+R,1e-9):.3f}")
        for gg in np.unique(g):
            m = g == gg
            print(f"    {gg}: preds {int(sel[m].sum())} tp {int((sel & (y == 1))[m].sum())} gt {int(y[m].sum())}", end="")
        print()
    mdl = lgb.LGBMClassifier(**params).fit(X, y)
    Xt = np.array([[c[f] for f in F] for c in te], np.float32)
    pt = mdl.predict_proba(Xt)[:, 1]
    for c, p in zip(te, pt):
        c["p"] = float(p)
    pickle.dump(te, open(ART / "mono_cands_test.pkl", "wb"))
    v4hs = np.array([c["v4_label"] == "hotspot" for c in te])
    for t in [0.3, 0.4, 0.5, 0.6, 0.7]:
        print(f"test t={t}: preds {(pt >= t).sum()} (of which already V4 hotspot {(v4hs & (pt >= t)).sum()})")
    print("V4 mono hotspots that are top-2 candidates:", v4hs.sum())


if __name__ == "__main__":
    main()
