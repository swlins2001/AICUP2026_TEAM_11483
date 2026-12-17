import sys, pickle, numpy as np, collections
sys.path.insert(0, r"D:\太陽能板\程式\Gemini")
import gemini_common as gc
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import average_precision_score

ds = gc.load_dataset_index()
pack = pickle.load(open(gc.ART_DIR / "features_IR_v1.pkl", "rb"))
oof_polys = pickle.load(open(gc.ART_DIR / "oof_polygons_v1.pkl", "rb"))
H = pickle.load(open(gc.CODE_DIR / "artifacts_v3" / "hotspot_feats_v3.pkl", "rb"))
F, y, grp = H["F_tr"], pack["y_anom"].astype(int), pack["row_groups"]
names = H["feat_names"]
by_key = {m["key"]: m for m in ds["train_frames"]}
keys, slices = pack["tr_keys"], pack["tr_slices"]
fold = np.array([gc.GROUP_TO_FOLD[g] for g in grp])

# precompute frame overlaps
pre = []
for k in keys:
    s, e = slices[k]
    m = by_key[k]
    gt = [gc.as_polygon(g["points"]) for g in m["evaluation_gt"] if g["label"] == "hotspot"]
    pp = [gc.as_polygon(p) for p in oof_polys[k]]
    if gt and pp:
        inter, iou, _, ag = gc.overlaps(pp, gt)
    else:
        inter = iou = np.zeros((len(pp), len(gt))); ag = np.array([g.area for g in gt])
    pre.append((m["group"], s, e, len(gt), inter, iou, ag))

def tiou(mask, groups=None):
    r = sc = 0.0; ng = npd = 0
    for g, s, e, n_g, inter, iou, ag in pre:
        if groups and g not in groups:
            continue
        sel = np.flatnonzero(mask[s:e]); ng += n_g; npd += len(sel)
        if n_g == 0 or len(sel) == 0:
            continue
        si, so = inter[sel], iou[sel]
        bp = si.argmax(0)
        r += sum(so[bp[j], j] * si[bp[j], j] / ag[j] for j in range(n_g))
        bg = si.argmax(1)
        sp = np.array([so[i, bg[i]] if si[i, bg[i]] > 0 else 0 for i in range(len(sel))])
        for j in range(n_g):
            ii = np.where(bg == j)[0]
            if len(ii) > 1:
                kk = ii[np.argmax(sp[ii])]; sp[[x for x in ii if x != kk]] = 0
        sc += sp.sum()
    R = r / max(ng, 1); P = sc / max(npd, 1)
    return (2 * R * P / (R + P) if R + P else 0), R, P, npd, ng

def cv_pred(Xm, model_fn, fold_arr):
    oof = np.zeros(len(y))
    for f in np.unique(fold_arr):
        tr, va = fold_arr != f, fold_arr == f
        mdl = model_fn(); mdl.fit(Xm[tr], y[tr]); oof[va] = mdl.predict_proba(Xm[va])[:, 1]
    return oof

def hgb():
    return HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_depth=4, min_samples_leaf=40, l2_regularization=3.0, class_weight="balanced")

def lr():
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer
    return make_pipeline(RobustScaler(), FunctionTransformer(lambda a: np.clip(a, -8, 8)), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))

use = [i for i, nme in enumerate(names) if nme not in ("log_n",)]
Xm = F[:, use]
logo = np.array([{"G01": 0, "G02": 1, "G03": 2, "G04": 3}.get(g, 4) for g in grp])
for nm, fn in (("hgb", hgb), ("lr", lr)):
    for fname, fa in (("3fold", fold), ("LOGO", logo)):
        o = cv_pred(Xm, fn, fa)
        print(nm, fname, "AP", round(average_precision_score(y, o), 4), {g: round(average_precision_score(y[grp == g], o[grp == g]), 3) for g in ("G01", "G02", "G03", "G04")})
        best = max(((tiou(o >= t)[0], t) for t in np.linspace(0.05, 0.98, 60)))
        print("   best global thr", round(best[1], 3), [round(v, 4) if isinstance(v, float) else v for v in tiou(o >= best[1])])
        # per-group at that thr
        print("   ", {g: round(tiou(o >= best[1], {g})[0], 3) for g in ("G01", "G02", "G03", "G04", "G10", "G11", "G07")})
        np.save(gc.CODE_DIR / "artifacts_v3" / f"oof_{nm}_{fname}.npy", o)
# v2 baseline
mr = pickle.load(open(gc.ART_DIR / "models_results_v1.pkl", "rb"))
print(type(mr), list(mr.keys())[:20] if isinstance(mr, dict) else "")
