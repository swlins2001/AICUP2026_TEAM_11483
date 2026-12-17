"""Score COLOR students on the label-neutral train proxy (v18_proxy_build.py) and apply the V18-A gate.

Every student was trained only on TEST COLOR crops with pseudo-labels, so the rendered train modules are unseen data
with real labels. Score = mean over the 4 fold models, 4-way flip TTA, same preprocessing as the trainer.
(v8ctx_cnx needs the v8 ctx135 tensor format and is not scored here.)
Gate (fixed before looking at results):
  OLD = V15c nominal weights over the scorable old members (ctx_cnx .35, ctx_swin .25, tarc_cnx .20, renormalised)
  NEW = 0.5 * OLD + 0.5 * mean(new members)        (= how the fuse would add them to r2_blend)
  PASS if AP_ALL(NEW) >= AP_ALL(OLD) + 0.005 and no hotspot group (G01-G04) loses more than 0.01 AP.
python v18_proxy_score.py"""
import pickle
import sys
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc

HERE = Path(__file__).resolve().parent
G5 = HERE.parents[1] / "05_GitHub提交_V15c"
GEM = G5 / "程式" / "Gemini"
ART = HERE / "artifacts_v18"
sys.stdout.reconfigure(encoding="utf-8")
OLD = {  # name: (arch, input, size_hw, checkpoint folder, nominal weight)
    "ctx_cnx": ("convnext_tiny.in12k_ft_in1k", "ctx", (224, 160), GEM / "artifacts_v15", 0.35),
    "ctx_swin": ("swin_tiny_patch4_window7_224.ms_in1k", "ctx", (224, 224), GEM / "artifacts_v15", 0.25),
    "tarc_cnx": ("convnext_tiny.in12k_ft_in1k", "tarc", (192, 120), GEM / "artifacts_v15", 0.20),
}
GROUPS = ("G01", "G02", "G03", "G04")


@torch.no_grad()
def score(arch, X, hw, ckpts):
    out = np.zeros(len(X), np.float32)
    for ck in ckpts:
        m = timm.create_model(arch, pretrained=False, num_classes=1, drop_rate=0.25).cuda().eval()
        m.load_state_dict(torch.load(ck, map_location="cuda", weights_only=True))
        for i in range(0, len(X), 256):
            x = torch.from_numpy(np.ascontiguousarray(X[i:i + 256])).cuda().permute(0, 3, 1, 2).float() / 255.0
            if tuple(x.shape[2:]) != hw:
                x = F.interpolate(x, size=hw, mode="bilinear", align_corners=False)
            x = (x - 0.5) / 0.25
            with torch.autocast("cuda", dtype=torch.float16):
                p = (torch.sigmoid(m(x)) + torch.sigmoid(m(x.flip(3))) + torch.sigmoid(m(x.flip(2))) + torch.sigmoid(m(x.flip(3).flip(2)))) / 4
            out[i:i + 256] += p.squeeze(1).float().cpu().numpy() / len(ckpts)
        del m
        torch.cuda.empty_cache()
    return out


def metrics(s, y, g):
    r = {"ALL": ap(y, s), "AUC": auc(y, s)}
    for gg in GROUPS:
        r[gg] = ap(y[g == gg], s[g == gg])
    return r


def main():
    meta = pickle.load(open(ART / "proxy_meta.pkl", "rb"))
    y, g = meta["y"], np.asarray(meta["groups"]).astype(str)
    X = {"ctx": np.load(ART / "proxy_ctx.npy", mmap_mode="r"), "tarc": np.load(ART / "proxy_tarc.npy", mmap_mode="r")}
    cache_p = ART / "proxy_scores.pkl"
    cache = pickle.load(open(cache_p, "rb")) if cache_p.exists() else {}
    new_p = ART / "v18_students_preds.pkl"
    new_specs = pickle.load(open(new_p, "rb"))["specs"] if new_p.exists() else {}
    todo = {n: (a, i, hw, d) for n, (a, i, hw, d, _) in OLD.items()}
    todo.update({n: (s["arch"], s["input"], tuple(s["size_hw"]), ART) for n, s in new_specs.items()})
    for n, (a, i, hw, d) in todo.items():
        if n not in cache:
            cks = [d / f"v15_r2_{n}_fold{f}.pt" for f in range(4)]
            if not all(c.exists() for c in cks):
                continue
            cache[n] = score(a, X[i], hw, cks)
            pickle.dump(cache, open(cache_p, "wb"))
            print(f"scored {n}", flush=True)
    rows = {n: metrics(cache[n], y, g) for n in cache}
    wsum = sum(w for *_, w in OLD.values())
    old = sum(OLD[n][4] / wsum * cache[n] for n in OLD)
    news = [n for n in new_specs if n in cache]
    rows["== OLD blend"] = metrics(old, y, g)
    if news:
        nm = np.mean([cache[n] for n in news], 0)
        rows["== NEW mean (new only)"] = metrics(nm, y, g)
        rows["== NEW = 0.5 OLD + 0.5 new"] = metrics(0.5 * old + 0.5 * nm, y, g)
        rows["== equal mean (all)"] = metrics(np.mean([cache[n] for n in list(OLD) + news], 0), y, g)
    print(f"proxy: {len(y)} train modules, {int(y.sum())} hotspots " + " ".join(f"{gg}={int(y[g == gg].sum())}" for gg in GROUPS))
    print(f"{'member':30s} {'AP_ALL':>7s} {'AUC':>7s} " + " ".join(f"{gg:>7s}" for gg in GROUPS))
    for n, r in rows.items():
        print(f"{n:30s} {r['ALL']:7.4f} {r['AUC']:7.4f} " + " ".join(f"{r[gg]:7.4f}" for gg in GROUPS))
    if news:
        o, nw = rows["== OLD blend"], rows["== NEW = 0.5 OLD + 0.5 new"]
        worst = min((nw[gg] - o[gg], gg) for gg in GROUPS)
        ok = nw["ALL"] >= o["ALL"] + 0.005 and worst[0] >= -0.01
        print(f"GATE A: AP_ALL {o['ALL']:.4f} -> {nw['ALL']:.4f} ({nw['ALL'] - o['ALL']:+.4f}), worst group {worst[1]} {worst[0]:+.4f} -> {'PASS' if ok else 'fail'}")


if __name__ == "__main__":
    main()
