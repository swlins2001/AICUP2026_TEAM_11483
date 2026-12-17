"""Test-domain self-training for COLOR (Ironbow) hotspots.
Inputs (read-only): V7 T_arc tensors of the 16,390 COLOR test modules (ch0 level, ch1 brightness-matched residual,
ch2 column-matched residual; 128x80) + V7 fused score cons_te.
Round r: pseudo-labels pos = score >= POS, neg = score < NEG (ambiguous zone left out); 4-fold cross-fit by contiguous
frame blocks (a module is never scored by a model that saw its own pseudo-label); EfficientNet-B0 (cached timm weights).
Writes artifacts_b/selftrain_r<r>.pkl {"score": oof score for every COLOR module (row order = V7 col_idx), ...}
python b15_selftrain.py <round> [prev_round_pkl]"""
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import timm
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
ART = Path(__file__).resolve().parent / "artifacts_b"
A7 = ROOT / "程式/Gemini/artifacts_v7"
pack = pickle.load(open(ROOT / "程式/Gemini/artifacts_v1/features_IR_v1.pkl", "rb"))
meta = pickle.load(open(A7 / "v7_tarc_meta.pkl", "rb"))
fus = pickle.load(open(A7 / "v7_fusion_results.pkl", "rb"))
# INPUT=ctx -> raw Ironbow context crops (b16_ctx_crops.py, 160x112, module in the centre); default V7 T_arc tensors
INPUT = os.environ.get("INPUT", "tarc")
X = np.load(ART / "ctx_crops_color.npy", mmap_mode="r") if INPUT == "ctx" else np.load(A7 / "v7_col_tarc_tensors.npy", mmap_mode="r")
SIZE = (224, 160) if INPUT == "ctx" else (192, 120)
TAG = "" if INPUT == "tarc" else "_" + INPUT
col_idx = meta["col_idx"]
# alignment check: tensor rows follow col_frames / col_slices in pack row order
for k in meta["col_frames"]:
    a, b = meta["col_slices"][k]
    s, e = pack["te_slices"][k]
    assert col_idx[a] == s and col_idx[b - 1] == e - 1, k
N = len(col_idx)
frame_of = np.zeros(N, int)
for fi, k in enumerate(meta["col_frames"]):
    a, b = meta["col_slices"][k]
    frame_of[a:b] = fi
v7 = fus["cons_te"][col_idx].astype(np.float32)
# BASE=v8 -> pseudo-labels from the other AI's V8 fused score (its COLOR threshold is 0.39 instead of 0.35)
BASE = os.environ.get("BASE", "v7")
if BASE == "v8":
    v7 = pickle.load(open(ROOT / "程式/Gemini/artifacts_v8/v8_fusion_results.pkl", "rb"))["cons_te"][col_idx].astype(np.float32)
    TAG += "_v8"

rnd = int(sys.argv[1])
if rnd == 1:
    prior = v7
    POS, NEG = (0.52, 0.25) if BASE == "v8" else (0.50, 0.22)
else:
    prev = pickle.load(open(sys.argv[2], "rb"))
    prior = 0.5 * prev["score"] + 0.5 * v7  # blend: never drift far from V7 in one round
    POS, NEG = 0.55, 0.20
y = np.full(N, -1, np.int64)
y[prior >= POS] = 1
y[prior < NEG] = 0
print(f"round {rnd}: pos={int((y==1).sum())} neg={int((y==0).sum())} ambiguous={int((y<0).sum())}")
FOLDS = 4
fold = (frame_of * FOLDS) // (frame_of.max() + 1)  # contiguous frame blocks (flight overlap stays inside a block)

dev = "cuda"
MEAN = torch.tensor([0.5, 0.5, 0.5], device=dev).view(1, 3, 1, 1)


def batch(idx, aug):
    x = torch.from_numpy(np.ascontiguousarray(X[np.sort(idx)])).to(dev).permute(0, 3, 1, 2).float() / 255.0
    order = np.argsort(np.argsort(idx))
    x = x[torch.from_numpy(order).to(dev)]
    if aug:
        if np.random.rand() < 0.5:
            x = x.flip(3)
        if np.random.rand() < 0.5:
            x = x.flip(2)
        x = x * (1 + 0.1 * torch.randn(x.shape[0], 1, 1, 1, device=dev)) + 0.03 * torch.randn(x.shape[0], 3, 1, 1, device=dev)
    x = F.interpolate(x, size=SIZE, mode="bilinear", align_corners=False)
    return (x - MEAN) / 0.25


score = np.zeros(N, np.float32)
cnt = np.zeros(N, np.float32)
t0 = time.time()
for f in range(FOLDS):
    tr = np.flatnonzero((fold != f) & (y >= 0))
    pos, neg = tr[y[tr] == 1], tr[y[tr] == 0]
    torch.manual_seed(f)
    np.random.seed(f)
    m = timm.create_model("efficientnet_b0.ra_in1k", pretrained=True, num_classes=1, drop_rate=0.3).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=4e-4, weight_decay=1e-2)
    EP, BS = (12, 64) if INPUT == "ctx" else (6, 96)
    steps = EP * (2 * len(pos) // (BS // 2) + 1)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=4e-4, total_steps=steps, pct_start=0.15)
    scaler = torch.cuda.amp.GradScaler()
    m.train()
    for st in range(steps):
        idx = np.concatenate([np.random.choice(pos, BS // 2), np.random.choice(neg, BS // 2)])  # balanced batches
        yy = torch.from_numpy(y[idx]).float().to(dev)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = F.binary_cross_entropy_with_logits(m(batch(idx, True)).squeeze(1), yy * 0.95 + 0.025)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sch.step()
    m.eval()
    te = np.flatnonzero(fold == f)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for i in range(0, len(te), 256):
            idx = te[i:i + 256]
            x = batch(idx, False)
            p = (torch.sigmoid(m(x)) + torch.sigmoid(m(x.flip(3))) + torch.sigmoid(m(x.flip(2)))) / 3
            score[idx] += p.squeeze(1).float().cpu().numpy()
            cnt[idx] += 1
    print(f"fold {f}: train pos={len(pos)} neg={len(neg)} steps={steps} loss={loss.item():.3f}  {time.time()-t0:.0f}s", flush=True)
score /= np.maximum(cnt, 1)
from sklearn.metrics import roc_auc_score  # noqa: E402
lab = y >= 0
print("OOF AUC vs pseudo-labels:", round(roc_auc_score(y[lab], score[lab]), 4))
for a, b in [(NEG, 0.30), (0.30, 0.35), (0.35, 0.40), (0.40, 0.50), (0.50, 0.60), (0.60, 1.1)]:
    z = (v7 >= a) & (v7 < b)
    print(f"  V7 [{a:.2f},{b:.2f}) n={int(z.sum()):5d}  new score mean={score[z].mean():.3f}  >0.5: {int((score[z]>0.5).sum())}")
z = v7 < NEG
print(f"  base <{NEG} n={int(z.sum())}  new>0.5: {int((score[z]>0.5).sum())}  new>0.8: {int((score[z]>0.8).sum())}")
pickle.dump({"score": score, "v7": v7, "y": y, "col_idx": col_idx, "frame_of": frame_of},
            open(ART / f"selftrain_r{rnd}{TAG}.pkl", "wb"))
print("saved", ART / f"selftrain_r{rnd}{TAG}.pkl")
