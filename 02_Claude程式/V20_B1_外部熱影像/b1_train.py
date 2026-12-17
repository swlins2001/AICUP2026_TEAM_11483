"""B1 步驟 3：只用外部資料（InfraredSolarModules）訓練 12 類模組分類器，再對比賽模組推論（zero-shot）。

模型完全沒看過這場比賽的任何資料（訓練 IR、測試 IR 都只用來推論）。設定在看任何比賽結果之前固定：
  骨幹   timm efficientnet_b0.ra_in1k（離線快取），灰階複製成 3 通道，輸入放大到 160×96（高×寬）
  正規化 (切圖 − 中位數) / s，s 的定義見 b1_prepare.py；網路輸入 = clip(x, −6, 12) / 3
  增強   上下／左右翻轉、對比 ×U(0.6, 1.6)、亮度偏移 N(0, 0.2)、高斯雜訊 σ~U(0, 0.3)、
         平移 ±2 px、縮放 0.92–1.08、30% 機率模糊 σ~U(0.3, 0.9)
  損失   交叉熵，類別權重 ∝ 頻率^−0.5，label smoothing 0.05
  訓練   AdamW lr 1e-3、wd 1e-4、OneCycle（10% 暖身＋cosine 下降）、15 epoch、batch 256、AMP；外部資料分層切 85% 訓練 / 15% 留出（只用來回報外部任務的準確率）
  集成   3 個種子（0, 1, 2），一律用最後一個 epoch（不挑 epoch），機率平均；推論做 4 種翻轉 TTA
輸出：out/probs_train.npy、out/probs_test.npy（N×12，3 種子平均）、out/probs_*_seed{s}.npy、out/train_report.json、models/seed{s}.pt
執行：python -I b1_train.py
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np  # noqa: E402
import timm  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as Fnn  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
MOD = HERE / "models"
MOD.mkdir(exist_ok=True)
DEV = "cuda"
H_IN, W_IN = 160, 96
EPOCHS, BS, LR = 15, 256, 1e-3
SEEDS = (0, 1, 2)


def to_input(x: torch.Tensor) -> torch.Tensor:
    x = torch.clamp(x, -6, 12) / 3.0
    x = Fnn.interpolate(x[:, None], size=(H_IN, W_IN), mode="bilinear", align_corners=False)
    return x.expand(-1, 3, -1, -1)


def augment(x: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    n = x.shape[0]
    dev = x.device
    r = lambda *s: torch.rand(*s, generator=g, device="cpu").to(dev)  # noqa: E731
    flip_h = r(n) < 0.5; flip_v = r(n) < 0.5
    x = torch.where(flip_h[:, None, None], x.flip(-1), x)
    x = torch.where(flip_v[:, None, None], x.flip(-2), x)
    x = x * (0.6 + 1.0 * r(n))[:, None, None] + 0.2 * torch.randn(n, 1, 1, generator=g).to(dev)
    # 平移 + 縮放
    sc = 0.92 + 0.16 * r(n)
    tx = (r(n) * 4 - 2) / 12.0; ty = (r(n) * 4 - 2) / 20.0
    theta = torch.zeros(n, 2, 3, device=dev)
    theta[:, 0, 0] = 1 / sc; theta[:, 1, 1] = 1 / sc; theta[:, 0, 2] = tx; theta[:, 1, 2] = ty
    grid = Fnn.affine_grid(theta, (n, 1, x.shape[1], x.shape[2]), align_corners=False)
    x = Fnn.grid_sample(x[:, None], grid, mode="bilinear", padding_mode="border", align_corners=False)[:, 0]
    # 模糊
    blur = r(n) < 0.3
    if blur.any():
        sig = 0.3 + 0.6 * r(1).item()
        k = torch.arange(-2, 3, device=dev, dtype=torch.float32)
        w = torch.exp(-k ** 2 / (2 * sig ** 2)); w = w / w.sum()
        xb = Fnn.conv2d(Fnn.pad(x[:, None], (2, 2, 0, 0), mode="replicate"), w.view(1, 1, 1, 5))
        xb = Fnn.conv2d(Fnn.pad(xb, (0, 0, 2, 2), mode="replicate"), w.view(1, 1, 5, 1))[:, 0]
        x = torch.where(blur[:, None, None], xb, x)
    x = x + (0.3 * r(n))[:, None, None] * torch.randn(x.shape, generator=g).to(dev)
    return x


@torch.no_grad()
def predict(model, X: np.ndarray, s: np.ndarray) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), 1024):
        xb = torch.from_numpy(X[i:i + 1024].astype(np.float32)).to(DEV)
        med = xb.flatten(1).median(1).values[:, None, None]
        xb = (xb - med) / torch.from_numpy(s[i:i + 1024].astype(np.float32)).to(DEV)[:, None, None]
        p = 0
        for fh in (False, True):
            for fv in (False, True):
                z = xb.flip(-1) if fh else xb
                z = z.flip(-2) if fv else z
                with torch.autocast("cuda", dtype=torch.float16):
                    p = p + torch.softmax(model(to_input(z)).float(), 1)
        out.append((p / 4).cpu().numpy())
    return np.concatenate(out)


def main():
    t0 = time.time()
    E = np.load(OUT / "ext.npz")
    X, y, classes, s_ext = E["X"].astype(np.float32), E["y"], list(E["classes"]), float(E["s"])
    Xn = (X - np.median(X.reshape(len(X), -1), 1)[:, None, None]) / s_ext
    rng = np.random.default_rng(12345)
    hold = np.zeros(len(y), bool)
    for c in range(len(classes)):
        idx = np.where(y == c)[0]
        hold[rng.choice(idx, int(round(0.15 * len(idx))), replace=False)] = True
    tr_idx, ho_idx = np.where(~hold)[0], np.where(hold)[0]
    freq = np.bincount(y[tr_idx], minlength=len(classes)).astype(np.float64)
    cw = freq ** -0.5; cw = cw / (cw * freq).sum() * freq.sum()
    Xt = torch.from_numpy(Xn).to(DEV); yt = torch.from_numpy(y).to(DEV)
    tr_c = np.load(OUT / "comp_train.npz"); te_c = np.load(OUT / "comp_test.npz")
    report = {"classes": classes, "n_train": int(len(tr_idx)), "n_holdout": int(len(ho_idx)), "seeds": {}}
    P_tr, P_te = [], []
    for seed in SEEDS:
        torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
        model = timm.create_model("efficientnet_b0.ra_in1k", pretrained=True, num_classes=len(classes)).to(DEV)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
        steps = EPOCHS * int(np.ceil(len(tr_idx) / BS))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.1, anneal_strategy="cos")
        scaler = torch.cuda.amp.GradScaler()
        lossf = torch.nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=DEV), label_smoothing=0.05)
        for ep in range(EPOCHS):
            model.train()
            perm = torch.from_numpy(np.random.default_rng(seed * 100 + ep).permutation(tr_idx)).to(DEV)
            tot = 0.0
            for i in range(0, len(perm), BS):
                b = perm[i:i + BS]
                xb = augment(Xt[b], g)
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = lossf(model(to_input(xb)), yt[b])
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
                tot += float(loss) * len(b)
            if ep % 5 == 4 or ep == EPOCHS - 1:
                ph = predict(model, X[ho_idx], np.full(len(ho_idx), s_ext, np.float32))
                acc = float((ph.argmax(1) == y[ho_idx]).mean())
                print(f"seed {seed} ep {ep + 1}/{EPOCHS} loss {tot / len(tr_idx):.4f} holdout acc {acc:.4f} ({time.time() - t0:.0f}s)", flush=True)
        torch.save(model.state_dict(), MOD / f"seed{seed}.pt")
        ph = predict(model, X[ho_idx], np.full(len(ho_idx), s_ext, np.float32))
        pred = ph.argmax(1)
        rec = {c: float((pred[y[ho_idx] == i] == i).mean()) for i, c in enumerate(classes)}
        an_true = y[ho_idx] != 0; an_pred = pred != 0
        report["seeds"][seed] = {"holdout_acc": float((pred == y[ho_idx]).mean()), "per_class_recall": rec,
                                 "anomaly_vs_normal_acc": float((an_true == an_pred).mean())}
        p_tr = predict(model, tr_c["X"], tr_c["s"]); p_te = predict(model, te_c["X"], te_c["s"])
        np.save(OUT / f"probs_train_seed{seed}.npy", p_tr); np.save(OUT / f"probs_test_seed{seed}.npy", p_te)
        P_tr.append(p_tr); P_te.append(p_te)
        del model; torch.cuda.empty_cache()
    np.save(OUT / "probs_train.npy", np.mean(P_tr, 0)); np.save(OUT / "probs_test.npy", np.mean(P_te, 0))
    report["seconds"] = round(time.time() - t0, 1)
    (OUT / "train_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({s: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "per_class_recall"}
                      for s, r in report["seeds"].items()}))


if __name__ == "__main__":
    main()
