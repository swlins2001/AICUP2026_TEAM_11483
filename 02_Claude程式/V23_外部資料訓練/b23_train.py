r"""V23 步驟 2：用外部資料訓練「模組異常」二元分類器，比較各資料集與融合（訓練前寫好）。

模型完全沒看過比賽資料；比賽的訓練 IR 與測試 IR 只用來推論。
版本（各 2 個種子：0、1，一律用最後一個 epoch，不挑 epoch）：
  ism    只用 InfraredSolarModules
  suas   只用 sUAS
  pvf    只用 PVF-10（偽彩轉亮度）
  all3   ism + suas + pvf
  all4   all3 + Mavic 3T 正常面板
訓練設定和 V20（B1）相同：EfficientNet-B0（ImageNet 權重）、24×40 → 160×96、同樣的正規化與增強、AdamW 1e-3、OneCycle、batch 256、AMP。
差別：目標是二元（異常 = 非正常類別），BCE 加 pos_weight = 負/正；多來源版本每個來源抽樣機率相同，每個 epoch 抽 20,000 張；12 epoch。
「異常 = 所有非正常類別」這個定義參考了 B1 的結果（B1 的事前分數只算熱型態類別，未通過；事後看到「1 − P(正常)」在訓練 IR 上較好）。
推論：比賽訓練 IR 26,617 片、測試 IR 26,733 片（沿用 V20 的切圖），另外做一份「COLOR 代理」：把訓練 IR 灰階切圖用測試色帶
（v7 pal_bgr）上色後取亮度、逐影格重算 s，看偽彩領域下是否一樣有效。
輸出：out\p23_<版本>_{train,test,proxy}.npy（2 種子平均的 P(異常)）、models\<版本>_seed{s}.pt、out\train23_report.json
評估與選擇規則見 b23_eval.py。
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np  # noqa: E402
import timm  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
V20 = HERE.parent / "V20_B1_外部熱影像"
sys.path.insert(0, str(V20))
from b1_train import augment, to_input, DEV  # noqa: E402

OUT = HERE / "out"
MOD = HERE / "models"
MOD.mkdir(exist_ok=True)
VARIANTS = {"ism": ["ism"], "suas": ["suas"], "pvf": ["pvf"], "all3": ["ism", "suas", "pvf"], "all4": ["ism", "suas", "pvf", "mavic"]}
EPOCHS, BS, LR, EPOCH_N, SEEDS = 12, 256, 1e-3, 20000, (0, 1)


def robust_std(a):
    q1, q3 = np.percentile(a, [25, 75])
    return float((q3 - q1) / 1.349)


@torch.no_grad()
def predict(model, X, s):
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
                    p = p + torch.sigmoid(model(to_input(z)).float()[:, 0])
        out.append((p / 4).cpu().numpy())
    return np.concatenate(out)


def proxy_crops(tr):
    """訓練 IR 灰階切圖 → 測試色帶上色 → 亮度；逐影格重算 s。"""
    sys.path.insert(0, str(HERE.parent / "V19_自我一致性檢查"))
    import v19_common as C
    meta = pickle.load(open(C.GEM / "artifacts_v7" / "v7_tarc_meta.pkl", "rb"))
    pal = meta["pal_bgr"].astype(np.float32)  # 256×3, BGR
    lum = 0.114 * pal[:, 0] + 0.587 * pal[:, 1] + 0.299 * pal[:, 2]
    Xg = np.clip(np.round(tr["X"].astype(np.float32)), 0, 255).astype(np.int64)
    Xp = lum[Xg].astype(np.float32)
    fr = tr["frame"]
    s = np.zeros(len(Xp), np.float32)
    for f in np.unique(fr):
        m = fr == f
        s[m] = max(float(np.median([robust_std(x) for x in Xp[m]])), 0.5)
    return Xp, s


def main():
    t0 = time.time()
    E = np.load(OUT / "ext23.npz")
    X, y, src, s_all = E["X"].astype(np.float32), E["y"], E["src"], E["s"]
    Xn = (X - np.median(X.reshape(len(X), -1), 1)[:, None, None]) / s_all[:, None, None]
    Xt = torch.from_numpy(Xn).to(DEV); yt = torch.from_numpy(y.astype(np.float32)).to(DEV)
    tr = np.load(V20 / "out" / "comp_train.npz"); te = np.load(V20 / "out" / "comp_test.npz")
    Xp, sp = proxy_crops(tr)
    rep = {}
    for vname, srcs in VARIANTS.items():
        idx_all = np.where(np.isin(src, srcs))[0]
        w = np.zeros(len(y));
        for s_ in srcs:
            m = src == s_
            w[m] = 1.0 / m.sum()
        w = w[idx_all] / w[idx_all].sum()
        n_pos, n_neg = float((w * y[idx_all]).sum()), float((w * (1 - y[idx_all])).sum())
        pos_weight = torch.tensor([n_neg / max(n_pos, 1e-6)], device=DEV)
        P = {"train": [], "test": [], "proxy": []}
        for seed in SEEDS:
            torch.manual_seed(seed); g = torch.Generator().manual_seed(seed); rng = np.random.default_rng(seed)
            model = timm.create_model("efficientnet_b0.ra_in1k", pretrained=True, num_classes=1).to(DEV)
            opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
            n_ep = min(EPOCH_N, len(idx_all)) if len(srcs) == 1 else EPOCH_N
            steps = EPOCHS * int(np.ceil(n_ep / BS))
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.1, anneal_strategy="cos")
            scaler = torch.amp.GradScaler("cuda")
            lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
            for ep in range(EPOCHS):
                model.train()
                order = rng.permutation(idx_all) if len(srcs) == 1 else rng.choice(idx_all, n_ep, replace=True, p=w)
                perm = torch.from_numpy(order).to(DEV)
                tot = 0.0
                for i in range(0, len(perm), BS):
                    b = perm[i:i + BS]
                    with torch.autocast("cuda", dtype=torch.float16):
                        loss = lossf(model(to_input(augment(Xt[b], g))).float()[:, 0], yt[b])
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
                    tot += float(loss) * len(b)
            torch.save(model.state_dict(), MOD / f"{vname}_seed{seed}.pt")
            P["train"].append(predict(model, tr["X"], tr["s"])); P["test"].append(predict(model, te["X"], te["s"]))
            P["proxy"].append(predict(model, Xp, sp))
            print(f"{vname} seed {seed}: last-epoch loss {tot / len(perm):.4f} ({time.time() - t0:.0f}s)", flush=True)
            del model; torch.cuda.empty_cache()
        for k, v in P.items():
            np.save(OUT / f"p23_{vname}_{k}.npy", np.mean(v, 0).astype(np.float32))
        rep[vname] = {"sources": srcs, "n": int(len(idx_all)), "pos_weight": round(float(pos_weight), 3)}
    rep["seconds"] = round(time.time() - t0, 1)
    (OUT / "train23_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False))


if __name__ == "__main__":
    main()
