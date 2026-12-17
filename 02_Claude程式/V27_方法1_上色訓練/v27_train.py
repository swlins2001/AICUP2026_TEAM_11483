r"""V27 方法 1（使用者 2026-12-01 要求「做方法 1」；看任何結果之前寫好）。

做法：比賽訓練 IR（灰階）+ 外部資料（ISM、sUAS、PVF-10）全部用「測試色帶」上色成偽彩，
訓練一個直接看偽彩原圖的模型，再判斷測試 COLOR 模組。
和以前的差別：
  - v23d／v23e：只用外部資料上色訓練，沒用比賽熱斑標註。
  - b23m C0–C4：用了比賽資料，但是灰階（亮度）輸入。
  - 這裡第一次把「比賽訓練熱斑的真標註」上色成偽彩來訓練，並和上色的外部資料合併。

資料：
  比賽：V20 comp_train.npz（26,617 片 40×24 灰階切圖、444 個熱斑、12 組）。
        z = (X − 模組中位數) / s（s = V20 算好的該影格模組穩健標準差）。
  外部：V23 color23.npz 的 ext_z／ext_y／ext_src（同 v23d：ISM 20,000、sUAS 3,675、PVF-10 5,579；任何異常 = 1）。
上色：每片隨機抽一個真實測試 COLOR 模組的 (m, s_te)，索引 = m + z·s_te（裁到 0–255），
      用 Gemini v7 色帶 pal_bgr 線性內插成 RGB（和 b23c 完全相同）。擴增在 z 空間做（b1_train.augment）。
網路：ConvNeXt-T（convnext_tiny.fb_in22k_ft_in1k，本機快取，不下載），RGB 160×96、ImageNet 正規化，drop_path 0.1，
      共用骨幹、兩個輸出頭：頭 0 = 比賽熱斑，頭 1 = 外部任何異常。
訓練：每個 batch 128 = 比賽 64（熱斑占 25%，其餘正常均勻抽）+ 外部 64（三個來源等機率，同 b23c）。
      頭 0 用 BCE；頭 1 用 BCE + pos_weight（外部兩類平衡）。每 epoch 20,000 片、12 epoch、AdamW 2e-4、wd 0.05、
      OneCycle、AMP，一律用最後一個 epoch。
健全檢查（只當門檻，不用來挑任何參數）：
  LOGO 4 折（Gemini LOGO_FOLD：fold0 G04/G06/G09、fold1 G01/G05/G08、fold2 G02/G11/G12、fold3 G03/G07/G10），種子 0，
  留出組的比賽頭分數（留出切圖用固定抽到的 (m, s) 上色）→ OOF AUC、AP。
  門檻：OOF AUC ≥ 0.85，而且測試 COLOR 分數全部有限、標準差 > 0；不過就停止、不做候選檔。
最終模型：全部比賽 + 外部資料，2 個種子（0、1）；測試 COLOR 原圖 4 種翻轉平均的比賽頭 logit，2 個種子平均。
輸出：out\p27_m1_test.npy（26,733；MONO 位置 0）、out\train27_report.json、models\m1_seed{s}.pt
融合（事先定好）：v25_fuse.py 的 V23_EXT（排名百分位混進 COLOR 分數）w = 0.30（同 v23c／v23e），
  COLOR 數量固定 1,230（V24_COLOR_N=1230：公榜已確認 1,230 最佳，所以只換人、不加減人）；
  再用 v25_splice.py 以 v18a.json 為底組裝。公榜接受條件：總分 > 當時公榜最佳（目前 v18a 0.8831891），crack 不變。
執行：python -I v27_train.py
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
import torch.nn.functional as Fnn  # noqa: E402
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc  # noqa: E402

HERE = Path(__file__).resolve().parent
V23 = HERE.parent / "V23_外部資料訓練"
V20 = HERE.parent / "V20_B1_外部熱影像"
sys.path.insert(0, str(V20))
from b1_train import augment, DEV  # noqa: E402

try:  # numpy 2.x pickle 相容（同 v24_fuse.py；要放在 torch／sklearn 之後）
    import numpy._core.numeric  # noqa: F401
except ImportError:
    sys.modules["numpy._core"] = np.core
    sys.modules["numpy._core.numeric"] = np.core.numeric
    sys.modules["numpy._core.multiarray"] = np.core.multiarray

OUT = HERE / "out"; OUT.mkdir(exist_ok=True)
MOD = HERE / "models"; MOD.mkdir(exist_ok=True)
GEM = HERE.parents[1] / "05_GitHub提交_V15c" / "程式" / "Gemini"
PAL = pickle.load(open(GEM / "artifacts_v7" / "v7_tarc_meta.pkl", "rb"))["pal_bgr"].astype(np.uint8)  # 256×3 BGR（同 b23c）

H_IN, W_IN = 160, 96
EPOCHS, N_EP, BS, LR, WD = 12, 20000, 128, 2e-4, 0.05
POS_SHARE = 0.25
SRCS = ("ism", "suas", "pvf")
LOGO_FOLD = {"G04": 0, "G06": 0, "G09": 0, "G01": 1, "G05": 1, "G08": 1, "G02": 2, "G11": 2, "G12": 2, "G03": 3, "G07": 3, "G10": 3}
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV)[None, :, None, None]
STD = torch.tensor([0.229, 0.224, 0.225], device=DEV)[None, :, None, None]
PAL_RGB = torch.as_tensor(PAL[:, ::-1].copy(), dtype=torch.float32, device=DEV) / 255.0


def recolor(z, m, s):
    idx = (m[:, None, None] + z * s[:, None, None]).clamp(0, 255)
    i0 = idx.floor().long().clamp(0, 254)
    f = (idx - i0)[..., None]
    c = PAL_RGB[i0] * (1 - f) + PAL_RGB[i0 + 1] * f
    return c.permute(0, 3, 1, 2)


def to_in(c):
    c = Fnn.interpolate(c, size=(H_IN, W_IN), mode="bilinear", align_corners=False)
    return (c - MEAN) / STD


@torch.no_grad()
def predict_rgb(model, rgb01):
    model.eval()
    out = []
    for i in range(0, len(rgb01), 512):
        x = to_in(rgb01[i:i + 512].to(DEV))
        z = 0
        for fh in (False, True):
            for fv in (False, True):
                t = x.flip(-1) if fh else x
                t = t.flip(-2) if fv else t
                with torch.autocast("cuda", dtype=torch.float16):
                    z = z + model(t).float()[:, 0]
        out.append((z / 4).cpu().numpy())
    return np.concatenate(out)


def train_one(seed, cz, cy, c_ids, ez, ey, esrc, e_ids, te_m, te_s, log):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed); rng = np.random.default_rng(seed)
    pos, neg = c_ids[cy[c_ids] == 1], c_ids[cy[c_ids] == 0]
    w = np.zeros(len(ey))
    for nm in SRCS:
        msk = np.isin(np.arange(len(ey)), e_ids) & (esrc == nm)
        w[msk] = 1.0 / max(msk.sum(), 1)
    we = w[e_ids] / w[e_ids].sum()
    pw = float((we * (1 - ey[e_ids])).sum() / (we * ey[e_ids]).sum())
    cyt = torch.as_tensor(cy.astype(np.float32), device=DEV); eyt = torch.as_tensor(ey.astype(np.float32), device=DEV)
    model = timm.create_model("convnext_tiny.fb_in22k_ft_in1k", pretrained=True, num_classes=2, drop_path_rate=0.1).to(DEV)
    n_step = int(np.ceil(N_EP / BS))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * n_step, pct_start=0.1, anneal_strategy="cos")
    scaler = torch.amp.GradScaler("cuda")
    bce_e = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=DEV))
    half = BS // 2
    for ep in range(EPOCHS):
        model.train()
        for _ in range(n_step):
            n_pos = int(rng.binomial(half, POS_SHARE))
            ci = np.concatenate([rng.choice(pos, n_pos), rng.choice(neg, half - n_pos)])
            ei = rng.choice(e_ids, half, replace=True, p=we)
            z = torch.cat([augment(cz[torch.as_tensor(ci, device=DEV)].float(), g), augment(ez[torch.as_tensor(ei, device=DEV)].float(), g)])
            j = torch.randint(0, len(te_m), (BS,), generator=g).to(DEV)
            x = to_in(recolor(z, te_m[j], te_s[j]))
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(x).float()
            loss = Fnn.binary_cross_entropy_with_logits(out[:half, 0], cyt[ci]) + bce_e(out[half:, 1], eyt[ei])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        log(f"seed {seed} epoch {ep} loss {loss.item():.4f}")
    return model


def main():
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)  # noqa: E731
    C = np.load(V20 / "out" / "comp_train.npz")
    X = C["X"].astype(np.float32)
    cz_np = (X - np.median(X.reshape(len(X), -1), 1)[:, None, None]) / np.maximum(C["s"], 0.5)[:, None, None]
    cy, grp = C["y"].astype(np.int64), C["groups"].astype(str)
    fold = np.array([LOGO_FOLD[g] for g in grp])
    D = np.load(V23 / "out" / "color23.npz")
    ez = torch.as_tensor(D["ext_z"].astype(np.float16), device=DEV)
    ey, esrc = D["ext_y"].astype(np.int64), D["ext_src"]
    te_m = torch.as_tensor(D["te_m"], device=DEV); te_s = torch.as_tensor(D["te_s"], device=DEV)
    col_idx = D["col_idx"]
    te_rgb = torch.as_tensor(D["te_rgb"][col_idx][..., ::-1].copy()).permute(0, 3, 1, 2).float() / 255.0
    cz = torch.as_tensor(cz_np.astype(np.float16), device=DEV)
    all_e = np.arange(len(ey))
    rep = {"n_comp": int(len(cy)), "comp_pos": int(cy.sum()), "n_ext": int(len(ey)), "z_comp_p1_p99": [round(float(v), 2) for v in np.percentile(cz_np, [1, 99])],
           "z_ext_p1_p99": [round(float(v), 2) for v in np.percentile(D["ext_z"].astype(np.float32), [1, 99])], "folds": {}}
    log(json.dumps(rep))
    # 健全檢查：LOGO 4 折，種子 0
    oof = np.full(len(cy), np.nan)
    gj = torch.Generator().manual_seed(7)
    jfix = torch.randint(0, len(te_m), (len(cy),), generator=gj).to(DEV)
    for f in range(4):
        tr_ids, va_ids = np.where(fold != f)[0], np.where(fold == f)[0]
        model = train_one(0, cz, cy, tr_ids, ez, ey, esrc, all_e, te_m, te_s, log)
        va = torch.as_tensor(va_ids, device=DEV)
        rgb = recolor(cz[va].float(), te_m[jfix[va]], te_s[jfix[va]]).cpu()
        oof[va_ids] = predict_rgb(model, rgb)
        r = {"n_val": int(len(va_ids)), "pos_val": int(cy[va_ids].sum())}
        if 0 < cy[va_ids].sum() < len(va_ids):
            r.update({"AUC": round(float(auc(cy[va_ids], oof[va_ids])), 4), "AP": round(float(ap(cy[va_ids], oof[va_ids])), 4)})
        rep["folds"][str(f)] = r
        log(f"fold {f}: {json.dumps(r)}")
        del model; torch.cuda.empty_cache()
    rep["oof"] = {"AUC": round(float(auc(cy, oof)), 4), "AP": round(float(ap(cy, oof)), 4),
                  **{f"AP_{gg}": round(float(ap(cy[grp == gg], oof[grp == gg])), 4) for gg in ("G01", "G02", "G03", "G04")}}
    log(f"OOF {json.dumps(rep['oof'])}")
    np.save(OUT / "oof27_m1.npy", oof)
    # 最終模型：全部資料，2 個種子
    te_seeds = []
    for seed in (0, 1):
        model = train_one(seed, cz, cy, np.arange(len(cy)), ez, ey, esrc, all_e, te_m, te_s, log)
        torch.save(model.state_dict(), MOD / f"m1_seed{seed}.pt")
        te_seeds.append(predict_rgb(model, te_rgb))
        del model; torch.cuda.empty_cache()
    tc = np.mean(te_seeds, 0)
    rep["test"] = {"finite": bool(np.isfinite(tc).all()), "std": round(float(tc.std()), 4),
                   "seed_corr": round(float(np.corrcoef(te_seeds[0], te_seeds[1])[0, 1]), 4)}
    T = np.load(HERE.parent / "V24_熱斑學生擴充" / "artifacts_v24" / "v18a_color_scores.npz")
    assert np.array_equal(T["col_idx"], col_idx)
    from scipy.stats import spearmanr
    rep["test"]["spearman_vs_v18a_color"] = round(float(spearmanr(tc, T["cons_col_sub"]).correlation), 4)
    top = np.argsort(-tc)[:1230]
    rep["test"]["top1230_overlap_with_v18a"] = int(T["sel_col_final"][top].sum())
    sane = rep["oof"]["AUC"] >= 0.85 and rep["test"]["finite"] and rep["test"]["std"] > 0
    rep["sanity_pass"] = bool(sane)
    out = np.zeros(len(D["is_col"]), np.float64); out[col_idx] = tc
    if sane:
        np.save(OUT / "p27_m1_test.npy", out)
    rep["seconds"] = round(time.time() - t0, 1)
    (OUT / "train27_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    log(json.dumps(rep, ensure_ascii=False))


if __name__ == "__main__":
    main()
