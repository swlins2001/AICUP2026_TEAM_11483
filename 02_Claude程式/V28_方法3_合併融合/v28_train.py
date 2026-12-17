r"""V28 方法 3（使用者 2026-12-02：「確認方法三有沒有做過，如果沒有做過，就開始做方法三」；看任何結果之前寫好）。

方法 3 = 比賽訓練圖 + 外部資料（ISM、sUAS、PVF-10）合併後，分別用方法 1、方法 2 訓練，再把兩者融合。
過去紀錄：
  - 合併 + 方法 1：V27（訓練圖上色成偽彩，ConvNeXt-T；12/02 已出測試分數 V27\out\p27_m1_test.npy）。
  - 合併 + 方法 2：只有 b23m C1–C4，而且測試偽彩是用「亮度」轉灰階（PVF-10 也是亮度），EfficientNet-B0 24×40，
    沒有用色帶反解。C2 → v23c 公榜退步。
  - 方法 1 和方法 2 的融合：沒做過。
這裡補做：
  (a) 正規方法 2：測試 COLOR 原圖每個像素用 Gemini v7 色帶 pal_bgr 反解成色帶索引（= 溫度順序的灰階），
      z = (索引 − 模組中位數) / te_s（te_s 同 color23.npz：該影格模組索引穩健標準差的中位數）。
      訓練資料和 V27 完全相同（比賽 z + color23 的 ext_z：ISM／sUAS 灰階、PVF-10 用同一色帶反解），只是不上色、直接看灰階 z。
      網路、抽樣、epoch、學習率都和 V27 相同（ConvNeXt-T、兩個輸出頭、batch 64 + 64、12 epoch、AdamW 2e-4、wd 0.05、OneCycle）；
      輸入用 b1_train.to_input（z 裁到 −6～12、÷3、160×96、複製成 3 通道），擴增同 V27（b1_train.augment，z 空間）。
  (b) 方法 3 融合：測試 COLOR 上 p27（方法 1）與 p28（方法 2）各自轉排名百分位，等權平均 → p28_m3_test.npy。
健全檢查（只擋壞掉的模型；7.14 結論是 COLOR 沒有可信的離線驗證，所以不設嚴格門檻）：
  LOGO 4 折 OOF（種子 0，同 V27 分折）AUC ≥ 0.75、測試分數全部有限、標準差 > 0；不過就停止，不輸出測試分數。
  另外報告 M1、M2、M1+M2 在同一 OOF 上的 AUC／AP，只供參考，不用來挑任何參數。
融合進 v18a（事先定好，同 V27）：v25_fuse.py 的 V23_EXT w = 0.30、V24_COLOR_N = 1230，再用 v25_splice.py 以 v18a 為底組裝。
輸出：out\p28_m2_test.npy、out\p28_m3_test.npy、out\oof28_m2.npy、out\train28_report.json、models\m2_seed{s}.pt
執行：python -I v28_train.py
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
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc  # noqa: E402

HERE = Path(__file__).resolve().parent
V23 = HERE.parent / "V23_外部資料訓練"
V20 = HERE.parent / "V20_B1_外部熱影像"
V27 = HERE.parent / "V27_方法1_上色訓練"
sys.path.insert(0, str(V20))
from b1_train import augment, to_input, DEV  # noqa: E402

try:  # numpy 2.x pickle 相容（要放在 torch／sklearn 之後）
    import numpy._core.numeric  # noqa: F401
except ImportError:
    sys.modules["numpy._core"] = np.core
    sys.modules["numpy._core.numeric"] = np.core.numeric
    sys.modules["numpy._core.multiarray"] = np.core.multiarray

OUT = HERE / "out"; OUT.mkdir(exist_ok=True)
MOD = HERE / "models"; MOD.mkdir(exist_ok=True)
GEM = HERE.parents[1] / "05_GitHub提交_V15c" / "程式" / "Gemini"
PAL = pickle.load(open(GEM / "artifacts_v7" / "v7_tarc_meta.pkl", "rb"))["pal_bgr"].astype(np.uint8)  # 256×3 BGR

EPOCHS, N_EP, BS, LR, WD = 12, 20000, 128, 2e-4, 0.05
POS_SHARE = 0.25
SRCS = ("ism", "suas", "pvf")
LOGO_FOLD = {"G04": 0, "G06": 0, "G09": 0, "G01": 1, "G05": 1, "G08": 1, "G02": 2, "G11": 2, "G12": 2, "G03": 3, "G07": 3, "G10": 3}


@torch.no_grad()
def invert(bgr: np.ndarray) -> np.ndarray:
    """(..., 3) uint8 BGR → (...) 色帶索引（最近色，同 b23c_prepare.invert）。"""
    P = torch.as_tensor(PAL, dtype=torch.float32, device=DEV)
    flat = bgr.reshape(-1, 3)
    idx = np.empty(len(flat), np.float32)
    for i in range(0, len(flat), 1 << 18):
        x = torch.as_tensor(flat[i:i + (1 << 18)], dtype=torch.float32, device=DEV)
        idx[i:i + len(x)] = torch.cdist(x, P).min(1)[1].cpu().numpy()
    return idx.reshape(bgr.shape[:-1])


def rankpct(x):
    return np.argsort(np.argsort(x, kind="stable"), kind="stable") / max(len(x) - 1, 1)


@torch.no_grad()
def predict_z(model, z):
    model.eval()
    out = []
    for i in range(0, len(z), 512):
        x = to_input(z[i:i + 512].float())
        s = 0
        for fh in (False, True):
            for fv in (False, True):
                t = x.flip(-1) if fh else x
                t = t.flip(-2) if fv else t
                with torch.autocast("cuda", dtype=torch.float16):
                    s = s + model(t).float()[:, 0]
        out.append((s / 4).cpu().numpy())
    return np.concatenate(out)


def train_one(seed, cz, cy, c_ids, ez, ey, esrc, log):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed); rng = np.random.default_rng(seed)
    pos, neg = c_ids[cy[c_ids] == 1], c_ids[cy[c_ids] == 0]
    e_ids = np.arange(len(ey))
    w = np.zeros(len(ey))
    for nm in SRCS:
        msk = esrc == nm
        w[msk] = 1.0 / max(msk.sum(), 1)
    we = w / w.sum()
    pw = float((we * (1 - ey)).sum() / (we * ey).sum())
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
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(to_input(z)).float()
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
    col_idx = D["col_idx"]
    # 方法 2：測試偽彩 → 色帶索引（灰階）→ z
    idx_te = invert(D["te_rgb"][col_idx])
    m_te = np.median(idx_te.reshape(len(col_idx), -1), 1)
    assert np.abs(m_te - D["te_m"]).max() <= 0.5, "palette inversion differs from color23.npz"
    zte_np = (idx_te - m_te[:, None, None]) / D["te_s"][:, None, None]
    zte = torch.as_tensor(zte_np.astype(np.float16), device=DEV)
    cz = torch.as_tensor(cz_np.astype(np.float16), device=DEV)
    pct = lambda a: [round(float(v), 2) for v in np.percentile(a, [1, 50, 99])]  # noqa: E731
    rep = {"n_comp": int(len(cy)), "comp_pos": int(cy.sum()), "n_ext": int(len(ey)), "n_test_color": int(len(col_idx)),
           "z_p1_p50_p99": {"comp": pct(cz_np), "ext": pct(D["ext_z"].astype(np.float32)), "test_color": pct(zte_np)}, "folds": {}}
    log(json.dumps(rep))
    # 健全檢查：LOGO 4 折，種子 0
    oof = np.full(len(cy), np.nan)
    for f in range(4):
        tr_ids, va_ids = np.where(fold != f)[0], np.where(fold == f)[0]
        model = train_one(0, cz, cy, tr_ids, ez, ey, esrc, log)
        oof[va_ids] = predict_z(model, cz[torch.as_tensor(va_ids, device=DEV)])
        r = {"n_val": int(len(va_ids)), "pos_val": int(cy[va_ids].sum())}
        if 0 < cy[va_ids].sum() < len(va_ids):
            r.update({"AUC": round(float(auc(cy[va_ids], oof[va_ids])), 4), "AP": round(float(ap(cy[va_ids], oof[va_ids])), 4)})
        rep["folds"][str(f)] = r
        log(f"fold {f}: {json.dumps(r)}")
        del model; torch.cuda.empty_cache()
    np.save(OUT / "oof28_m2.npy", oof)
    o1 = np.load(V27 / "out" / "oof27_m1.npy")
    o3 = (rankpct(o1) + rankpct(oof)) / 2
    rep["oof"] = {}
    for nm, o in (("M1_recolor", o1), ("M2_gray", oof), ("M3_rankavg", o3)):
        rep["oof"][nm] = {"AUC": round(float(auc(cy, o)), 4), "AP": round(float(ap(cy, o)), 4),
                          **{f"AP_{gg}": round(float(ap(cy[grp == gg], o[grp == gg])), 4) for gg in ("G01", "G02", "G03", "G04")}}
    log(f"OOF {json.dumps(rep['oof'])}")
    # 最終模型：全部資料，2 個種子
    te_seeds = []
    for seed in (0, 1):
        model = train_one(seed, cz, cy, np.arange(len(cy)), ez, ey, esrc, log)
        torch.save(model.state_dict(), MOD / f"m2_seed{seed}.pt")
        te_seeds.append(predict_z(model, zte))
        del model; torch.cuda.empty_cache()
    t2 = np.mean(te_seeds, 0)
    p27 = np.load(V27 / "out" / "p27_m1_test.npy")[col_idx]
    t3 = (rankpct(p27) + rankpct(t2)) / 2
    V = np.load(HERE.parent / "V24_熱斑學生擴充" / "artifacts_v24" / "v18a_color_scores.npz")
    assert np.array_equal(V["col_idx"], col_idx)
    rep["test"] = {"finite": bool(np.isfinite(t2).all()), "std": round(float(t2.std()), 4),
                   "seed_corr": round(float(np.corrcoef(te_seeds[0], te_seeds[1])[0, 1]), 4),
                   "spearman_M2_vs_M1": round(float(spearmanr(t2, p27).correlation), 4)}
    for nm, t in (("M1", p27), ("M2", t2), ("M3", t3)):
        rep["test"][f"spearman_{nm}_vs_v18a"] = round(float(spearmanr(t, V["cons_col_sub"]).correlation), 4)
        rep["test"][f"top1230_overlap_{nm}_with_v18a"] = int(V["sel_col_final"][np.argsort(-t)[:1230]].sum())
    sane = rep["oof"]["M2_gray"]["AUC"] >= 0.75 and rep["test"]["finite"] and rep["test"]["std"] > 0
    rep["sanity_pass"] = bool(sane)
    if sane:
        for nm, t in (("m2", t2), ("m3", t3)):
            out = np.zeros(len(D["is_col"]), np.float64); out[col_idx] = t
            np.save(OUT / f"p28_{nm}_test.npy", out)
    rep["seconds"] = round(time.time() - t0, 1)
    (OUT / "train28_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    log(json.dumps(rep, ensure_ascii=False))


if __name__ == "__main__":
    main()
