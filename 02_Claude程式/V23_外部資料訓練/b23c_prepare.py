r"""V23d 彩色外部版 步驟 1：資料準備（使用者 2026-12-01 要求「做彩色外部版」；訓練前寫好）。

目的：模型直接看測試 COLOR 的偽彩原圖（不再轉亮度），訓練資料全部換成「測試色帶」的彩色切圖。
只用外部資料的真故障標註（ISM、sUAS、PVF-10），不用比賽訓練熱斑（v23c 顯示比賽訓練熱斑標註在 COLOR 上會和現行老師衝突、公榜退步）。

色帶：Gemini v7 的 pal_bgr（256 色，測試 COLOR 像素到最近色的距離中位數 2.0）。
  測試 COLOR 切圖：和 V20 相同的拉正方式（b1_prepare.crop），但保留 BGR 三通道 → te_rgb。
    自我檢查：te_rgb 的亮度要和 V20 comp_test.npz 的亮度切圖一致（順序相同）。
  測試 COLOR 的「溫度位置」統計：把切圖每個像素換回色帶索引（最近色），
    每個模組取中位數 m；每張影格 s = 該影格所有模組索引穩健標準差的中位數。訓練時隨機抽真實的 (m, s) 配對。
外部資料 → 色帶索引空間的 z：
  ism、suas：灰階值就是溫度順序，z = (切圖 − 切圖中位數) / s_資料集（同 b23_prepare 的 s）。
  pvf：PVF-10 原圖也是鐵虹類色帶（紫→橘→黃→白），先用同一個 pal_bgr 換回索引（原始 110×60 解析度），
       再縮成 24×40，z = (索引 − 中位數) / s_pvf（逐張索引穩健標準差的中位數）。
  訓練時上色：索引 = m + z·s（裁到 0–255），用色帶線性內插成 RGB。Mavic 3T 不用（all4 比 all3 差）。
輸出：out\color23.npz、out\color23_info.json、out\color23_montage.png（只供確認上色是否像測試圖）
執行：python -I b23c_prepare.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
sys.path.insert(0, str(HERE.parent / "V19_自我一致性檢查"))
sys.path.insert(0, str(HERE.parent / "V20_B1_外部熱影像"))
import v19_common as C  # noqa: E402
import b1_prepare as B  # noqa: E402  (只用 crop()，不執行 main)

PVF = HERE / "external" / "pvf10" / "extracted" / "PVF-10" / "PVF_10_110x60"
PAL = pickle.load(open(C.GEM / "artifacts_v7" / "v7_tarc_meta.pkl", "rb"))["pal_bgr"].astype(np.uint8)  # 256×3 BGR


def rstd(a):
    q1, q3 = np.percentile(a, [25, 75])
    return float((q3 - q1) / 1.349)


@torch.no_grad()
def invert(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(..., 3) uint8 BGR → (...) 色帶索引 float32、到最近色的距離。"""
    P = torch.as_tensor(PAL, dtype=torch.float32, device="cuda")
    flat = bgr.reshape(-1, 3)
    idx = np.empty(len(flat), np.float32); dist = np.empty(len(flat), np.float32)
    for i in range(0, len(flat), 1 << 18):
        x = torch.as_tensor(flat[i:i + (1 << 18)], dtype=torch.float32, device="cuda")
        d = torch.cdist(x, P)
        v, j = d.min(1)
        idx[i:i + len(x)] = j.cpu().numpy(); dist[i:i + len(x)] = v.cpu().numpy()
    return idx.reshape(bgr.shape[:-1]), dist.reshape(bgr.shape[:-1])


def recolor_np(z, m, s):
    """z (H,W) → BGR uint8，和訓練時的上色同一公式（不含擴增）。"""
    idx = np.clip(m + z * s, 0, 255)
    i0 = np.clip(np.floor(idx).astype(int), 0, 254); f = (idx - i0)[..., None]
    return np.clip(PAL[i0] * (1 - f) + PAL[i0 + 1] * f, 0, 255).astype(np.uint8)


def main():
    info = {}
    # 測試 IR 全部模組（彩色保留三通道；順序和 V20 comp_test 相同）
    F = C.load_frames()
    te_rgb = np.zeros((F["N"], 40, 24, 3), np.uint8)
    frame = np.zeros(F["N"], np.int64)
    i = 0
    for fi, k in enumerate(F["keys"]):
        im = C.read_bgr(F["ir_path"][k])
        for p in F["polys"][k]:
            te_rgb[i] = B.crop(im, p); frame[i] = fi; i += 1
    assert i == F["N"]
    is_col = np.asarray(F["col_te"]).astype(bool)
    ct = np.load(HERE.parent / "V20_B1_外部熱影像" / "out" / "comp_test.npz")
    assert np.array_equal(ct["is_color"].astype(bool), is_col)
    lum = (0.114 * te_rgb[..., 0] + 0.587 * te_rgb[..., 1] + 0.299 * te_rgb[..., 2])
    dl = np.abs(lum[is_col] - ct["X"][is_col].astype(np.float32)).mean(axis=(1, 2))
    info["luma_check_mean_abs_diff"] = round(float(dl.mean()), 3)
    assert dl.mean() < 3.0, "te_rgb order/geometry differs from V20 comp_test"
    # 測試 COLOR 的 (m, s) 統計
    ci = np.where(is_col)[0]
    idx_te, dist_te = invert(te_rgb[ci])
    info["test_invert_dist_median_p90"] = [round(float(v), 2) for v in np.percentile(dist_te, [50, 90])]
    te_m = np.median(idx_te.reshape(len(ci), -1), 1).astype(np.float32)
    rs = np.array([rstd(x) for x in idx_te], np.float32)
    te_s = np.zeros(len(ci), np.float32)
    for f in np.unique(frame[ci]):
        msk = frame[ci] == f
        te_s[msk] = max(float(np.median(rs[msk])), 0.5)
    info["test_m_pct_5_50_95"] = [round(float(v), 1) for v in np.percentile(te_m, [5, 50, 95])]
    info["test_s_pct_5_50_95"] = [round(float(v), 2) for v in np.percentile(te_s, [5, 50, 95])]
    # 外部：ism、suas 用 ext23 的灰階；pvf 重新讀原圖換回索引
    E = np.load(OUT / "ext23.npz")
    src_all, y_all = E["src"], E["y"].astype(np.int64)
    Z, Y, S = [], [], []
    for nm in ("ism", "suas"):
        m = src_all == nm
        X = E["X"][m].astype(np.float32)
        Z.append((X - np.median(X.reshape(len(X), -1), 1)[:, None, None]) / E["s"][m][:, None, None]); Y.append(y_all[m]); S += [nm] * int(m.sum())
    pv_idx, pv_y, pv_d = [], [], []
    for split in ("train", "test"):
        for d in sorted((PVF / split).iterdir()):
            name = d.name[2:].strip()
            for f in sorted(d.glob("*.*")):
                im = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_UNCHANGED)
                if im is None:
                    continue
                if im.ndim == 2:
                    im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
                if im.shape[2] == 4:
                    im = im[:, :, :3]
                if im.shape[1] > im.shape[0]:
                    im = np.rot90(im).copy()
                ix, dd = invert(im)
                pv_idx.append(cv2.resize(ix, (24, 40), interpolation=cv2.INTER_AREA)); pv_y.append(int(name != "healthy panel")); pv_d.append(float(np.median(dd)))
    pv_idx = np.stack(pv_idx).astype(np.float32); pv_y = np.array(pv_y, np.int64)
    assert np.array_equal(pv_y, y_all[src_all == "pvf"]), "PVF order differs from ext23"
    s_pvf = max(float(np.median([rstd(x) for x in pv_idx])), 0.5)
    info["pvf_invert_dist_median_of_images_p50_p90"] = [round(float(v), 2) for v in np.percentile(pv_d, [50, 90])]
    info["pvf_s_index"] = round(s_pvf, 3)
    Z.append((pv_idx - np.median(pv_idx.reshape(len(pv_idx), -1), 1)[:, None, None]) / s_pvf); Y.append(pv_y); S += ["pvf"] * len(pv_y)
    ext_z = np.concatenate(Z).astype(np.float16); ext_y = np.concatenate(Y); ext_src = np.array(S)
    info["ext"] = {nm: {"n": int((ext_src == nm).sum()), "anomaly": int(ext_y[ext_src == nm].sum())} for nm in ("ism", "suas", "pvf")}
    np.savez_compressed(OUT / "color23.npz", te_rgb=te_rgb, is_col=is_col, col_idx=ci, te_m=te_m, te_s=te_s,
                        ext_z=ext_z, ext_y=ext_y, ext_src=ext_src)
    (OUT / "color23_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=1))
    # 確認圖：每列 12 張。列 1 = 真實測試 COLOR；列 2–7 = ism／suas／pvf 的正常、異常（隨機抽真實 (m, s) 上色）
    rng = np.random.default_rng(0)
    rows = [np.hstack([te_rgb[j] for j in rng.choice(ci, 12, replace=False)])]
    for nm in ("ism", "suas", "pvf"):
        for lab in (0, 1):
            ids = rng.choice(np.where((ext_src == nm) & (ext_y == lab))[0], 12, replace=False)
            js = rng.integers(0, len(ci), 12)
            rows.append(np.hstack([recolor_np(ext_z[i].astype(np.float32), te_m[j], te_s[j]) for i, j in zip(ids, js)]))
    mont = cv2.resize(np.vstack(rows), None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
    cv2.imencode(".png", mont)[1].tofile(str(OUT / "color23_montage.png"))


if __name__ == "__main__":
    main()
