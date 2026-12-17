r"""V23 步驟 1：把外部資料整理成和比賽模組相同的 24×40 直式單通道切圖（只讀，輸出到 out\）。

來源與二元標籤（異常 = 非正常的所有類別；正常 = 各資料集的 normal／healthy 類）：
  ism    InfraredSolarModules 20,000 張（沿用 V20_B1_外部熱影像\out\ext.npz；No-Anomaly 為正常）
  suas   sUAS 3,675 張灰階切圖（資料夾 8 = Normal；1 Cell、2 Multi-Cell、3 OC Substring、4 Open-Circuit、
         5 OC Multi-Substring、6 SC Substring、7 Short Circuit）
  pvf    PVF-10 的 PVF_10_110x60（已拉正、偽彩）5,579 張，轉成亮度 Y（和 COLOR 測試圖同樣處理）；healthy panel 為正常
  mavic  Mavic 3T 的面板框（資料集只有「面板」一類、沒有故障標註）。只取「完全在畫面內、和其他框 IoU < 0.05、
         長寬比 1.4–2.4」的框當正常樣本（假設：大多數面板正常）。
正規化同 V20：(切圖 − 中位數) / s，s = 該資料集逐張穩健標準差的中位數（每個資料集一個值）。
輸出：out\ext23.npz（X uint8、y 二元、src、cls 細類名稱、s 每張的 s）
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
EXT = HERE / "external"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
V20 = HERE.parent / "V20_B1_外部熱影像" / "out" / "ext.npz"
OW, OH = 24, 40
SUAS_CLS = {"1": "Cell", "2": "Multi-Cell", "3": "OC-Substring", "4": "Open-Circuit", "5": "OC-Multi-Substring",
            "6": "SC-Substring", "7": "Short-Circuit", "8": "Normal"}


def rstd(a):
    q1, q3 = np.percentile(a, [25, 75])
    return float((q3 - q1) / 1.349)


def to_gray(im):
    if im.ndim == 2:
        return im
    b, g, r = [im[:, :, i].astype(np.float32) for i in range(3)]
    return np.clip(0.299 * r + 0.587 * g + 0.114 * b, 0, 255).astype(np.uint8)


def portrait(g):
    return np.rot90(g).copy() if g.shape[1] > g.shape[0] else g


def rd(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_UNCHANGED)


def main():
    Xs, ys, srcs, clss = [], [], [], []
    E = np.load(V20)
    classes = list(E["classes"])
    Xs.append(E["X"]); ys.append((E["y"] != 0).astype(np.int64)); srcs += ["ism"] * len(E["y"]); clss += [classes[i] for i in E["y"]]
    # sUAS
    base = EXT / "suas" / "extracted" / "PV_Fault_Classification_Dataset"
    for d in sorted(base.iterdir()):
        for f in sorted(d.glob("*.*")):
            g = portrait(to_gray(rd(f)))
            Xs.append(cv2.resize(g, (OW, OH), interpolation=cv2.INTER_AREA)[None]); ys.append(np.array([int(d.name != "8")]))
            srcs.append("suas"); clss.append(SUAS_CLS[d.name])
    # PVF-10（110x60，train 與 test 都用）
    base = EXT / "pvf10" / "extracted" / "PVF-10" / "PVF_10_110x60"
    for split in ("train", "test"):
        for d in sorted((base / split).iterdir()):
            name = d.name[2:].strip()
            for f in sorted(d.glob("*.*")):
                im = rd(f)
                if im is None:
                    continue
                if im.ndim == 3 and im.shape[2] == 4:
                    im = im[:, :, :3]
                g = portrait(to_gray(im))
                Xs.append(cv2.resize(g, (OW, OH), interpolation=cv2.INTER_AREA)[None]); ys.append(np.array([int(name != "healthy panel")]))
                srcs.append("pvf"); clss.append(name)
    # Mavic 3T 正常面板
    base = EXT / "mavic3t" / "extracted" / "Thermal PV Panel Detection Dataset for UAV Inspection"
    n_box = n_keep = 0
    for split in ("train", "val", "test"):
        for ip in sorted((base / split / "images").glob("*.jpg")):
            lp = base / split / "labels" / (ip.stem + ".txt")
            if not lp.exists():
                continue
            g = to_gray(rd(ip)); H, W = g.shape[:2]
            bx = []
            for l in lp.read_text().splitlines():
                r = l.split()
                if len(r) != 5:
                    continue
                x, y, w, h = np.array(list(map(float, r[1:]))) * [W, H, W, H]
                bx.append((x - w / 2, y - h / 2, x + w / 2, y + h / 2))
            bx = np.array(bx)
            n_box += len(bx)
            for i, (x0, y0, x1, y1) in enumerate(bx):
                w, h = x1 - x0, y1 - y0
                if x0 < 0 or y0 < 0 or x1 > W or y1 > H or not (1.4 <= max(w, h) / max(min(w, h), 1e-3) <= 2.4):
                    continue
                ix0 = np.maximum(bx[:, 0], x0); iy0 = np.maximum(bx[:, 1], y0); ix1 = np.minimum(bx[:, 2], x1); iy1 = np.minimum(bx[:, 3], y1)
                inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
                iou = inter / (w * h + (bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1]) - inter)
                iou[i] = 0
                if iou.max() >= 0.05:
                    continue
                c = portrait(g[int(round(y0)):int(round(y1)), int(round(x0)):int(round(x1))])
                if c.shape[0] < 12 or c.shape[1] < 8:
                    continue
                Xs.append(cv2.resize(c, (OW, OH), interpolation=cv2.INTER_AREA)[None]); ys.append(np.array([0]))
                srcs.append("mavic"); clss.append("panel"); n_keep += 1
    X = np.concatenate(Xs).astype(np.uint8); y = np.concatenate(ys).astype(np.int64)
    src = np.array(srcs); cls = np.array(clss)
    s = np.zeros(len(y), np.float32)
    info = {"mavic_boxes": n_box, "mavic_kept": n_keep}
    for nm in ("ism", "suas", "pvf", "mavic"):
        m = src == nm
        s_nm = float(np.median([rstd(x.astype(np.float32)) for x in X[m]])) if m.any() else 1.0
        s[m] = max(s_nm, 0.5)
        info[nm] = {"n": int(m.sum()), "anomaly": int(y[m].sum()), "s": round(s_nm, 3)}
    np.savez_compressed(OUT / "ext23.npz", X=X, y=y, src=src, cls=cls, s=s)
    (OUT / "ext23_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
