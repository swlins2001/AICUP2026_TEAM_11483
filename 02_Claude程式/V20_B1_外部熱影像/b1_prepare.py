"""B1 步驟 2：把外部資料與比賽模組整理成同一種 24×40 直式灰階切圖（只讀，輸出到 out/）。

外部（InfraredSolarModules）：20,000 張 8-bit 灰階、寬 24 × 高 40，12 類。
比賽模組（和 Gemini v7 的 warp_portrait 同樣的拉正方式：minAreaRect 長邊朝上下，shrink 1.0）：
  - 訓練 IR：26,617 片（Gemini V1 OOF 多邊形，標籤 y_anom，組別 row_groups）— zero-shot 驗證用，模型完全沒看過
  - 測試 IR：26,733 片（Gemini V1 測試多邊形）；COLOR 影格用亮度 Y（鐵虹色帶亮度隨溫度單調），MONO 用灰階
  先拉正成 48×80，再用 INTER_AREA 縮成 24×40。
正規化（在看任何結果之前定好；訓練與推論都用同一套）：
  x = (切圖 − 切圖中位數) / s
  外部資料的 s = 全部外部影像「逐張穩健標準差（IQR/1.349）」的中位數（整個資料集一個值）
  比賽資料的 s = 同一張影格所有模組逐片穩健標準差的中位數（每張影格一個值；大多數模組正常，所以 s ≈ 正常模組的紋理強度）
  這樣保留「比同影格正常模組亮多少」的資訊；兩個領域的增益差異靠訓練時的隨機對比縮放（×0.6–1.6）吸收。
輸出：out/ext.npz、out/comp_train.npz、out/comp_test.npz、out/montage.png（只供確認框法）
執行：python -I b1_prepare.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "V19_自我一致性檢查"))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

import v19_common as C  # noqa: E402

EXT_ROOT = HERE / "external" / "InfraredSolarModules" / "extracted" / "InfraredSolarModules"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
CLASSES = ["No-Anomaly", "Cell", "Cell-Multi", "Cracking", "Hot-Spot", "Hot-Spot-Multi", "Diode", "Diode-Multi",
           "Offline-Module", "Shadowing", "Soiling", "Vegetation"]
OW, OH = 24, 40
DST = np.array([[0, 0], [2 * OW - 1, 0], [2 * OW - 1, 2 * OH - 1], [0, 2 * OH - 1]], np.float32)


def robust_std(a: np.ndarray) -> float:
    q1, q3 = np.percentile(a, [25, 75])
    return float((q3 - q1) / 1.349)


def portrait_box(poly) -> np.ndarray:
    """與 v7_build_tarc.warp_portrait 相同的角點排序（shrink=1.0）。"""
    pts = np.asarray(poly, np.float32)
    if len(pts) == 2:
        (a, b), (c, d) = pts
        pts = np.array([[a, b], [c, b], [c, d], [a, d]], np.float32)
    box = cv2.boxPoints(cv2.minAreaRect(pts)).astype(np.float32)
    if np.linalg.norm(box[1] - box[0]) > np.linalg.norm(box[2] - box[1]):
        box = np.roll(box, -1, axis=0)
    if (box[0, 1] + box[1, 1]) > (box[2, 1] + box[3, 1]):
        box = np.roll(box, 2, axis=0)
    if box[0, 0] > box[1, 0]:
        box = box[[1, 0, 3, 2]]
    return box


def crop(gray: np.ndarray, poly) -> np.ndarray:
    M = cv2.getPerspectiveTransform(portrait_box(poly), DST)
    w = cv2.warpPerspective(gray, M, (2 * OW, 2 * OH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cv2.resize(w, (OW, OH), interpolation=cv2.INTER_AREA)


def frame_crops(gray: np.ndarray, polys) -> tuple[np.ndarray, float]:
    cs = np.stack([crop(gray, p) for p in polys]).astype(np.float32) if len(polys) else np.zeros((0, OH, OW), np.float32)
    s = float(np.median([robust_std(c) for c in cs])) if len(cs) else 1.0
    return cs, max(s, 0.5)


def main():
    # 外部
    meta = json.load(open(EXT_ROOT / "module_metadata.json", encoding="utf-8"))
    ids = sorted(meta, key=int)
    X = np.stack([cv2.imdecode(np.fromfile(str(EXT_ROOT / meta[i]["image_filepath"]), np.uint8), cv2.IMREAD_GRAYSCALE) for i in ids])
    y = np.array([CLASSES.index(meta[i]["anomaly_class"]) for i in ids], np.int64)
    s_ext = float(np.median([robust_std(x.astype(np.float32)) for x in X]))
    np.savez_compressed(OUT / "ext.npz", X=X, y=y, ids=np.array(ids), classes=np.array(CLASSES), s=s_ext)
    print(f"ext: {X.shape} s_ext={s_ext:.2f}", flush=True)

    ds = C.gc.load_dataset_index()
    by_key = {m["key"]: m for m in ds["train_frames"] + ds["test_frames"]}
    pack = pickle.load(open(C.gc.ART_DIR / "features_IR_v1.pkl", "rb"))
    oof = pickle.load(open(C.gc.ART_DIR / "oof_polygons_v1.pkl", "rb"))
    # 訓練 IR
    Xs, ss, fid = [], [], []
    for fi, k in enumerate(pack["tr_keys"]):
        s0, e0 = pack["tr_slices"][k]
        assert len(oof[k]) == e0 - s0, k
        im = C.read_bgr(by_key[k]["image"])
        cs, s = frame_crops(C.luma(im), oof[k])
        Xs.append(cs); ss += [s] * len(cs); fid += [fi] * len(cs)
    Xtr = np.concatenate(Xs)
    np.savez_compressed(OUT / "comp_train.npz", X=Xtr.astype(np.float16), s=np.array(ss, np.float32), frame=np.array(fid),
                        y=pack["y_anom"].astype(np.int64), groups=np.array(pack["row_groups"]).astype(str))
    print(f"train IR: {Xtr.shape} hotspots={int(pack['y_anom'].sum())}", flush=True)
    # 測試 IR
    F = C.load_frames()
    Xs, ss, fid = [], [], []
    for fi, k in enumerate(F["keys"]):
        im = C.read_bgr(F["ir_path"][k])
        cs, s = frame_crops(C.luma(im), F["polys"][k])
        Xs.append(cs); ss += [s] * len(cs); fid += [fi] * len(cs)
    Xte = np.concatenate(Xs)
    assert len(Xte) == F["N"]
    np.savez_compressed(OUT / "comp_test.npz", X=Xte.astype(np.float16), s=np.array(ss, np.float32), frame=np.array(fid),
                        is_color=F["col_te"])
    print(f"test IR: {Xte.shape} color={int(F['col_te'].sum())}", flush=True)

    # 框法確認圖：每類外部 8 張、訓練 IR 熱斑 8 + 正常 8、測試 COLOR 8（都做同樣的正規化後顯示）
    rng = np.random.default_rng(0)
    def show(c, s):
        z = (c.astype(np.float32) - np.median(c)) / s
        return np.clip(128 + 20 * z, 0, 255).astype(np.uint8)
    rows = []
    for ci in range(len(CLASSES)):
        idx = rng.choice(np.where(y == ci)[0], 8, replace=False)
        rows.append(np.hstack([show(X[i], s_ext) for i in idx]))
    ytr = pack["y_anom"].astype(bool)
    s_tr = np.array(ss)  # placeholder (overwritten below)
    tr = np.load(OUT / "comp_train.npz")
    for msk in (ytr, ~ytr):
        idx = rng.choice(np.where(msk)[0], 8, replace=False)
        rows.append(np.hstack([show(tr["X"][i], tr["s"][i]) for i in idx]))
    te = np.load(OUT / "comp_test.npz")
    idx = rng.choice(np.where(te["is_color"])[0], 8, replace=False)
    rows.append(np.hstack([show(te["X"][i], te["s"][i]) for i in idx]))
    mont = cv2.resize(np.vstack(rows), None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    cv2.imencode(".png", mont)[1].tofile(str(OUT / "montage.png"))


if __name__ == "__main__":
    main()
