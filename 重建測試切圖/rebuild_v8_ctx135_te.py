r"""重建 Gemini\artifacts_v8\v8_ctx135_te.npy（測試集 IR 模組的 1.35 倍範圍切圖，26,733 × 160 × 112 × 3，uint8）。

為什麼需要：這個檔是由主辦單位的測試影像裁切而成，含影像像素；程式碼包要公開下載，所以不附這個檔，
改在 run_inference.ps1 第 0 步由測試影像重建。最終融合 v25_fuse.py 會讀它。

做法：與 05_GitHub提交_V15c\程式\Gemini\v8_hotspot\v8_build_ctx135.py 的 build_all() 第 2 段（Test IR）相同，
直接呼叫該檔的 extract_ctx135_frame()，輸入也相同（test_polygons_v1.pkl、features_IR_v1.pkl 的 te_slices、
v4_ir_data.pkl 的 col_te、v7_tarc_meta.pkl 的溫度對照表）。差別只在：不重做訓練集與合成驗證集、
不輸出稽核圖、不改寫 v8_ctx135_meta.pkl（原程式會把三者一起重做）。

與當初檔案的差異：當初的檔案是 Gemini 在另一台電腦上產生的（程式只差路徑設定）。2026/12/11 在本隊電腦重建，
SHA256 不同：約 2.6% 的像素有差異，多數只差 1 個灰階，來自 OpenCV／JPEG 解碼函式庫版本不同。最終融合只用到
COLOR 模組的核心內最高溫與外圈最高溫（v10_fuse_audit_export._precompute_col_geometry_and_bleed），16,390 個
COLOR 模組中只有 1 個的外圈最高溫差 0.06，且用重建的檔案跑完整流程，v18a／v28／v30 仍與當初上傳的檔案逐位元相同。
所以本程式只把 SHA256 比對結果印出來，不因不同而中止；是否重現以 run_inference.ps1 最後的 SHA256 比對為準。

用法：python rebuild_v8_ctx135_te.py [--out <輸出路徑>]
      預設寫到 artifacts_v8\v8_ctx135_te.npy。
需要：比賽資料已放好、05_GitHub提交_V15c\資料 連結存在（run_inference.ps1 會先建立）。不需要 GPU，約 4 分鐘。
"""
from __future__ import annotations

import argparse
import hashlib
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[1]
V8_DIR = PKG / "05_GitHub提交_V15c" / "程式" / "Gemini" / "v8_hotspot"
sys.path.insert(0, str(V8_DIR))
import v8_build_ctx135 as v8  # noqa: E402  （匯入時會一併設定 gemini_common、v7_build_tarc 的路徑）

ORIGINAL_SHA256 = "ED97085DA2987FB56F472DA649FFDA9A7CE1E19DEA303547A08F041433E9B9C5"  # 當初的檔案（Gemini 的電腦）
REBUILT_SHA256 = "2B21AAF2EC29D04D2ABF9C45E8CA62E5AD8E201C03A525184518F10E6628E750"   # 2026/12/11 本隊電腦重建


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(v8.ART8 / "v8_ctx135_te.npy"))
    out = Path(ap.parse_args().out)
    gc = v8.gc
    t0 = time.time()

    ds = gc.load_dataset_index()
    with (gc.ART_DIR / "test_polygons_v1.pkl").open("rb") as f:
        te_polys = pickle.load(f)
    with (gc.ART_DIR / "features_IR_v1.pkl").open("rb") as f:
        pack_ir = pickle.load(f)
    with (v8.ART4 / "v4_ir_data.pkl").open("rb") as f:
        v4d = pickle.load(f)
    with (v8.ART7 / "v7_tarc_meta.pkl").open("rb") as f:
        meta7 = pickle.load(f)
    with (v8.ART8 / "v8_ctx135_meta.pkl").open("rb") as f:
        disable_edge_ring = bool(pickle.load(f)["ring_edge_params"]["disabled"])

    t_tbl = meta7["t_tbl"]
    by_key = {m["key"]: m for m in ds["train_frames"] + ds["test_frames"]}
    col_te = v4d["col_te"].astype(bool)
    te_keys = pack_ir["te_keys"]
    te_slices = pack_ir["te_slices"]
    te_tens = np.empty((len(col_te), v8.H8, v8.W8, 3), dtype=np.uint8)

    n_frames = 0
    for k in te_keys:
        s, e = te_slices[k]
        if e <= s:
            continue
        is_c = bool(col_te[s])
        im = gc.read_im(by_key[k]["image"])
        fg_f = (im.max(2) > 6).astype(np.float32)
        gray = (0.299 * im[:, :, 2] + 0.587 * im[:, :, 1] + 0.114 * im[:, :, 0]).astype(np.float32)
        t_map = v8.v7bt.to_tarc_map(im, t_tbl) if is_c else gray
        u8, _ = v8.extract_ctx135_frame(
            t_map, gray, fg_f, te_polys[k], is_color_frame=is_c,
            enable_edge_ring=(is_c and not disable_edge_ring),
        )
        te_tens[s:e] = u8
        n_frames += 1

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + "_tmp.npy")
    np.save(tmp, te_tens)
    del te_tens
    os.replace(tmp, out)
    h = sha256(out)
    gc.log(f"重建 {out.name}：{n_frames} 張 IR 測試影像、{len(col_te)} 個模組切圖，{time.time() - t0:.1f} 秒")
    if h == ORIGINAL_SHA256:
        note = "與當初的檔案相同"
    elif h == REBUILT_SHA256:
        note = "與本隊 2026/12/11 重建的檔案相同（與當初的檔案有少量像素差異，見檔頭說明）"
    else:
        note = "與兩份紀錄都不同（函式庫版本不同所致；是否重現以最後的提交檔 SHA256 比對為準）"
    gc.log(f"SHA256 {h}  {note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
