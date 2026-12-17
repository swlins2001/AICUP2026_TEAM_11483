r"""V27 方法 1 推論（使用者 2026-12-02 決定：健全門檻沒過，仍要做測試檔）。

不重新訓練：載入 v27_train.py 存好的 models\m1_seed0.pt、m1_seed1.pt，
對測試 COLOR 原圖做 4 種翻轉平均的比賽頭 logit，2 個種子平均 → out\p27_m1_test.npy（26,733；MONO 位置 0）。
自我檢查：種子相關、和 v18a 的 Spearman 要和 train27_report.json 記錄的一致（差 < 0.005），確認載入的是同一組模型。
融合方式照 v27_train.py 檔頭事先定好的：V23_EXT w = 0.30、V24_COLOR_N = 1230，再用 v25_splice.py 以 v18a 為底組裝。
執行：python -I v27_infer.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v27_train as T  # noqa: E402  (只用常數與 predict_rgb；不執行 main)
import numpy as np  # noqa: E402
import timm  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402


def main():
    D = np.load(T.V23 / "out" / "color23.npz")
    col_idx = D["col_idx"]
    te_rgb = torch.as_tensor(D["te_rgb"][col_idx][..., ::-1].copy()).permute(0, 3, 1, 2).float() / 255.0
    seeds = []
    for s in (0, 1):
        m = timm.create_model("convnext_tiny.fb_in22k_ft_in1k", pretrained=False, num_classes=2, drop_path_rate=0.1).to(T.DEV)
        m.load_state_dict(torch.load(T.MOD / f"m1_seed{s}.pt", map_location=T.DEV, weights_only=True))
        seeds.append(T.predict_rgb(m, te_rgb))
        del m; torch.cuda.empty_cache()
    tc = np.mean(seeds, 0)
    ref = json.loads((T.OUT / "train27_report.json").read_text(encoding="utf-8"))["test"]
    V = np.load(HERE.parent / "V24_熱斑學生擴充" / "artifacts_v24" / "v18a_color_scores.npz")
    assert np.array_equal(V["col_idx"], col_idx)
    now = {"finite": bool(np.isfinite(tc).all()), "std": round(float(tc.std()), 4),
           "seed_corr": round(float(np.corrcoef(seeds[0], seeds[1])[0, 1]), 4),
           "spearman_vs_v18a_color": round(float(spearmanr(tc, V["cons_col_sub"]).correlation), 4),
           "top1230_overlap_with_v18a": int(V["sel_col_final"][np.argsort(-tc)[:1230]].sum())}
    print("report:", json.dumps(ref)); print("now   :", json.dumps(now))
    for k in ("seed_corr", "spearman_vs_v18a_color", "std"):
        assert abs(now[k] - ref[k]) < 0.005, f"{k} differs from training run"
    out = np.zeros(len(D["is_col"]), np.float64); out[col_idx] = tc
    np.save(T.OUT / "p27_m1_test.npy", out)
    print("saved", T.OUT / "p27_m1_test.npy", out.shape)


if __name__ == "__main__":
    main()
