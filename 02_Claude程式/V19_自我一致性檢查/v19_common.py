"""V19 共用載入（只讀）：Gemini artifacts、測試影像路徑、V15c 熱斑遮罩。不寫入任何既有資料夾。"""
from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import cv2  # noqa: E402
import numpy as np  # noqa: E402

try:  # numpy 2.x pickle -> numpy 1.26 shim (same as Gemini code)
    import numpy._core.numeric  # noqa: F401
except ImportError:
    sys.modules["numpy._core"] = np.core
    sys.modules["numpy._core.numeric"] = np.core.numeric
    sys.modules["numpy._core.multiarray"] = np.core.multiarray
    if getattr(np.core, "umath", None) is not None:
        sys.modules["numpy._core.umath"] = np.core.umath

ROOT = Path(__file__).resolve().parents[2]
GEM = ROOT / "05_GitHub提交_V15c" / "程式" / "Gemini"
V19 = Path(__file__).resolve().parent
OUT = V19 / "out"
OUT.mkdir(exist_ok=True)
if str(GEM) not in sys.path:
    sys.path.insert(0, str(GEM))
import gemini_common as gc  # noqa: E402

V15C_JSON = ROOT / "01_提交檔" / "★上傳這個" / "v15c.json"
V15C_MASK = ROOT / "02_Claude程式" / "V18_熱斑集成" / "masks" / "repro_v15c_test_mask.npy"  # bit-identical V15c repro


def load_frames() -> dict:
    """te_keys / te_slices (global polygon index), is_color per frame, polygons, image paths."""
    pack = pickle.load(open(gc.ART_DIR / "features_IR_v1.pkl", "rb"))
    v4d = pickle.load(open(GEM / "artifacts_v4" / "v4_ir_data.pkl", "rb"))
    te_polys = pickle.load(open(gc.ART_DIR / "test_polygons_v1.pkl", "rb"))
    col_te = v4d["col_te"].astype(bool)
    keys, sl = pack["te_keys"], pack["te_slices"]
    is_color = np.array([bool(col_te[sl[k][0]]) if sl[k][1] > sl[k][0] else False for k in keys])
    ds = gc.load_dataset_index()
    by_ir = {m["key"]: m["image"] for m in ds["test_frames"] if m["mod"] == "IR"}
    by_eo_frame = {m["frame"]: m["image"] for m in ds["test_frames"] if m["mod"] == "EO"}
    ir_frame = {m["key"]: m["frame"] for m in ds["test_frames"] if m["mod"] == "IR"}
    for k in keys:
        assert len(te_polys[k]) == sl[k][1] - sl[k][0], k
    return {"keys": keys, "slices": sl, "is_color": is_color, "col_te": col_te, "polys": te_polys,
            "ir_path": by_ir, "eo_path": {k: by_eo_frame.get(ir_frame[k]) for k in keys}, "N": len(col_te)}


def read_bgr(path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def luma(bgr: np.ndarray) -> np.ndarray:
    b, g, r = [bgr[:, :, i].astype(np.float32) for i in range(3)]
    return 0.299 * r + 0.587 * g + 0.114 * b


def fg_mask(bgr: np.ndarray, thr: int = 18) -> np.ndarray:
    return bgr.max(axis=2) > thr


def v15c_mask() -> np.ndarray:
    return np.load(V15C_MASK).astype(bool)
