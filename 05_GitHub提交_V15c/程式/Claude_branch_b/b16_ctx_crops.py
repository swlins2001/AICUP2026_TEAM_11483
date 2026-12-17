"""Raw Ironbow context crops for every COLOR test module (row order = V7 col_idx / meta col_frames):
module quad rectified with pad=2.0 (module in the centre half, neighbours around it), 160x112 BGR uint8.
-> artifacts_b/ctx_crops_color.npy"""
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Gemini"))
import gemini_common as gc  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ART = Path(__file__).resolve().parent / "artifacts_b"
TE = ROOT / "資料/test/9_30_test_set"
meta = pickle.load(open(ROOT / "程式/Gemini/artifacts_v7/v7_tarc_meta.pkl", "rb"))
te_polys = pickle.load(open(ROOT / "程式/Gemini/artifacts_v1/test_polygons_v1.pkl", "rb"))
N = len(meta["col_idx"])
out = np.lib.format.open_memmap(ART / "ctx_crops_color.npy", mode="w+", dtype=np.uint8, shape=(N, 160, 112, 3))
for fi, k in enumerate(meta["col_frames"]):
    a, b = meta["col_slices"][k]
    im = gc.read_im(TE / k)
    assert len(te_polys[k]) == b - a, k
    for j, p in enumerate(te_polys[k]):
        out[a + j] = gc.crop_module_rectified(im, p, out_w=112, out_h=160, pad=2.0)
    if fi % 50 == 0:
        print(fi, k, flush=True)
out.flush()
print("done", out.shape)
