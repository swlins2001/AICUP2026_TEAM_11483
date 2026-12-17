"""Empirical pseudo-colour palette of the test IR COLOR frames (1-D colour curve learned from the data, initialised with
inferno) and its inverse: COLOR frame -> single-channel 'temperature index' 0..255 (replicated to 3 channels so the
grey-trained IR models can take it). Saves artifacts_b/palette_lut.npy (256x3 RGB).
python b23_palette.py   (fits LUT, writes a side-by-side check image)"""
import glob
from pathlib import Path

import cv2
import matplotlib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ART = Path(__file__).resolve().parent / "artifacts_b"
TE = ROOT / "資料/test/9_30_test_set/test/IR/image"
TR = ROOT / "資料/Train/9_16_train_set/train/IR/image"


def rd(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def is_color(im):
    m = im.max(2) > 25
    return m.any() and cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[:, :, 1][m].mean() > 40


_LUT = None
_TAB = None


def lut():
    global _LUT
    if _LUT is None:
        _LUT = np.load(ART / "palette_lut.npy").astype(np.float32)
    return _LUT


def to_gray(im):
    """BGR colour frame -> BGR grey frame (palette index); black background stays black.
    Uses a 32^3 lookup table of nearest palette index."""
    global _TAB
    if _TAB is None:
        L = lut()
        g = (np.arange(32) * 8 + 4).astype(np.float32)
        cube = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)  # RGB
        idx = np.empty(len(cube), np.uint8)
        for s in range(0, len(cube), 4096):
            d = ((cube[s:s + 4096, None] - L[None]) ** 2).sum(2)
            idx[s:s + 4096] = d.argmin(1)
        _TAB = idx.reshape(32, 32, 32)
    rgb = im[:, :, ::-1] // 8
    v = _TAB[rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]]
    v[im.max(2) < 20] = 0
    return cv2.merge([v, v, v])


def fit():
    px = []
    cols = []
    for p in sorted(TE.glob("*.jpg")):
        im = rd(p)
        if not is_color(im):
            continue
        cols.append(p)
        m = im.max(2) > 25
        px.append(im[m][::40][:, ::-1].astype(np.float32))
    px = np.concatenate(px)
    L = (matplotlib.colormaps["inferno"](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.float32)
    for it in range(6):
        idx = np.concatenate([((px[s:s + 20000, None] - L[None]) ** 2).sum(2).argmin(1) for s in range(0, len(px), 20000)])
        res = np.sqrt(((px - L[idx]) ** 2).sum(1))
        print(f"iter {it} median resid {np.median(res):.1f} p90 {np.percentile(res, 90):.1f}", flush=True)
        newL = L.copy()
        for t in range(256):
            sel = idx == t
            if sel.sum() >= 30:
                newL[t] = px[sel].mean(0)
        # keep it a smooth ordered curve
        newL = cv2.GaussianBlur(newL[None], (1, 9), 0)[0]
        L = newL
    np.save(ART / "palette_lut.npy", L)
    print("colour frames", len(cols))
    tr = sorted(TR.glob("*.jpg"))
    a = [to_gray(rd(cols[i])) for i in (0, 60, 150)]
    b = [rd(tr[i]) for i in (0, 400, 900)]
    cv2.imencode(".jpg", np.vstack([np.hstack(a), np.hstack(b)]))[1].tofile(str(ART / "palette_check.jpg"))


if __name__ == "__main__":
    fit()
