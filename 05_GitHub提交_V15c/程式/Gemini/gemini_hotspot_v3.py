"""v3 Hotspot module: palette-inverted thermal maps + template-residual physics features.

Domain-robust panel-level hotspot features:
  * Ironbow/Inferno false-colour IR frames are inverted to a single-channel thermal index
    using a palette curve fitted on the test images themselves (no labels used).
  * Each rectified panel is self-normalised (minus own median, / frame noise) which removes
    the strong cross-array gradient of auto-ranged false-colour frames.
  * Residual against the frame's median panel template (with 180-degree flip) removes the
    regular junction-box spots that appear on every normal panel.
"""
from __future__ import annotations

import pickle
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

import gemini_common as gc

ART3 = gc.CODE_DIR / "artifacts_v3"
ART3.mkdir(parents=True, exist_ok=True)
CW, CH = 40, 64  # rectified crop size (portrait)


# ---------------------------------------------------------------------------
# 1. Palette inversion
# ---------------------------------------------------------------------------

def is_color_frame(im: np.ndarray) -> bool:
    fg = im.max(2) > 30
    if fg.sum() < 100:
        return False
    d = im.max(2).astype(np.int16) - im.min(2).astype(np.int16)
    return float(np.quantile(d[fg], 0.9)) > 25.0


def fit_palette(color_images: list[np.ndarray]) -> np.ndarray:
    """Fit a 1-D palette curve (256 BGR points ordered cold->hot) from false-colour pixels."""
    px = []
    for im in color_images:
        m = im.max(2) > 12
        px.append(im[m][::7])
    px = np.concatenate(px).astype(np.float32)
    lum = px @ np.array([0.114, 0.587, 0.299], np.float32)
    bins = np.linspace(lum.min(), lum.max(), 129)
    curve = []
    for a, b in zip(bins[:-1], bins[1:]):
        sel = (lum >= a) & (lum < b)
        if sel.sum() >= 20:
            curve.append(np.median(px[sel], 0))
    curve = np.array([[0, 0, 0]] + curve, np.float32)
    lab = cv2.cvtColor(np.clip(curve, 0, 255).astype(np.uint8)[None], cv2.COLOR_BGR2LAB)[0].astype(np.float32)
    seg = np.linalg.norm(np.diff(lab, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    s /= s[-1]
    dense_s = np.linspace(0, 1, 256)
    pal = np.stack([np.interp(dense_s, s, curve[:, c]) for c in range(3)], 1)
    return pal.astype(np.float32)


def invert_palette(im: np.ndarray, pal: np.ndarray) -> np.ndarray:
    """Map each BGR pixel to its nearest palette index (0..255) via a 32^3 lookup cube."""
    cube = _palette_cube(pal)
    q = (im >> 3).astype(np.int32)
    return cube[q[..., 0], q[..., 1], q[..., 2]].astype(np.float32)


_CUBE_CACHE: dict[int, np.ndarray] = {}


def _palette_cube(pal: np.ndarray) -> np.ndarray:
    key = id(pal)
    if key in _CUBE_CACHE:
        return _CUBE_CACHE[key]
    g = (np.arange(32, dtype=np.float32) * 8 + 4)
    B, G, R = np.meshgrid(g, g, g, indexing="ij")
    cols = np.stack([B, G, R], -1).reshape(-1, 3)
    idx = np.empty(len(cols), np.uint8)
    for s in range(0, len(cols), 4096):
        d = ((cols[s:s + 4096, None, :] - pal[None]) ** 2).sum(-1)
        idx[s:s + 4096] = d.argmin(1)
    cube = idx.reshape(32, 32, 32)
    _CUBE_CACHE[key] = cube
    return cube


def thermal_image(im: np.ndarray, pal: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, bool]:
    col = is_color_frame(im)
    fg = im.max(2) > 6
    if col and pal is not None:
        t = invert_palette(im, pal)
    else:
        t = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return t, fg, col


# ---------------------------------------------------------------------------
# 2. Panel residual features
# ---------------------------------------------------------------------------

FEAT_NAMES = [
    "r_p99", "r_p995", "r_max", "r_top5", "f_gt2", "f_gt3", "f_gt5",
    "cc_area", "cc_h", "cc_w", "cc_fill", "cc_peak", "n_cc3",
    "s_p99", "s_max", "s_top5", "sf_gt3",
    "med_z_frame", "med_z_knn", "iqr_ratio", "rel_std",
    "col_max_r", "row_max_r", "cell_max",
    "log_n", "valid_frac",
]


def _rect(t: np.ndarray, fg: np.ndarray, pts: Any) -> tuple[np.ndarray, np.ndarray, float]:
    q = gc.polygon_quad(pts)
    c = q.mean(0)
    q = c + (q - c) * 0.94  # shrink a little to avoid frame/border pixels
    dst = np.array([[0, 0], [CW - 1, 0], [CW - 1, CH - 1], [0, CH - 1]], np.float32)
    M = cv2.getPerspectiveTransform(q.astype(np.float32), dst)
    cr = cv2.warpPerspective(t, M, (CW, CH), flags=cv2.INTER_AREA if cv2.contourArea(q) > CW * CH else cv2.INTER_LINEAR)
    vm = cv2.warpPerspective(fg.astype(np.float32), M, (CW, CH), flags=cv2.INTER_LINEAR) > 0.6
    return cr, vm, float(cv2.contourArea(q))


def frame_features(t: np.ndarray, fg: np.ndarray, polys: list) -> tuple[np.ndarray, np.ndarray]:
    n = len(polys)
    F = np.zeros((n, len(FEAT_NAMES)), np.float32)
    crops = np.zeros((n, CH, CW), np.float32)
    if n == 0:
        return F, crops
    raw = np.zeros((n, CH, CW), np.float32)
    valid = np.zeros((n, CH, CW), bool)
    areas = np.zeros(n, np.float32)
    centers = np.zeros((n, 2), np.float32)
    meds = np.zeros(n, np.float32)
    iqrs = np.zeros(n, np.float32)
    for i, p in enumerate(polys):
        cr, vm, a = _rect(t, fg, p)
        if vm.sum() < 0.3 * vm.size:
            vm[:] = True
        raw[i], valid[i], areas[i] = cr, vm, a
        centers[i] = np.asarray(p, np.float32).mean(0)
        v = cr[vm]
        meds[i] = np.median(v)
        q1, q3 = np.percentile(v, [25, 75])
        iqrs[i] = q3 - q1
    # frame noise level: median within-panel IQR (robust), floored
    sig = max(float(np.median(iqrs)) / 1.35, 1.0)
    for i in range(n):
        crops[i] = np.where(valid[i], (raw[i] - meds[i]) / sig, 0.0)
    if n >= 3:
        tmpl = np.median(crops, 0)
        tmpl_r = tmpl[::-1, ::-1]
    else:
        tmpl = np.zeros((CH, CW), np.float32)
        tmpl_r = tmpl
    # frame-level panel medians
    fm_med = float(np.median(meds))
    fm_spread = max(float(np.median(np.abs(meds - fm_med))) * 1.4826, sig * 0.5, 1e-3)
    if n >= 2:
        d = np.linalg.norm(centers[:, None] - centers[None], axis=2)
        np.fill_diagonal(d, np.inf)
        knn = np.argsort(d, 1)[:, : min(6, n - 1)]
    else:
        knn = None
    log_n = np.log1p(n)
    for i in range(n):
        c = crops[i]
        r1 = c - tmpl
        r2 = c - tmpl_r
        r = r1 if np.abs(r1).mean() <= np.abs(r2).mean() else r2
        r = np.where(valid[i], r, 0.0)
        r_s = cv2.GaussianBlur(r, (3, 3), 0.8)
        v = r_s[valid[i]]
        s = cv2.GaussianBlur(c, (3, 3), 0.8)[valid[i]]
        p99, p995, mx = np.percentile(v, [99, 99.5, 100])
        top5 = float(np.mean(np.sort(v)[-max(3, len(v) // 20):]))
        m3 = (r_s > 3.0) & valid[i]
        ncc, lab, stats, _ = cv2.connectedComponentsWithStats(m3.astype(np.uint8), connectivity=8)
        if ncc > 1:
            j = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            ca = stats[j, cv2.CC_STAT_AREA] / float(CW * CH)
            ch_ = stats[j, cv2.CC_STAT_HEIGHT] / float(CH)
            cw_ = stats[j, cv2.CC_STAT_WIDTH] / float(CW)
            cfill = stats[j, cv2.CC_STAT_AREA] / max(stats[j, cv2.CC_STAT_HEIGHT] * stats[j, cv2.CC_STAT_WIDTH], 1)
            cpk = float(r_s[lab == j].max())
        else:
            ca = ch_ = cw_ = cfill = cpk = 0.0
        colm = float(np.max(np.mean(np.where(valid[i], r_s, 0.0), 0)))
        rowm = float(np.max(np.mean(np.where(valid[i], r_s, 0.0), 1)))
        cellm = float(cv2.resize(r_s, (6, 10), interpolation=cv2.INTER_AREA).max())
        if knn is not None:
            nm = float(np.median(meds[knn[i]]))
            med_knn = (meds[i] - nm) / max(fm_spread, sig * 0.5)
        else:
            med_knn = 0.0
        F[i] = [
            p99, p995, mx, top5, (v > 2).mean(), (v > 3).mean(), (v > 5).mean(),
            ca, ch_, cw_, cfill, cpk, ncc - 1,
            np.percentile(s, 99), s.max(), float(np.mean(np.sort(s)[-max(3, len(s) // 20):])), (s > 3).mean(),
            (meds[i] - fm_med) / fm_spread, med_knn, iqrs[i] / max(np.median(iqrs), 1e-3), float(np.std(v)),
            colm, rowm, cellm, log_n, valid[i].mean(),
        ]
    return F, crops


def _proc(args):
    path, polys, pal = args
    im = gc.read_im(path)
    t, fg, col = thermal_image(im, pal)
    F, crops = frame_features(t, fg, polys)
    return F, crops.astype(np.float16), col


def build_features(refresh: bool = False, workers: int = 8) -> dict[str, Any]:
    out_path = ART3 / "hotspot_feats_v3.pkl"
    if out_path.exists() and not refresh:
        with out_path.open("rb") as f:
            return pickle.load(f)
    ds = gc.load_dataset_index()
    with (gc.ART_DIR / "features_IR_v1.pkl").open("rb") as f:
        pack = pickle.load(f)
    with (gc.ART_DIR / "oof_polygons_v1.pkl").open("rb") as f:
        oof_polys = pickle.load(f)
    with (gc.ART_DIR / "test_polygons_v1.pkl").open("rb") as f:
        te_polys = pickle.load(f)
    by_key = {m["key"]: m for m in ds["train_frames"] + ds["test_frames"]}

    # palette from test false-colour frames (unsupervised; images only)
    col_ims = []
    for k in pack["te_keys"]:
        im = gc.read_im(by_key[k]["image"])
        if is_color_frame(im):
            col_ims.append(im)
    pal = fit_palette(col_ims[::4]) if col_ims else None
    gc.log(f"palette fitted on {len(col_ims)} colour frames")
    _palette_cube(pal) if pal is not None else None

    res = {"pal": pal, "feat_names": FEAT_NAMES}
    for split, keys, slices, polys_d, nrows in (
        ("tr", pack["tr_keys"], pack["tr_slices"], oof_polys, len(pack["X_tr"])),
        ("te", pack["te_keys"], pack["te_slices"], te_polys, len(pack["X_te"])),
    ):
        F = np.zeros((nrows, len(FEAT_NAMES)), np.float32)
        C = np.zeros((nrows, CH, CW), np.float16)
        col_flag = np.zeros(nrows, bool)
        jobs = []
        for k in keys:
            s, e = slices[k]
            pl = polys_d[k]
            assert len(pl) == e - s, (k, len(pl), e - s)
            jobs.append((by_key[k]["image"], pl, pal))
        with ThreadPoolExecutor(workers) as ex:
            for k, (Fi, Ci, col) in zip(keys, ex.map(_proc, jobs)):
                s, e = slices[k]
                if e > s:
                    F[s:e], C[s:e], col_flag[s:e] = Fi, Ci, col
        res[f"F_{split}"], res[f"C_{split}"], res[f"col_{split}"] = F, C, col_flag
        gc.log(f"{split}: {nrows} panels, colour panels {int(col_flag.sum())}")
    with out_path.open("wb") as f:
        pickle.dump(res, f, protocol=pickle.HIGHEST_PROTOCOL)
    return res


if __name__ == "__main__":
    r = build_features(refresh=True)
    print({k: getattr(v, "shape", None) for k, v in r.items()})
