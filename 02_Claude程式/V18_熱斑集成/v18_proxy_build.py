"""V18 COLOR proxy with REAL train labels (label-neutral rendering).

Test COLOR (Ironbow) frames have no labels and the train set has no COLOR frames, so V15c's COLOR hotspot ensemble
was tuned only with unsupervised diagnostics. Here every train IR frame (grey) is rendered into the test palette
the same way for every module (no label-dependent boost, unlike Gemini's v7 ironbow val):
  T = grey, shifted per frame so its foreground median equals the pooled test-COLOR median of T_arc and scaled
  by one global factor (pooled IQR ratio test/train); colour = Gemini v7 pal_bgr[T]; background black; JPEG q=90.
Then the module crops are cut exactly like the test inputs of the COLOR students:
  ctx  : gc.crop_module_rectified(pad=2.0, 112x160)            (= b16_ctx_crops, used by ctx_* students)
  tarc : v7 to_tarc_map + warp_and_repair_tarc (128x80)        (= v7_col_tarc_tensors, used by tarc_* students)
Rows follow features_IR_v1 (train modules = V1 OOF polygons), labels y_anom, groups row_groups.
-> artifacts_v18/proxy_ctx.npy, proxy_tarc.npy, proxy_meta.pkl, proxy_check.jpg
python v18_proxy_build.py"""
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
G5 = HERE.parents[1] / "05_GitHub提交_V15c"
GEM = G5 / "程式" / "Gemini"
for p in (GEM, GEM / "v4_hotspot", GEM / "v6_hotspot", GEM / "v7_hotspot"):
    sys.path.insert(0, str(p))
import gemini_common as gc  # noqa: E402
import v7_build_tarc as v7b  # noqa: E402  (functions only; its artifacts are read, never written)

ART = HERE / "artifacts_v18"
ART.mkdir(exist_ok=True)


def main():
    ds = gc.load_dataset_index()
    by_key = {m["key"]: m for m in ds["train_frames"] + ds["test_frames"]}
    pack = pickle.load(open(GEM / "artifacts_v1/features_IR_v1.pkl", "rb"))
    oof_polys = pickle.load(open(GEM / "artifacts_v1/oof_polygons_v1.pkl", "rb"))
    m7 = pickle.load(open(GEM / "artifacts_v7/v7_tarc_meta.pkl", "rb"))
    t_tbl, pal = m7["t_tbl"], m7["pal_bgr"]
    tr_keys, tr_sl = pack["tr_keys"], pack["tr_slices"]
    N = len(pack["y_anom"])

    # pooled test-COLOR T_arc statistics (foreground)
    te_v = []
    for k in m7["col_frames"][::4]:
        T = v7b.to_tarc_map(gc.read_im(by_key[k]["image"]), t_tbl)
        te_v.append(T[T > 0][::7])
    te_v = np.concatenate(te_v)
    te_med = float(np.median(te_v)); te_iqr = float(np.subtract(*np.percentile(te_v, [75, 25])))
    tr_c = []
    for k in tr_keys[::6]:
        g = cv2.cvtColor(gc.read_im(by_key[k]["image"]), cv2.COLOR_BGR2GRAY).astype(np.float32)
        f = g[g > 12]
        if len(f):
            tr_c.append(f[::7] - np.median(f))
    tr_c = np.concatenate(tr_c)
    scale = te_iqr / max(float(np.subtract(*np.percentile(tr_c, [75, 25]))), 1.0)
    gc.log(f"test COLOR T_arc median {te_med:.1f} IQR {te_iqr:.1f} | train grey scale factor {scale:.3f}")

    ctx = np.lib.format.open_memmap(ART / "proxy_ctx.npy", mode="w+", dtype=np.uint8, shape=(N, 160, 112, 3))
    tarc = np.lib.format.open_memmap(ART / "proxy_tarc.npy", mode="w+", dtype=np.uint8, shape=(N, 128, 80, 3))
    done = np.zeros(N, bool)
    check = []
    for fi, k in enumerate(tr_keys):
        s, e = tr_sl[k]
        if e <= s:
            continue
        im = gc.read_im(by_key[k]["image"])
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
        fg = g > 12
        med = float(np.median(g[fg])) if fg.any() else 0.0
        T = np.clip(te_med + (g - med) * scale, 1, 254).astype(np.uint8)
        col = pal[T]
        col[~fg] = 0
        col = cv2.imdecode(cv2.imencode(".jpg", col, [cv2.IMWRITE_JPEG_QUALITY, 90])[1], cv2.IMREAD_COLOR)
        polys = oof_polys[k]
        assert len(polys) == e - s, k
        for j, p in enumerate(polys):
            ctx[s + j] = gc.crop_module_rectified(col, p, out_w=112, out_h=160, pad=2.0)
        Tm = v7b.to_tarc_map(col, t_tbl)
        grey = 0.299 * col[:, :, 2].astype(np.float32) + 0.587 * col[:, :, 1].astype(np.float32) + 0.114 * col[:, :, 0].astype(np.float32)
        u8, _ = v7b.warp_and_repair_tarc(Tm, grey, polys, shrink=0.94)
        tarc[s:e] = u8
        done[s:e] = True
        if fi % 150 == 0:
            gc.log(f"{fi}/{len(tr_keys)} {k}")
            if len(check) < 4:
                check.append(cv2.resize(col, (320, 256)))
    ctx.flush(); tarc.flush()
    assert done.all(), f"{(~done).sum()} rows not rendered"
    te_show = [cv2.resize(gc.read_im(by_key[k]["image"]), (320, 256)) for k in m7["col_frames"][::60][:4]]
    cv2.imencode(".jpg", np.vstack([np.hstack(check), np.hstack(te_show)]))[1].tofile(str(ART / "proxy_check.jpg"))
    pickle.dump({"y": pack["y_anom"].astype(np.int32), "groups": pack["row_groups"], "tr_keys": tr_keys, "tr_slices": tr_sl,
                 "te_med": te_med, "te_iqr": te_iqr, "scale": scale}, open(ART / "proxy_meta.pkl", "wb"))
    gc.log(f"done: {N} train modules, {int(pack['y_anom'].sum())} hotspots")


if __name__ == "__main__":
    main()
