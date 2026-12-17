"""Module-instance segmentation (boundary-aware U-Net) for EO / IR frames.
Targets from train GT polygons (all shapes = modules):
  ch0 fg   = union of module polygons
  ch1 core = each module shrunk to CORE x its size around its centre (separates touching modules)
  ch2 edge = module outlines (thickness EDGE px) - the seams between adjacent modules
Encoder efficientnet_b0 (cached timm weights), 4-fold leave-group-out (same groups as the Gemini LOGO folds).
After each fold: held-out frames are predicted (flip TTA) and stored at half resolution in
artifacts_b/seg_<MOD>_oof.npy (uint8, N x H/2 x W/2 x 3) for post-processing tuning.
python b17_seg_train.py <EO|IR> [iters] [folds e.g. 0123]"""
import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
TR = ROOT / "資料/Train/9_16_train_set/train"
ART = Path(__file__).resolve().parent / "artifacts_b"
LOGO_FOLD = {"G04": 0, "G06": 0, "G09": 0, "G01": 1, "G05": 1, "G08": 1, "G02": 2, "G11": 2, "G12": 2,
             "G03": 3, "G07": 3, "G10": 3}
CORE, EDGE = 0.62, 3


def frames(mod):
    grp = {r["frame_id"]: r["group"] for r in csv.DictReader(open(ROOT / "資料/test/SolarDefectDataset_supplement/train_groups.csv", encoding="utf-8"))}
    out = []
    for f in sorted((TR / mod / "label").glob("*.json")):
        d = json.load(open(f, encoding="utf-8"))
        polys = [np.array(s["points"], np.float32) for s in d["shapes"]]
        out.append({"img": TR / mod / "image" / (f.stem + ".jpg"), "polys": polys, "fold": LOGO_FOLD[grp[f.stem]]})
    return out


def read(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def targets(shape, polys):
    h, w = shape
    fg = np.zeros((h, w), np.uint8)
    core = np.zeros((h, w), np.uint8)
    edge = np.zeros((h, w), np.uint8)
    for p in polys:
        if len(p) < 3:
            continue
        q = np.round(p).astype(np.int32)
        cv2.fillPoly(fg, [q], 1)
        c = p.mean(0)
        cv2.fillPoly(core, [np.round(c + CORE * (p - c)).astype(np.int32)], 1)
        cv2.polylines(edge, [q], True, 1, EDGE)
    return np.stack([fg, core, edge], 0)


class Net(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.enc = timm.create_model("efficientnet_b0.ra_in1k", features_only=True, pretrained=pretrained)
        ch = self.enc.feature_info.channels()  # 16,24,40,112,320 @ /2../32
        dec = [192, 128, 64, 48]
        self.ups = nn.ModuleList()
        cin = ch[-1]
        for skip, d in zip(ch[-2::-1], dec):
            self.ups.append(nn.Sequential(nn.Conv2d(cin + skip, d, 3, padding=1, bias=False), nn.BatchNorm2d(d), nn.ReLU(inplace=True),
                                          nn.Conv2d(d, d, 3, padding=1, bias=False), nn.BatchNorm2d(d), nn.ReLU(inplace=True)))
            cin = d
        self.head = nn.Sequential(nn.Conv2d(cin + 3, 32, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(32, 3, 1))

    def forward(self, x):
        fs = self.enc(x)
        y = fs[-1]
        for up, s in zip(self.ups, fs[-2::-1]):
            y = F.interpolate(y, size=s.shape[-2:], mode="bilinear", align_corners=False)
            y = up(torch.cat([y, s], 1))
        y = F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(torch.cat([y, x], 1))


MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


def prep(im):  # BGR uint8 -> normalised RGB CHW float32
    # contiguous CHW: a transposed (channels-last strided) input makes the whole net ~6x slower
    return np.ascontiguousarray(((im[:, :, ::-1].astype(np.float32) - MEAN) / STD).transpose(2, 0, 1))


def sample(fr, crop, up):
    im = read(fr["img"])
    polys = [p * up for p in fr["polys"]]
    if up != 1:
        im = cv2.resize(im, None, fx=up, fy=up, interpolation=cv2.INTER_LINEAR)
    s = np.random.uniform(0.7, 1.3)
    im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    polys = [p * s for p in polys]
    h, w = im.shape[:2]
    ph, pw = max(crop, h), max(crop, w)
    if (ph, pw) != (h, w):
        im = cv2.copyMakeBorder(im, 0, ph - h, 0, pw - w, cv2.BORDER_CONSTANT, value=0)
    t = targets((ph, pw), polys)
    y0 = np.random.randint(0, ph - crop + 1)
    x0 = np.random.randint(0, pw - crop + 1)
    im = im[y0:y0 + crop, x0:x0 + crop]
    t = t[:, y0:y0 + crop, x0:x0 + crop]
    if np.random.rand() < 0.5:
        im, t = im[:, ::-1], t[:, :, ::-1]
    if np.random.rand() < 0.5:
        im, t = im[::-1], t[:, ::-1]
    im = np.clip(im.astype(np.float32) * np.random.uniform(0.8, 1.2) + np.random.uniform(-15, 15), 0, 255).astype(np.uint8)
    return prep(np.ascontiguousarray(im)), np.ascontiguousarray(t)


def dice(lo, t):
    p = torch.sigmoid(lo)
    return 1 - (2 * (p * t).sum((0, 2, 3)) + 1) / (p.sum((0, 2, 3)) + t.sum((0, 2, 3)) + 1)


@torch.no_grad()
def predict(net, im, up):
    """full-frame prediction with h-flip TTA; returns float32 3xHxW probabilities at ORIGINAL resolution"""
    h0, w0 = im.shape[:2]
    x = cv2.resize(im, None, fx=up, fy=up, interpolation=cv2.INTER_LINEAR) if up != 1 else im
    h, w = x.shape[:2]
    H, W = (h + 31) // 32 * 32, (w + 31) // 32 * 32
    x = cv2.copyMakeBorder(x, 0, H - h, 0, W - w, cv2.BORDER_CONSTANT, value=0)
    t = torch.from_numpy(prep(x))[None].cuda()
    with torch.autocast("cuda", dtype=torch.float16):
        p = torch.sigmoid(net(t)) + torch.sigmoid(net(t.flip(3))).flip(3)
    p = (p[0] / 2)[:, :h, :w].float()
    if up != 1:
        p = F.interpolate(p[None], size=(h0, w0), mode="bilinear", align_corners=False)[0]
    return p.cpu().numpy()


def main():
    torch.backends.cudnn.benchmark = True
    mod = sys.argv[1]
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
    folds = [int(c) for c in sys.argv[3]] if len(sys.argv) > 3 else [0, 1, 2, 3]
    crop, up, bs = (640, 1.0, 8) if mod == "EO" else (512, 2.0, 8)
    fr = frames(mod)
    fold = np.array([f["fold"] for f in fr])
    h0, w0 = read(fr[0]["img"]).shape[:2]
    ds = 2 if mod == "EO" else 1  # IR frames are small: keep OOF maps at full resolution
    h0, w0 = h0 * 2 // ds, w0 * 2 // ds  # (stored size = h0//2, w0//2 below)
    oof_path = ART / f"seg_{mod}_oof.npy"
    oof = np.lib.format.open_memmap(oof_path, mode="r+" if oof_path.exists() else "w+", dtype=np.uint8, shape=(len(fr), h0 // 2, w0 // 2, 3))
    for f in folds:
        t0 = time.time()
        torch.manual_seed(f)
        np.random.seed(f)
        tr = np.flatnonzero(fold != f)
        net = Net().cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=iters, pct_start=0.1)
        scaler = torch.amp.GradScaler("cuda")
        net.train()
        lsum = 0.0
        pool = ThreadPoolExecutor(6)  # cv2 releases the GIL: next batch is decoded while the GPU trains

        def nxt():
            return [pool.submit(sample, fr[i], crop, up) for i in np.random.choice(tr, bs)]
        pending = nxt()
        for it in range(iters):
            xs, ts = zip(*[q.result() for q in pending])
            pending = nxt()
            x = torch.from_numpy(np.stack(xs)).cuda()
            t = torch.from_numpy(np.stack(ts)).float().cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                lo = net(x)
            lo = lo.float()
            loss = F.binary_cross_entropy_with_logits(lo, t, pos_weight=torch.tensor([1.0, 1.0, 3.0], device="cuda").view(1, 3, 1, 1)) + dice(lo, t).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sch.step()
            lsum += loss.item()
            if (it + 1) % 250 == 0:
                print(f"fold {f} it {it+1}/{iters} loss {lsum/250:.4f} {time.time()-t0:.0f}s", flush=True)
                lsum = 0.0
        pool.shutdown(wait=True, cancel_futures=True)
        torch.save(net.state_dict(), ART / f"seg_{mod}_fold{f}.pt")
        net.eval()
        for i in np.flatnonzero(fold == f):
            p = predict(net, read(fr[i]["img"]), up)
            oof[i] = np.round(cv2.resize(p.transpose(1, 2, 0), (w0 // 2, h0 // 2), interpolation=cv2.INTER_AREA) * 255).astype(np.uint8)
        oof.flush()
        print(f"fold {f} done, oof written ({int((fold==f).sum())} frames) {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
