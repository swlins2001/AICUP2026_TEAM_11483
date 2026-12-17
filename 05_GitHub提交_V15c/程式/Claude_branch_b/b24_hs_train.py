"""Full-frame hotspot model for IR: the b17 boundary-aware U-Net with a 4th output = hotspot-module mask.
Trained on the grey train IR frames (all GT modules -> fg/core/edge, hotspot GT modules -> ch3) with strong contrast
augmentation (gamma / gain / saturation of the hot end), because test COLOR frames are mapped back to grey with the
empirical palette (b23_palette.to_gray) and are more saturated than the train frames.
4-fold leave-group-out (b17 folds). For every held-out GT module the hotspot probability statistics are stored:
artifacts_b/hs_oof.pkl = list of dict(frame, group, label, mean, p90, max).
Models: artifacts_b/hs_IR_fold{f}.pt
python b24_hs_train.py [iters] [folds]"""
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import csv
import json
from b17_seg_train import ART, ROOT, TR, LOGO_FOLD, Net, dice, prep, read, targets

HS_POS_W = 4.0


class HNet(Net):
    def __init__(self, pretrained=True):
        super().__init__(pretrained)
        self.head = nn.Sequential(nn.Conv2d(48 + 3, 32, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(32, 4, 1))


def frames():
    grp = {r["frame_id"]: r["group"] for r in csv.DictReader(open(ROOT / "資料/test/SolarDefectDataset_supplement/train_groups.csv", encoding="utf-8"))}
    out = []
    for f in sorted((TR / "IR/label").glob("*.json")):
        d = json.load(open(f, encoding="utf-8"))
        sh = [s for s in d["shapes"] if len(s["points"]) >= 3]
        out.append({"img": TR / "IR/image" / (f.stem + ".jpg"), "polys": [np.array(s["points"], np.float32) for s in sh],
                    "hs": [s["label"] == "hotspot" for s in sh], "group": grp[f.stem], "fold": LOGO_FOLD[grp[f.stem]]})
    return out


def tgt(shape, polys, hs):
    t = targets(shape, polys)
    h = np.zeros(shape, np.uint8)
    for p, is_hs in zip(polys, hs):
        if is_hs:
            cv2.fillPoly(h, [np.round(p).astype(np.int32)], 1)
    return np.concatenate([t, h[None]], 0)


def photometric(im):
    """grey frame augmentation: random gamma + gain with clipping (simulates the saturated COLOR frames)"""
    x = im.astype(np.float32) / 255
    m = im.max(2) > 20
    x = x ** np.random.uniform(0.6, 1.4)
    x = x * np.random.uniform(0.85, 1.5) + np.random.uniform(-0.1, 0.1)
    x = np.clip(x, 0, 1)
    if np.random.rand() < 0.5:  # palette quantisation / jpeg-like noise
        x = x + np.random.normal(0, 0.01, x.shape[:2])[:, :, None]
    x = np.clip(x, 0, 1)
    out = np.round(x * 255).astype(np.uint8)
    out[~m] = 0
    return out


def sample(fr, crop=512, up=2.0):
    im = read(fr["img"])
    polys = [p * up for p in fr["polys"]]
    im = cv2.resize(im, None, fx=up, fy=up, interpolation=cv2.INTER_LINEAR)
    s = np.random.uniform(0.6, 1.3)
    im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    polys = [p * s for p in polys]
    h, w = im.shape[:2]
    ph, pw = max(crop, h), max(crop, w)
    if (ph, pw) != (h, w):
        im = cv2.copyMakeBorder(im, 0, ph - h, 0, pw - w, cv2.BORDER_CONSTANT, value=0)
    t = tgt((ph, pw), polys, fr["hs"])
    # crop: half of the time centred near a hotspot module if there is one
    hsidx = [i for i, v in enumerate(fr["hs"]) if v]
    if hsidx and np.random.rand() < 0.6:
        c = polys[np.random.choice(hsidx)].mean(0)
        x0 = int(np.clip(c[0] - crop / 2 + np.random.uniform(-crop / 3, crop / 3), 0, pw - crop))
        y0 = int(np.clip(c[1] - crop / 2 + np.random.uniform(-crop / 3, crop / 3), 0, ph - crop))
    else:
        y0 = np.random.randint(0, ph - crop + 1)
        x0 = np.random.randint(0, pw - crop + 1)
    im = im[y0:y0 + crop, x0:x0 + crop]
    t = t[:, y0:y0 + crop, x0:x0 + crop]
    if np.random.rand() < 0.5:
        im, t = im[:, ::-1], t[:, :, ::-1]
    if np.random.rand() < 0.5:
        im, t = im[::-1], t[:, ::-1]
    if np.random.rand() < 0.3:
        im, t = np.ascontiguousarray(im.transpose(1, 0, 2)), np.ascontiguousarray(t.transpose(0, 2, 1))
    im = photometric(np.ascontiguousarray(im))
    return prep(im), np.ascontiguousarray(t)


@torch.no_grad()
def predict4(net, im, up=2.0):
    h0, w0 = im.shape[:2]
    x = cv2.resize(im, None, fx=up, fy=up, interpolation=cv2.INTER_LINEAR)
    h, w = x.shape[:2]
    H, W = (h + 31) // 32 * 32, (w + 31) // 32 * 32
    x = cv2.copyMakeBorder(x, 0, H - h, 0, W - w, cv2.BORDER_CONSTANT, value=0)
    t = torch.from_numpy(prep(x))[None].cuda()
    with torch.autocast("cuda", dtype=torch.float16):
        p = torch.sigmoid(net(t)) + torch.sigmoid(net(t.flip(3))).flip(3) + torch.sigmoid(net(t.flip(2))).flip(2)
    p = (p[0] / 3)[:, :h, :w].float()
    p = F.interpolate(p[None], size=(h0, w0), mode="bilinear", align_corners=False)[0]
    return p.cpu().numpy()


def module_stats(hp, poly):
    m = np.zeros(hp.shape, np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(poly)).astype(np.int32)], 1)
    m = cv2.erode(m, np.ones((3, 3), np.uint8))
    v = hp[m > 0]
    if v.size == 0:
        return 0.0, 0.0, 0.0
    return float(v.mean()), float(np.percentile(v, 90)), float(v.max())


def main():
    torch.backends.cudnn.benchmark = True
    iters = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    folds = [int(c) for c in sys.argv[2]] if len(sys.argv) > 2 else [0, 1, 2, 3]
    fr = frames()
    fold = np.array([f["fold"] for f in fr])
    has = np.array([any(f["hs"]) for f in fr])
    oof_path = ART / "hs_oof.pkl"
    recs = pickle.load(open(oof_path, "rb")) if oof_path.exists() else []
    recs = [r for r in recs if r["fold"] not in folds]
    bs = 8
    for f in folds:
        t0 = time.time()
        torch.manual_seed(f)
        np.random.seed(f)
        tr_pos = np.flatnonzero((fold != f) & has)
        tr_all = np.flatnonzero(fold != f)
        net = HNet().cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=iters, pct_start=0.1)
        scaler = torch.amp.GradScaler("cuda")
        pw = torch.tensor([1.0, 1.0, 3.0, HS_POS_W], device="cuda").view(1, 4, 1, 1)
        pool = ThreadPoolExecutor(6)

        def nxt():
            ids = [np.random.choice(tr_pos) if np.random.rand() < 0.6 else np.random.choice(tr_all) for _ in range(bs)]
            return [pool.submit(sample, fr[i]) for i in ids]
        pending = nxt()
        lsum = 0.0
        net.train()
        for it in range(iters):
            xs, ts = zip(*[q.result() for q in pending])
            pending = nxt()
            x = torch.from_numpy(np.stack(xs)).cuda()
            t = torch.from_numpy(np.stack(ts)).float().cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                lo = net(x)
            lo = lo.float()
            loss = F.binary_cross_entropy_with_logits(lo, t, pos_weight=pw) + dice(lo, t).mean() + dice(lo[:, 3:], t[:, 3:]).mean()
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
        torch.save(net.state_dict(), ART / f"hs_IR_fold{f}.pt")
        net.eval()
        for i in np.flatnonzero(fold == f):
            p = predict4(net, read(fr[i]["img"]))
            for poly, is_hs in zip(fr[i]["polys"], fr[i]["hs"]):
                mean, p90, mx = module_stats(p[3], poly)
                recs.append({"frame": fr[i]["img"].stem, "group": fr[i]["group"], "fold": f, "hs": is_hs,
                             "mean": mean, "p90": p90, "max": mx})
        pickle.dump(recs, open(oof_path, "wb"))
        print(f"fold {f} done {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
