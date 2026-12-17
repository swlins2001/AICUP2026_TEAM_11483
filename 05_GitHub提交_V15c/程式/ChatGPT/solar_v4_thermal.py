"""Thermal context CNN with spatially diverse synthetic heating on train panels."""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import os

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import solar_v1 as common
from solar_v2_net import device_available, seed_all
from solar_v3 import HERE, load_training, read_json
from solar_v3_features import warp_modules
from solar_v3_geometry import refine


ART = HERE/'artifacts_v4.0.0'
RIM = .035
SEED = 73141


def context_maps(im, points):
    """Reference a rectified panel to the spatial median of nearby modules."""
    if not len(points):
        return np.empty((0, 2, 48, 32), np.uint8)
    crop, quad = warp_modules(im, points)
    crop = np.stack([cv2.resize(x, (32, 48), interpolation=cv2.INTER_AREA) for x in crop])
    centers = quad.mean(1)
    area = np.maximum([cv2.contourArea(q) for q in quad], 1)
    dist = np.linalg.norm(centers[:, None]-centers[None, :], axis=2)
    dist *= 1 + np.abs(np.log(area[:, None]/area[None, :]))
    np.fill_diagonal(dist, np.inf)
    k = min(6, len(crop)-1)
    if k:
        closest = np.argsort(dist, axis=1)[:, :k]
        ref = np.median(crop[closest], axis=1)
    else:
        ref = np.broadcast_to(np.median(crop, axis=(1, 2), keepdims=True), crop.shape)
    return np.round(np.stack([crop, ref], axis=1)).astype(np.uint8)


def frame_maps(task):
    frame, p = task
    image = common.read_im(frame['image'])
    return (context_maps(image, [q['points'] for q in frame['gt']]),
            context_maps(image, refine(image, p['points'], RIM)))


def prepare(index, predicted, workers):
    dest = ART/'thermal_maps.npz'
    if dest.exists():
        return np.load(dest)
    frames = [f for f in index['frames'] if f['mod'] == 'IR']
    with ThreadPoolExecutor(max_workers=workers) as pool:
        maps = list(pool.map(frame_maps, ((f, predicted[f['key']]) for f in frames)))
    gt, pred = zip(*maps)
    labels = [r for f in frames for r in index['rows'][f['offset']:f['offset']+f['count']]]
    with dest.with_suffix('.tmp').open('wb') as f:
        np.savez(f, gt=np.concatenate(gt), pred=np.concatenate(pred), keys=[f['key'] for f in frames],
                 counts=[len(p) for p in pred], folds=[f['fold'] for f in frames],
                 gt_fold=[r['fold'] for r in labels], group=[r['split_group'] for r in labels],
                 y=[r['binary'] for r in labels], eligible=[r['train_eligible'] for r in labels])
    os.replace(dest.with_suffix('.tmp'), dest)
    return np.load(dest)


def network_input(x):
    crop, ref = x[:, 0:1], x[:, 1:2]
    cm = crop.flatten(2).median(2).values[:, :, None, None]
    rm = ref.flatten(2).median(2).values[:, :, None, None]
    smooth = F.avg_pool2d(crop, 7, stride=1, padding=3, count_include_pad=False)
    return torch.cat([(crop-rm)/26., (crop-ref)/24., (crop-cm)/20.,
                      (ref-rm)/20., (crop-smooth)/10.], dim=1).clamp(-7., 7.)


class ThermalNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        a = 5
        for b in (16, 28, 40, 56):
            layers.extend([nn.Conv2d(a, b, 3, stride=2, padding=1, bias=False),
                           nn.BatchNorm2d(b), nn.SiLU(),
                           nn.Conv2d(b, b, 3, padding=1, groups=4, bias=False),
                           nn.BatchNorm2d(b), nn.SiLU()])
            a = b
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(112, 48), nn.SiLU(), nn.Dropout(.2), nn.Linear(48, 1))

    def forward(self, x):
        x = self.body(network_input(x))
        return self.head(torch.cat([x.mean((2, 3)), x.amax((2, 3))], dim=1)).squeeze(1)


def synthesize(x):
    """Inject compact cell, substring, and whole-module heating on normal crops."""
    n, _, h, w = x.shape
    dev = x.device
    draw = lambda: torch.rand((n, 1, 1), device=dev)
    yy = torch.linspace(0, 1, h, device=dev)[None, :, None]
    xx = torch.linspace(0, 1, w, device=dev)[None, None, :]
    cx, cy = .12 + .76*draw(), .12 + .76*draw()
    rx, ry = .025 + .17*draw(), .025 + .15*draw()
    cell = torch.exp(-.5*(((xx-cx)/rx)**2 + ((yy-cy)/ry)**2))
    stripe_x = torch.sigmoid((.09+.14*draw()-(xx-cx).abs())/.025)
    stripe_y = torch.sigmoid((.10+.17*draw()-(yy-cy).abs())/.025)
    variant = draw()
    heat = torch.where(variant < .46, cell, torch.where(variant < .7, stripe_x,
                       torch.where(variant < .86, stripe_y, torch.ones_like(cell))))
    magnitude = 10. + 105.*draw().pow(1.7)
    out = x.clone()
    out[:, 0] = (x[:, 0] + magnitude*heat).clamp(0, 255)
    return out


def augment(x):
    n = len(x)
    size = (n, 1, 1, 1)
    random = lambda: torch.rand(size, device=x.device)
    x = torch.where(random() < .5, x.flip(-1), x)
    x = torch.where(random() < .5, x.flip(-2), x)
    gain = torch.exp((random()-.5)*1.4)
    center = x.mean((1, 2, 3), keepdim=True)
    return ((x-center)*gain+center+(random()-.5)*36).clamp(0, 255)


@torch.inference_mode()
def score(net, x, device, tta=True):
    output = []
    for raw in np.array_split(x, max(1, (len(x)+255)//256)):
        if not len(raw):
            continue
        a = torch.from_numpy(raw).to(device, dtype=torch.float32)
        with torch.autocast(device_type=device, enabled=device == 'cuda', dtype=torch.float16):
            z = net(a).float()
            if tta:
                z = (z+net(a.flip(-1)).float()+net(a.flip(-2)).float())/3
        output.append(z.sigmoid().cpu().numpy())
    return np.concatenate(output) if output else np.empty(0, np.float32)


def group_sampler(indices, groups, power):
    counter = collections.Counter(groups[indices])
    prob = np.asarray([counter[g]**(-power) for g in groups[indices]])
    return prob/prob.sum()


def train_fold(gt, pack, fold, device, steps):
    groups, labels = pack['group'], pack['y']
    keep = (pack['gt_fold'] != fold) & pack['eligible']
    pos = np.flatnonzero(keep & (labels == 1))
    neg = np.flatnonzero(keep & (labels == 0))
    wp, wn = group_sampler(pos, groups, .75), group_sampler(neg, groups, .7)
    rng = np.random.default_rng(SEED+fold)
    net = ThermalNet().to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00016)
    scaler = torch.amp.GradScaler('cuda', enabled=device == 'cuda')
    for step in range(steps):
        selected = np.concatenate([rng.choice(pos, 36, p=wp), rng.choice(neg, 108, p=wn)])
        x = torch.from_numpy(gt[selected]).to(device, dtype=torch.float32, memory_format=torch.channels_last)
        extra = synthesize(x[-24:])
        x = augment(torch.cat([x, extra], dim=0))
        y = torch.zeros(len(x), device=device)
        y[:36] = y[-len(extra):] = 1
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, enabled=device == 'cuda', dtype=torch.float16):
            z = net(x)
            loss = F.binary_cross_entropy_with_logits(z[:144], y[:144]) + .28*F.binary_cross_entropy_with_logits(z[144:], y[144:])
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        schedule.step()
        if (step+1) % 200 == 0 or step+1 == steps:
            common.log('Thermal CNN fold', fold, step+1, '/', steps, 'loss', round(float(loss), 4))
    return net.eval()


def load_net(path, device):
    m = ThermalNet().to(device, memory_format=torch.channels_last)
    m.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return m.eval()


def train(workers, steps):
    from sklearn.metrics import average_precision_score

    index, predicted = load_training()
    pack = prepare(index, predicted, workers)
    gt, xp = pack['gt'], pack['pred']
    pred_fold = np.repeat(pack['folds'], pack['counts'])
    out = np.zeros(len(xp), np.float32)
    device = device_available()
    for fold in range(3):
        seed_all(SEED+fold)
        path = ART/f'thermal_cnn_fold{fold}.pt'
        if path.exists():
            net = load_net(path, device)
        else:
            net = train_fold(gt, pack, fold, device, steps)
            torch.save(net.state_dict(), path.with_suffix('.tmp'))
            os.replace(path.with_suffix('.tmp'), path)
        val = pack['gt_fold'] == fold
        ap = average_precision_score(pack['y'][val], score(net, gt[val], device))
        common.log('Thermal CNN group-held-out fold', fold, 'AP', round(ap, 5))
        take = pred_fold == fold
        out[take] = score(net, xp[take], device)
    np.save(ART/'thermal_cnn_oof.npy', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--steps', type=int, default=800)
    args = parser.parse_args()
    ART.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    train(args.workers, args.steps)
