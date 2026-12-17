"""Geometrically verified cross-view panel correspondences within one split."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy.spatial.distance import cdist

import solar_v1 as common
from solar_v3 import load_training, read_json
from solar_v4_thermal import ART, RIM
from solar_v3_geometry import refine


def image_features(task):
    path, points = task
    raw = common.read_im(path)
    img = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    scale = min(1., 640/img.shape[1])
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    mask = img > 8
    if mask.any():
        lo, hi = np.quantile(img[mask], [.05, .95])
        norm = np.where(mask, np.clip((img.astype(np.float32)-lo)*200/max(hi-lo, 12)+27, 10, 255), 0).astype(np.uint8)
    else:
        norm = img
    thumb = cv2.resize(norm, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32)/255
    fore = cv2.resize(mask.astype(np.float32), (24, 24), interpolation=cv2.INTER_AREA)
    descriptor = np.r_[thumb.ravel(), .7*fore.ravel()]
    keys, des = cv2.SIFT_create(nfeatures=540, contrastThreshold=.018).detectAndCompute(norm, None)
    positions = np.asarray([k.pt for k in keys], np.float32)
    polys = [np.asarray(p, np.float32)*scale for p in refine(raw, points, RIM)]
    return descriptor, norm, positions, des, polys


def panel_pairs(src, dst, M):
    if not src or not dst:
        return []
    moved = [cv2.transform(p[None], M)[0] for p in src]
    a = np.array([p.mean(0) for p in moved])
    b = np.array([p.mean(0) for p in dst])
    d = cdist(a, b)
    result = []
    reverse = d.argmin(0)
    for i, j in enumerate(d.argmin(1)):
        if reverse[j] != i:
            continue
        p = cv2.convexHull(moved[i])
        q = cv2.convexHull(dst[j])
        area = cv2.contourArea(p)
        other = cv2.contourArea(q)
        if d[i, j] > .23*np.sqrt(min(area, other)) or min(area, other) < .55*max(area, other):
            continue
        inter, _ = cv2.intersectConvexConvex(p, q)
        if inter >= .60*(area+other-inter):
            result.append((i, int(j)))
    return result


def register(a, b):
    _, image_a, pos_a, des_a, polys_a = a
    _, image_b, pos_b, des_b, polys_b = b
    if des_a is None or des_b is None or min(len(des_a), len(des_b)) < 18:
        return []
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    matches = sorted((m for m, n in matcher.knnMatch(des_a, des_b, k=2) if m.distance < .71*n.distance),
                     key=lambda m:m.distance)
    keep, used = [], set()
    for m in matches:
        if m.trainIdx not in used:
            used.add(m.trainIdx)
            keep.append(m)
    if len(keep) < 16:
        return []
    p = np.asarray([pos_a[m.queryIdx] for m in keep])
    q = np.asarray([pos_b[m.trainIdx] for m in keep])
    M, inlier = cv2.estimateAffine2D(p, q, method=cv2.RANSAC, ransacReprojThreshold=2., maxIters=1200)
    if M is None or inlier.sum() < max(16, .58*len(keep)):
        return []
    eig = np.linalg.svd(M[:, :2], compute_uv=False)
    if eig[0] > 1.38 or eig[1] < .72 or np.linalg.det(M[:, :2]) <= 0:
        return []
    spread = cv2.contourArea(cv2.convexHull(p[inlier.ravel().astype(bool)]))
    if spread < .018*image_a.size:
        return []
    warped = cv2.warpAffine(image_a, M, image_b.shape[::-1])
    fg_a, fg_b = warped > 8, image_b > 8
    valid = fg_a & fg_b
    if valid.sum() < .72*(fg_a | fg_b).sum():
        return []
    sub = valid[::3, ::3]
    v, w = warped[::3, ::3][sub], image_b[::3, ::3][sub]
    if len(v) < 64 or min(v.std(), w.std()) < 3 or np.corrcoef(v,w)[0,1] < .80:
        return []
    pairs = panel_pairs(polys_a, polys_b, M)
    return pairs if len(pairs) >= max(2, .60*min(len(polys_a), len(polys_b))) else []


def make_graph(items, partitions, workers=6, neighbors=8):
    """No comparison crosses train, held-out folds, modality, or test sets."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        features = list(pool.map(image_features, items))
        feats = np.stack([x[0] for x in features])
        d = cdist(feats, feats, metric='sqeuclidean')
        allowed = np.asarray(partitions)
        d[allowed[:, None] != allowed[None, :]] = np.inf
        np.fill_diagonal(d, np.inf)
        tasks = sorted({(min(i,int(j)),max(i,int(j))) for i, ds in enumerate(d)
                        for j in np.argsort(ds)[:neighbors] if np.isfinite(ds[j])})
        graph = []
        for (i, j), pairs in zip(tasks, pool.map(lambda ij:register(features[ij[0]], features[ij[1]]), tasks)):
            if pairs:
                graph.append([i, j, pairs])
    common.log('Verified view matches', len(graph), '/', len(tasks), 'pairs,', sum(len(e[2]) for e in graph), 'panels')
    return graph


def view_stats(scores, graph):
    votes = [[[] for _ in s] for s in scores]
    for i, j, pairs in graph:
        for a,b in pairs:
            votes[i][a].append(scores[j][b])
            votes[j][b].append(scores[i][a])
    med, support, count = [], [], []
    for s, groups in zip(scores, votes):
        med.append(np.array([np.median(v) if v else z for z,v in zip(s,groups)]))
        # Two independent matches are needed to promote a weak candidate.
        support.append(np.array([np.sort(v)[-2] if len(v)>=2 else z for z,v in zip(s,groups)]))
        count.append(np.asarray([len(v) for v in groups]))
    return med, support, count


def make_tracks(sizes, graph):
    """Join correspondences when neither track already contains the same image."""
    offsets = np.r_[0,np.cumsum(sizes)]
    parents = list(range(int(offsets[-1])))
    frames = [{i} for i,n in enumerate(sizes) for _ in range(n)]

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for i,j,pairs in sorted(graph,key=lambda e:-len(e[2])):
        for a,b in pairs:
            u,v = root(int(offsets[i]+a)), root(int(offsets[j]+b))
            if u == v or frames[u] & frames[v] or len(frames[u])+len(frames[v]) > 32:
                continue
            if len(frames[v]) > len(frames[u]):
                u,v = v,u
            parents[v] = u
            frames[u].update(frames[v])
            frames[v].clear()
    tracks = {}
    for i in range(len(parents)):
        k = root(i)
        if len(frames[k]) > 1:
            tracks.setdefault(k, []).append(i)
    return [np.asarray(group) for group in tracks.values()]


def track_stats(scores, tracks):
    flat = np.concatenate(scores)
    med, support, count = flat.copy(), flat.copy(), np.zeros(len(flat),int)
    for ids in tracks:
        x = flat[ids]
        med[ids] = np.median(x)
        support[ids] = np.sort(x)[-2]
        count[ids] = len(ids)-1
    cuts = np.cumsum([len(a) for a in scores])[:-1]
    return tuple(np.split(x,cuts) for x in (med,support,count))


def train_graph(mod, workers):
    dest = ART/f'graph_{mod}.json'
    if dest.exists():
        return read_json(dest)
    index, predicted = load_training()
    frames = [f for f in index['frames'] if f['mod'] == mod]
    graph = make_graph([(f['image'], predicted[f['key']]['points']) for f in frames],
                       [f['fold'] for f in frames], workers)
    result = {'keys': [f['key'] for f in frames], 'graph': graph}
    common.save_json(dest, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mod', nargs='+', choices=('EO','IR'), default=['IR','EO'])
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    ART.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    for mod in args.mod:
        train_graph(mod, args.workers)
