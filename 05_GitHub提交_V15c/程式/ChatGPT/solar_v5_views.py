"""Retrieve shifted views by local texture and verify their shared field of view."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy.spatial.distance import cdist

import solar_v1 as common
from solar_v3 import load_training, read_json
from solar_v4_views import image_features, panel_pairs, register, train_graph
from solar_v5_train import ART, MODS


def texture_candidates(features, folds, limit=8):
    """Approximate nearest local descriptors vote for overlapping image pairs."""
    tasks = set()
    folds = np.asarray(folds)
    for fold in np.unique(folds):
        sample, owners = [], []
        for i in np.flatnonzero(folds==fold):
            desc = features[i][3]
            if desc is None or len(desc)<16:
                continue
            ids = np.linspace(0,len(desc)-1,min(44,len(desc)),dtype=int)
            root = np.sqrt(desc[ids]/np.maximum(desc[ids].sum(1,keepdims=True),1))
            sample.append(root)
            owners.extend([int(i)]*len(ids))
        if len(sample)<2:
            continue
        x = np.vstack(sample).astype(np.float32)
        owner = np.asarray(owners)
        cv2.setRNGSeed(27129)
        match = cv2.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=36))
        vote = np.zeros((len(features),len(features)),np.float32)
        for j,row in enumerate(match.knnMatch(x,x,k=min(18,len(x)))):
            source = owner[j]
            used = {source}
            for m in row:
                target = owner[m.trainIdx]
                if target in used or m.distance>.50:
                    continue
                vote[source,target] += (1-m.distance/.52)/(len(used)**.8)
                used.add(target)
                if len(used)==6:
                    break
        vote = vote+vote.T
        for i in np.flatnonzero(folds==fold):
            for j in np.argsort(vote[i])[-limit:]:
                if vote[i,j]>.95:
                    tasks.add((min(int(i),int(j)),max(int(i),int(j))))
    return tasks


def partial(a,b):
    _,im_a,p,da,pa = a
    _,im_b,q,db,pb = b
    if da is None or db is None or min(len(da),len(db)) < 22:
        return []
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    matches = sorted((m for m,n in matcher.knnMatch(da,db,k=2) if m.distance < .70*n.distance),key=lambda z:z.distance)
    keep,used = [],set()
    for m in matches:
        if m.trainIdx not in used:
            used.add(m.trainIdx)
            keep.append(m)
    if len(keep)<22:
        return []
    u = p[[m.queryIdx for m in keep]]
    v = q[[m.trainIdx for m in keep]]
    M,inlier = cv2.estimateAffine2D(u,v,method=cv2.RANSAC,ransacReprojThreshold=1.8,maxIters=1000)
    if M is None or inlier.sum()<max(22,.62*len(keep)):
        return []
    sig = np.linalg.svd(M[:,:2],compute_uv=False)
    if sig[0]>1.44 or sig[1]<.69 or np.linalg.det(M[:,:2])<=0:
        return []
    good = inlier.ravel().astype(bool)
    if cv2.contourArea(cv2.convexHull(u[good]))<.026*im_a.size:
        return []
    warped = cv2.warpAffine(im_a,M,im_b.shape[::-1])
    ma,mb = warped>8,im_b>8
    common_area = ma&mb
    if common_area.sum()<.58*max(ma.sum(),mb.sum()):
        return []
    take = common_area[::3,::3]
    x,y = warped[::3,::3][take],im_b[::3,::3][take]
    if len(x)<160 or min(x.std(),y.std())<4. or np.corrcoef(x,y)[0,1]<.86:
        return []
    pairs = panel_pairs(pa,pb,M)
    if len(pairs)<max(4,.38*min(len(pa),len(pb))):
        return []
    return pairs


def make_graph(items,folds,workers,existing=None):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        f = list(pool.map(image_features,items))
        vectors = np.stack([a[0] for a in f])
        d = cdist(vectors,vectors,'sqeuclidean')
        split = np.asarray(folds)
        d[split[:,None]!=split[None,:]] = np.inf
        np.fill_diagonal(d,np.inf)
        near = {(min(i,int(j)),max(i,int(j))) for i,row in enumerate(d)
                for j in np.argsort(row)[:8] if np.isfinite(row[j])}
        def check(task,fn):
            i,j=task
            return fn(f[i],f[j])
        if existing is None:
            base = []
            tasks = sorted(near)
            for (i,j),pairs in zip(tasks,pool.map(lambda t:check(t,register),tasks)):
                if pairs:
                    base.append([i,j,pairs])
        else:
            base = existing
        tasks = sorted((near|texture_candidates(f,folds))-{(i,j) for i,j,_ in base})
        new = []
        for (i,j),pairs in zip(tasks,pool.map(lambda t:check(t,partial),tasks)):
            if pairs:
                new.append([i,j,pairs])
    common.log('View overlap graph',len(base),'strict +',len(new),'partial pairs,',sum(len(p) for _,_,p in new),'extra matched panels')
    return base,base+new


def training_graph(index,pred,mod,workers):
    dest = ART/f'graph_{mod}.json'
    if dest.exists():
        return read_json(dest)
    existing = train_graph(mod,workers)
    by_key = {f['key']:f for f in index['frames']}
    frames = [by_key[k] for k in existing['keys']]
    items = [(f['image'],pred[f['key']]['points']) for f in frames]
    base,new = make_graph(items,[f['fold'] for f in frames],workers,existing['graph'])
    wrong = sum(frames[i]['split_group']!=frames[j]['split_group'] for i,j,_ in new)
    common.log(mod,'Cross-group matching audit',wrong,'/',len(new),'pairs')
    result = {'keys':existing['keys'],'graph':new,'strict_pairs':len(base),'cross_group_pairs':wrong}
    common.save_json(dest,result)
    return result


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--mod',nargs='+',choices=MODS,default=MODS)
    args=p.parse_args()
    ART.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    index,pred=load_training()
    for mod in args.mod:
        training_graph(index,pred,mod,args.workers)
