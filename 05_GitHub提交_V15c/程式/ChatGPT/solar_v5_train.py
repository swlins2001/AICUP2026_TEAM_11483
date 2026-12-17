"""Train cell-scale classifiers with the existing group-held-out partitions."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import pickle

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import solar_v1 as common
import solar_v3 as base
from solar_v3_geometry import refine
from solar_v5_features import describe


ART = base.HERE/'artifacts_v5.0.0'
MODS = ('IR','EO')
RIM = .035


def cache_path(mod,kind):
    tag=mod if mod=='IR' else 'EO_grid'
    if kind=='features':
        return ART/f'cells_{tag}.npz'
    if kind=='oof':
        return ART/f'cells_oof_{tag}.npy'
    return ART/f'cells_models_{tag}.pkl'


def frame_features(task):
    f,p = task
    im = common.read_im(f['image'])
    return describe(im,[a['points'] for a in f['gt']],f['mod']), describe(im,refine(im,p['points'],RIM),f['mod'])


def load_features(index, pred, mod, workers):
    path = cache_path(mod,'features')
    if path.exists():
        return np.load(path)
    frames = [f for f in index['frames'] if f['mod']==mod]
    gt, pro = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,(a,b) in enumerate(pool.map(frame_features,((f,pred[f['key']]) for f in frames)),1):
            gt.append(a)
            pro.append(b)
            if i%200==0 or i==len(frames):
                common.log(mod,'Cell features',i,'/',len(frames))
    with path.with_suffix('.tmp').open('wb') as f:
        np.savez(f,gt=np.concatenate([p for p in gt if len(p)]),pred=np.concatenate([p for p in pro if len(p)]),
                 sizes=[len(p) for p in pro],keys=[f['key'] for f in frames],folds=[f['fold'] for f in frames])
    os.replace(path.with_suffix('.tmp'),path)
    return np.load(path)


def score(models, features):
    scaler,linear,trees = models
    x = scaler.transform(np.arcsinh(features))
    return np.column_stack([linear.predict_proba(x)[:,1],trees.predict_proba(features)[:,1]])


def scene_vector(rows,columns):
    if not len(rows):
        return np.zeros(columns*4+1,np.float32)
    q=np.quantile(np.arcsinh(rows),[.15,.50,.85,1.],axis=0)
    return np.r_[q[1],q[2]-q[0],q[3]-q[1],q[3],np.log1p(len(rows))].astype(np.float32)


def train_scene(index):
    """Use only image-derived features and training frame labels for each fit."""
    pack=np.load(ART/'cells_IR.npz')
    by_key={f['key']:f for f in index['frames']}
    frames=[by_key[k] for k in pack['keys']]
    a,b=pack['gt'],pack['pred']
    gt=np.split(a,np.cumsum([f['count'] for f in frames])[:-1])
    pr=np.split(b,np.cumsum(pack['sizes'])[:-1])
    x=np.stack([scene_vector(rows,a.shape[1]) for rows in gt])
    xp=np.stack([scene_vector(rows,a.shape[1]) for rows in pr])
    y=np.asarray([any(s['label']=='hotspot' for s in f['gt']) for f in frames],dtype=int)
    group=np.asarray([f['split_group'] for f in frames])
    folds=pack['folds']
    out=np.zeros(len(x),np.float32)
    models=[]
    for k in range(3):
        t,v=folds!=k,folds==k
        weights=base.sample_weights(y[t],group[t])
        scaler=StandardScaler().fit(x[t])
        model=LogisticRegression(C=.006,max_iter=250,random_state=20261112)
        model.fit(scaler.transform(x[t]),y[t],sample_weight=weights)
        out[v]=model.predict_proba(scaler.transform(xp[v]))[:,1]
        models.append((scaler,model))
        common.log('IR scene model held-out AP',k,round(average_precision_score(y[v],out[v]),5))
    path=ART/'scene_models_IR.pkl'
    with path.with_suffix('.tmp').open('wb') as f:
        pickle.dump(models,f,protocol=5)
    os.replace(path.with_suffix('.tmp'),path)
    np.save(ART/'scene_oof_IR.npy',out)


def train(index,pred,mod,workers):
    dest = cache_path(mod,'model')
    outpath = cache_path(mod,'oof')
    if dest.exists() and outpath.exists():
        return
    pack = load_features(index,pred,mod,workers)
    by_key = {f['key']:f for f in index['frames']}
    frames = [by_key[k] for k in pack['keys']]
    y,fold,group,eligible = base.model_inputs(index,frames)
    x, xp = pack['gt'],pack['pred']
    fp = np.repeat(pack['folds'],pack['sizes'])
    output = np.empty((len(xp),2),np.float32)
    models = []
    for i in range(3):
        t,v = (fold!=i)&eligible,fold==i
        w = base.sample_weights(y[t],group[t])
        scaler = StandardScaler().fit(np.arcsinh(x[t]))
        linear = LogisticRegression(C=.035,max_iter=350,random_state=20261112)
        linear.fit(scaler.transform(np.arcsinh(x[t])),y[t],sample_weight=w)
        trees = HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=13,max_bins=63,learning_rate=.075,
                    min_samples_leaf=28,l2_regularization=3.,early_stopping=False,random_state=20261112)
        trees.fit(x[t],y[t],sample_weight=w)
        m = (scaler,linear,trees)
        models.append(m)
        output[fp==i] = score(m,xp[fp==i])
        ap = [round(average_precision_score(y[v],z),5) for z in score(m,x[v]).T]
        common.log(mod,'Cell classifier held-out AP',i,ap)
    with dest.with_suffix('.tmp').open('wb') as f:
        pickle.dump(models,f,protocol=5)
    os.replace(dest.with_suffix('.tmp'),dest)
    with outpath.with_suffix('.tmp').open('wb') as f:
        np.save(f,output)
    os.replace(outpath.with_suffix('.tmp'),outpath)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=5)
    parser.add_argument('--mod',nargs='+',choices=MODS,default=MODS)
    parser.add_argument('--scene',action='store_true')
    args = parser.parse_args()
    ART.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    index,pred = base.load_training()
    with threadpool_limits(limits=args.workers):
        if args.scene:
            train_scene(index)
        else:
            for mod in args.mod:
                train(index,pred,mod,args.workers)
            if 'IR' in args.mod and not (ART/'scene_oof_IR.npy').exists():
                train_scene(index)
