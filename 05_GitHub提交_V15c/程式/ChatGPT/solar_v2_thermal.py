"""IR spatial residuals relative to neighbouring modules from the same image."""
from __future__ import annotations
import collections,json,os,pickle
from concurrent.futures import ThreadPoolExecutor
import cv2,numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score,f1_score
from threadpoolctl import threadpool_limits
import solar_v1 as common
from solar_v2_data import ART,prepare

def describe(crops,points,mod='IR'):
    n=len(crops)
    if not n:return np.empty((0,0),np.float32)
    # Trim module rims, then average over cell areas to suppress JPEG noise.
    gray=[c[6:-6,5:-5,0] if mod=='IR' else cv2.cvtColor(c[6:-6,5:-5],cv2.COLOR_BGR2GRAY) for c in crops]
    x=np.stack([cv2.resize(g,(24,36),interpolation=cv2.INTER_AREA) for g in gray]).astype(np.float32)/255
    centers=np.asarray([np.asarray(p).mean(0) for p in points]);D=np.linalg.norm(centers[:,None,:]-centers[None,:,:],axis=2)
    np.fill_diagonal(D,np.inf);neighbors=D.argsort(1)[:,:min(6,max(n-1,0))]
    qs=[.02,.1,.25,.5,.75,.9,.95,.975,.99,.995]
    q=np.quantile(x,qs,axis=(1,2)).T
    frame_median=np.median(q,axis=0);frame_hi=np.quantile(q,.9,axis=0);frame_lo=np.quantile(q,.1,axis=0)
    scale=np.maximum(frame_hi-frame_lo,.04)
    rows=[];texture=[]
    if mod=='EO':
        for g in gray:
            a=g.astype(np.float32)/255;dx=cv2.Sobel(a,cv2.CV_32F,1,0,ksize=3);dy=cv2.Sobel(a,cv2.CV_32F,0,1,ksize=3)
            diag=np.minimum(np.abs(dx),np.abs(dy));high=a-cv2.GaussianBlur(a,(0,0),2.0)
            patch=cv2.resize(np.abs(high),(9,14),interpolation=cv2.INTER_AREA)
            texture.append(np.r_[np.quantile(diag,[.5,.9,.97,.99,.995]),np.quantile(high,[.005,.02,.98,.995]),np.quantile(patch,[.5,.9,.98,1]),diag.mean(),a.std()])
        texture=np.asarray(texture)
    for i,a in enumerate(x):
        ref=np.median(x[neighbors[i]],axis=0) if len(neighbors[i]) else np.full_like(a,np.median(a))
        ref_q=np.median(q[neighbors[i]],axis=0) if len(neighbors[i]) else frame_median
        local=a-cv2.GaussianBlur(a,(0,0),2.6);residual=a-ref
        p=q[i];iqr=max(float(p[4]-p[2]),.02);contrast=p-p[3]
        res_q=np.quantile(residual,[.1,.5,.75,.9,.95,.98,.99,.995]);local_q=np.quantile(local,[.5,.75,.9,.95,.98,.99,.995])
        # Broad heating, hot stripes and compact hot cells differ in extent.
        rowavg=residual.mean(1);colavg=residual.mean(0)
        stripes=[rowavg.max(),colavg.max(),rowavg.std(),colavg.std(),np.quantile(rowavg,.9),np.quantile(colavg,.9)]
        masses=[(residual>d).mean() for d in [.04,.08,.12,.20,.30]]+[(local>d).mean() for d in [.03,.06,.10,.16]]
        rel=np.r_[contrast[4:],contrast[4:]/iqr,(p-ref_q)[3:],((p-frame_median)/scale)[3:]]
        # Tail contrast relative to the adjacent modules is invariant to offset.
        tail=(p[8:]-p[3])-(ref_q[8:]-ref_q[3]);big=np.quantile(residual,.995)-np.median(residual)
        base=np.r_[rel,res_q,local_q,stripes,masses,tail,big,residual.std(),local.std(),float(len(neighbors[i]))/6]
        if mod=='EO':
            tr=np.median(texture[neighbors[i]],axis=0) if len(neighbors[i]) else texture[i]
            base=np.r_[base,texture[i],texture[i]-tr,(texture[i]-tr)/np.maximum(np.abs(tr),.01)]
        rows.append(base)
    return np.array(rows,np.float32)

def predict_thermal(model,X):
    if not len(X):return np.empty(0,np.float32)
    return .6*model['linear'].predict_proba(X)[:,1]+.4*model['trees'].predict_proba(X)[:,1]

def context_path(mod):return ART/('thermal_models_v2.pkl' if mod=='IR' else 'surface_context_models_v2.pkl')

def fit_thermal(index,workers=4,mod='IR'):
    dest=context_path(mod)
    if dest.exists():
        with open(dest,'rb') as f:return pickle.load(f)
    arr=np.load(ART/'train_crops.npy',mmap_mode='r');X=[];ids=[]
    for m in index['frames']:
        if m['mod']!=mod or not m['count']:continue
        ix=list(range(m['offset'],m['offset']+m['count']));ids.extend(ix)
        X.append(describe(arr[ix],[s['points'] for s in m['gt']],mod))
    X=np.concatenate(X);rows=[index['rows'][i] for i in ids]
    y=np.array([r['binary'] for r in rows]);folds=np.array([r['fold'] for r in rows]);groups=np.array([r['split_group'] for r in rows]);eligible=np.array([r['train_eligible'] for r in rows]);models=[];report={}
    for fold in range(3):
        tr=np.flatnonzero((folds!=fold)&eligible);va=np.flatnonzero(folds==fold)
        counts=collections.Counter((y[i],groups[i]) for i in tr);mass={0:sum(1 for k in counts if k[0]==0),1:sum(v**.5 for k,v in counts.items() if k[0]==1)}
        w=np.asarray([(.25 if y[i] else .75)/(mass[y[i]]*(counts[(y[i],groups[i])]**(.5 if y[i] else 1))) for i in tr]);w*=len(tr)/w.sum()
        linear=make_pipeline(StandardScaler(),LogisticRegression(C=.04,max_iter=500,random_state=20261111))
        linear.fit(X[tr],y[tr],logisticregression__sample_weight=w)
        tree=ExtraTreesClassifier(n_estimators=192,max_features='sqrt',min_samples_leaf=4,max_depth=14,n_jobs=workers,random_state=20261111)
        tree.fit(X[tr],y[tr],sample_weight=w);model={'linear':linear,'trees':tree};models.append(model)
        score=predict_thermal(model,X[va]);ap=float(average_precision_score(y[va],score))
        report[str(fold)]={'AP':ap,'validation_rows':len(va),'positives':int(y[va].sum()),'linear_AP':float(average_precision_score(y[va],linear.predict_proba(X[va])[:,1])),'tree_AP':float(average_precision_score(y[va],tree.predict_proba(X[va])[:,1]))}
        common.log(mod,'module-context held-out fold',fold,report[str(fold)])
    with open(dest.with_suffix('.tmp'),'wb') as f:pickle.dump(models,f,protocol=5)
    os.replace(dest.with_suffix('.tmp'),dest);common.save_json(ART/('thermal_validation_v2.json' if mod=='IR' else 'surface_context_validation_v2.json'),report);return models

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--mod',choices=['IR','EO'],default='IR');a=p.parse_args()
    cv2.setNumThreads(1)
    with threadpool_limits(limits=4):fit_thermal(prepare(),mod=a.mod)
