"""AI CUP SolarDefect v1.0.0: automatic contour localization + grouped ML ensemble.

The released images intentionally have black pixels outside annotated modules.
Only image pixels are used at inference. Test labels, manual edits, filenames,
and test-set fitting are never used as features. See README_v1.md for limits.
"""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
import argparse, collections, csv, hashlib, importlib.metadata, json, math, pickle, shutil, subprocess, sys, time
import cv2
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from shapely.geometry import Polygon
from shapely.ops import unary_union
import shapely

VERSION='v1.0.0'
FEATURE_VERSION='rectified-stat-texture-efficientnet128-v1'
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
ART=HERE/f'artifacts_{VERSION}'
CLASSES=['solar_panel','crack','hotspot']
REASONS={
 'crack_deep':'模組板破裂，導電路徑因結構受損而受到影響。',
 'crack_surface':'模組表面出現局部破損，屬實體結構損傷。',
 'hotspot_module':'推測為模組板破裂造成導電路徑受損及局部電阻增加，進而產生異常發熱。',
 'hotspot_internal':'推測可能因內部隱裂、電性異常或局部電阻增加，導致異常發熱產生。',
 'hotspot_string':'推測可能旁路二極體導通/異常或部分電池串工作異常。',
 'hotspot_cell':'電池片局部異常高溫，推測裂紋造成導電路徑受損及局部電阻增加，進而產生異常發熱。',
}

def stamp():
    return datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')

def save_json(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(temp,path)

def log(*a):
    print(datetime.now().strftime('%H:%M:%S'),*a,flush=True)

def sha256(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def resolve(args):
    global ROOT,ART
    ROOT=Path(args.root).resolve()
    ART=HERE/f'artifacts_{VERSION}'; ART.mkdir(exist_ok=True)
    data=Path(args.data) if args.data else next((ROOT/n for n in ['資料集','資料'] if (ROOT/n).is_dir()),None)
    if data is None:raise FileNotFoundError('Cannot find 資料集 or 資料; use --data.')
    train=next(p for p in data.rglob('train') if (p/'EO'/'label').is_dir())
    test=next(p for p in data.rglob('test') if (p/'EO'/'image').is_dir())
    kit=next(data.rglob('make_submission.py')).parent
    groups=next(data.rglob('train_groups.csv'))
    groupmap={r['frame_id']:r['group'] for r in csv.DictReader(groups.open(encoding='utf-8-sig'))}
    keys=[r['filename'] for r in csv.DictReader((kit/'test_images.csv').open(encoding='utf-8-sig'))]
    if len(set(keys))!=len(keys): raise ValueError('Duplicate test image key')
    return data,train,test,kit,groupmap,keys

def read_im(path):
    im=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR)
    if im is None:raise ValueError(f'Cannot decode {path}')
    return im

def as_polygon(points):
    a=np.asarray(points,dtype=float)
    if len(a)==2:
        (x0,y0),(x1,y1)=a; a=np.array([[min(x0,x1),min(y0,y1)],[max(x0,x1),min(y0,y1)],[max(x0,x1),max(y0,y1)],[min(x0,x1),max(y0,y1)]])
    p=Polygon(a)
    if not p.is_valid:p=p.buffer(0)
    return p

def overlaps(pred, gt):
    if not pred or not gt:
        return (np.zeros((len(pred),len(gt)),np.float64),np.zeros((len(pred),len(gt))),
                np.array([p.area for p in pred]),np.array([g.area for g in gt]))
    pa=np.array(pred,dtype=object); ga=np.array(gt,dtype=object)
    inter=shapely.area(shapely.intersection(pa[:,None],ga[None,:]))
    ap=shapely.area(pa); ag=shapely.area(ga)
    iou=inter/np.maximum(ap[:,None]+ag[None,:]-inter,1e-9)
    return inter,iou,ap,ag

def detect(im,threshold=8,erode=1):
    """Recover separate modules from deidentified foreground, without annotations."""
    mask=(im.max(2)>threshold).astype(np.uint8)*255
    if erode:mask=cv2.erode(mask,np.ones((3,3),np.uint8),iterations=erode)
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    result=[]
    minarea=40 if im.shape[1]<1000 else 100
    for c in contours:
        if cv2.contourArea(c)<minarea:continue
        hull=cv2.convexHull(c)
        pts=cv2.approxPolyDP(hull,max(.65,.0025*cv2.arcLength(hull,True)),True).reshape(-1,2)
        if len(pts)<3:continue
        p=Polygon(pts)
        if erode:p=p.buffer(erode,join_style=2)
        if not p.is_valid or p.area<minarea:continue
        pts=np.array(p.exterior.coords[:-1])
        pts[:,0]=np.clip(pts[:,0],0,im.shape[1]-1);pts[:,1]=np.clip(pts[:,1],0,im.shape[0]-1)
        result.append(np.round(pts,3).tolist())
    return sorted(result,key=lambda p:(min(y for x,y in p),min(x for x,y in p)))

def rectify(im,points):
    p=np.asarray(points,np.float32)
    hull=cv2.convexHull(p).reshape(-1,2)
    if len(hull)==4:p=hull
    else:p=cv2.boxPoints(cv2.minAreaRect(hull))
    # Order around centroid, start top-left; orient long side vertically.
    center=p.mean(0);p=p[np.argsort(np.arctan2(p[:,1]-center[1],p[:,0]-center[0]))]
    p=np.roll(p,-np.argmin(p.sum(1)),axis=0)
    if np.linalg.norm(p[1]-p[0])>np.linalg.norm(p[2]-p[1]):p=np.roll(p,-1,axis=0)
    dest=np.array([[0,0],[63,0],[63,95],[0,95]],np.float32)
    return cv2.warpPerspective(im,cv2.getPerspectiveTransform(p.astype(np.float32),dest),(64,96))

def classic_features(crop):
    x=crop[3:-3,3:-3].astype(np.float32)/255
    gray=cv2.cvtColor(x,cv2.COLOR_BGR2GRAY)
    # Fixed-dimensional image, color, spatial and high-frequency statistics.
    small=cv2.resize(gray,(12,18),interpolation=cv2.INTER_AREA)
    mu,sd=float(gray.mean()),max(float(gray.std()),.02)
    grad=cv2.Laplacian(gray,cv2.CV_32F)
    local=np.abs(gray-cv2.GaussianBlur(gray,(0,0),2))
    feat=[small.ravel(),((small-mu)/sd).ravel(),cv2.resize(x,(4,6),interpolation=cv2.INTER_AREA).ravel(),
          cv2.resize(local,(4,6),interpolation=cv2.INTER_AREA).ravel(),cv2.resize(np.abs(grad),(4,6),interpolation=cv2.INTER_AREA).ravel()]
    hsv=cv2.cvtColor((x*255).astype(np.uint8),cv2.COLOR_BGR2HSV)
    for k in range(3):
        feat.append(np.histogram(x[:,:,k],bins=16,range=(0,1),density=False)[0]/x.shape[0]/x.shape[1])
        feat.append(np.quantile(x[:,:,k],[0,.05,.1,.25,.5,.75,.9,.95,.98,1]))
    feat.append(np.quantile(gray,[0,.01,.05,.1,.25,.5,.75,.9,.95,.98,.99,1]))
    feat.append(np.array([mu,sd,local.mean(),local.std(),np.abs(grad).mean(),np.abs(grad).std(),
        (gray>mu+2*sd).mean(),(gray>mu+3*sd).mean(),(gray<mu-2*sd).mean(),hsv[:,:,1].mean()/255]))
    return np.concatenate(feat).astype(np.float32)

def subtype(label,reason):
    r=reason or ''
    if label=='solar_panel':return 'normal'
    if label=='crack':return 'crack_deep' if any(w in r for w in ['導電','電流','電性','內部','貫穿']) else 'crack_surface'
    if any(w in r for w in ['二極體','電池串','整串','該串','條狀']):return 'hotspot_string'
    if any(w in r for w in ['單一電池片','單片電池','該片電池','電池片局部','該電池片','電池片上','該處電池片','裂紋']):return 'hotspot_cell'
    if any(w in r for w in ['模組板','板破','板龜','板已','結構破']):return 'hotspot_module'
    return 'hotspot_internal'

def get_encoder(args):
    if args.encoder=='none':return None
    import torch,timm
    from safetensors.torch import load_file
    torch.set_num_threads(args.workers)
    dest=ART/'external'/'efficientnet_b0.ra_in1k.safetensors'
    if not dest.exists():
        cache=Path.home()/'.cache/huggingface/hub/models--timm--efficientnet_b0.ra_in1k/snapshots'
        candidates=list(cache.glob('*/model.safetensors'))
        if not candidates:raise FileNotFoundError('Pretrained EfficientNet weights unavailable. Use --encoder none or supply artifacts/external weights.')
        dest.parent.mkdir(exist_ok=True);shutil.copyfile(candidates[0],dest)
    net=timm.create_model('efficientnet_b0',pretrained=False)
    net.load_state_dict(load_file(str(dest)))
    net.reset_classifier(0); net.eval()
    device='cuda' if args.device=='auto' and torch.cuda.is_available() else args.device
    if device=='auto':device='cpu'
    if device=='cuda':
        free,total=torch.cuda.mem_get_info()
        if free<1000*1024**2:device='cpu';log('GPU free memory low; encoder using CPU')
    net=net.to(device)
    log('Encoder',device,'weights sha256',sha256(dest))
    return net,device

def deep_features(crops,enc):
    if enc is None:return np.zeros((len(crops),0),np.float32)
    import torch
    net,device=enc;out=[]
    for start in range(0,len(crops),32):
        arr=np.stack([cv2.resize(c[:,:,::-1],(128,128)) for c in crops[start:start+32]]).astype(np.float32)/255
        arr=(arr-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
        x=torch.from_numpy(arr.transpose(0,3,1,2).copy()).to(device)
        with torch.inference_mode():
            # float32 avoids affecting another workload's CUDA settings.
            z=net(x).float().cpu().numpy()
        out.append(z)
    return np.concatenate(out) if out else np.zeros((0,1280),np.float32)

def process_image(task):
    path,key,group,label_path,threshold,erosion=task
    im=read_im(path);points=detect(im,threshold,erosion)
    crops=[rectify(im,p) for p in points]
    features=[classic_features(c) for c in crops]
    if features:
        # Relative radiometry within a frame is more transferable than absolute IR brightness.
        brightness=np.array([cv2.cvtColor(c,cv2.COLOR_BGR2GRAY).mean()/255 for c in crops])
        q=np.quantile(brightness,[.1,.5,.9]);scale=max(float(q[2]-q[0]),.02)
        features=[np.r_[f,q,(brightness[i]-q[1])/scale].astype(np.float32) for i,f in enumerate(features)]
    gt=[];ys=[];labels=[];ious=[]
    if label_path:
        d=json.loads(Path(label_path).read_text(encoding='utf-8-sig'))
        gt=[{'label':s['label'],'points':s['points'],'reason':s.get('reason'),'subtype':subtype(s['label'],s.get('reason'))} for s in d['shapes']]
        _,iou,_,_=overlaps([as_polygon(p) for p in points],[as_polygon(g['points']) for g in gt])
        for i in range(len(points)):
            j=int(iou[i].argmax()) if len(gt) else -1
            score=float(iou[i,j]) if j>=0 else 0
            ys.append(gt[j]['subtype'] if score>=.5 else 'ignore')
            labels.append(gt[j]['label'] if score>=.5 else 'ignore');ious.append(score)
    meta={'key':key,'group':group,'points':points,'gt':gt,'ys':ys,'labels':labels,'ious':ious}
    return features,crops,meta

def prepare(split,paths,args,enc):
    data,train,test,kit,groupmap,keys=paths
    signature={'feature_version':FEATURE_VERSION,'encoder':args.encoder,'threshold':args.threshold,'erosion':args.erosion}
    cache=ART/f'features_{split}.pkl'
    if cache.exists() and not args.refresh:
        with open(cache,'rb') as f:obj=pickle.load(f)
        if obj['signature']==signature:
            log('Reusing feature cache',split,obj['X'].shape);return obj
        raise ValueError('Cache parameters differ. Use --refresh or a new version.')
    tasks=[]
    if split=='train':
        for mod in ['EO','IR']:
            for p in sorted((train/mod/'label').glob('*.json')):
                if p.stem not in groupmap:raise ValueError(f'Missing group {p.stem}')
                tasks.append((train/mod/'image'/f'{p.stem}.jpg',f'train/{mod}/image/{p.stem}.jpg',groupmap[p.stem],p,args.threshold,args.erosion))
    else:
        for key in keys:
            tasks.append((test.parent/key,key,'TEST',None,args.threshold,args.erosion))
    all_x=[];metas=[];offset=0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        # bounded map to avoid preloading the entire dataset into RAM
        for start in range(0,len(tasks),args.workers*2):
            for fs,crops,meta in pool.map(process_image,tasks[start:start+args.workers*2]):
                if fs:
                    xf=np.concatenate([np.stack(fs),deep_features(crops,enc)],axis=1)
                    all_x.append(xf)
                meta['offset']=offset;offset+=len(fs);metas.append(meta)
            if start%max(args.workers*2,80)==0:log('Features',split,min(start+args.workers*2,len(tasks)),'/',len(tasks),'modules',offset)
    obj={'signature':signature,'X':np.concatenate(all_x).astype(np.float32),'meta':metas}
    with open(cache.with_suffix('.tmp'),'wb') as f:pickle.dump(obj,f,protocol=5)
    os.replace(cache.with_suffix('.tmp'),cache)
    log('Features saved',split,obj['X'].shape)
    return obj

def row_meta(obj):
    ys=[];groups=[];mods=[];labels=[];quality=[]
    for m in obj['meta']:
        n=len(m['points']);groups.extend([m['group']]*n);mods.extend([m['key'].split('/')[1]]*n)
        ys.extend(m.get('ys',[]));labels.extend(m.get('labels',[]));quality.extend(m.get('ious',[]))
    return np.array(ys),np.array(groups),np.array(mods),np.array(labels),np.array(quality)

def fit_models(X,y,args):
    models={}
    # Retain every rare defect; deterministically cap the abundant normal class.
    normal=np.flatnonzero(y=='normal');other=np.flatnonzero(y!='normal')
    if len(normal)>8000:
        normal=np.random.default_rng(args.seed).choice(normal,8000,replace=False)
        selected=np.r_[normal,other];X=X[selected];y=y[selected]
    models['trees']=ExtraTreesClassifier(n_estimators=args.trees,max_features='sqrt',min_samples_leaf=2,
        class_weight='balanced',n_jobs=args.workers,random_state=args.seed).fit(X,y)
    models['linear']=make_pipeline(StandardScaler(),LogisticRegression(C=0.2,max_iter=500,class_weight='balanced',random_state=args.seed)).fit(X,y)
    return models

def probabilities(models,X):
    names=sorted(set(models['trees'].classes_)|set(models['linear'].classes_))
    result=np.zeros((len(X),len(names)),np.float64)
    for kind,model in models.items():
        weight=.65 if kind=='trees' else .35
        ps=model.predict_proba(X)
        for j,c in enumerate(model.classes_):result[:,names.index(c)]+=weight*ps[:,j]
    return result,names

def decision(ps,names,t):
    normal=names.index('normal') if 'normal' in names else None
    if normal is None:return np.array(names)[ps.argmax(1)]
    anomaly=1-ps[:,normal]
    p=ps.copy();p[:,normal]=-1
    ix=p.argmax(1)
    pred=np.array(names)[ix].copy();pred[anomaly<t]='normal'
    return pred

def to_label(sub):
    return 'solar_panel' if sub=='normal' else ('crack' if sub.startswith('crack') else 'hotspot')

def build_predictions(obj,subtypes):
    out={}
    for m in obj['meta']:
        rows=[]
        for j,p in enumerate(m['points']):
            sub=str(subtypes[m['offset']+j]);row={'label':to_label(sub),'points':p}
            if sub!='normal':row['reason']=REASONS[sub]
            rows.append(row)
        out[m['key']]=rows
    return out

def tiou_stats(gt,pred):
    """Exact localization metric described in official kit section 5."""
    stats={}
    for c in CLASSES:
        g=[as_polygon(x['points']) for x in gt if x['label']==c]
        p=[as_polygon(x['points']) for x in pred if x['label']==c]
        inter,iou,ap,ag=overlaps(p,g)
        r=0.;s=np.zeros(len(p))
        if len(p) and len(g):
            bp=inter.argmax(0)
            r=float(sum(iou[bp[j],j]*inter[bp[j],j]/max(ag[j],1e-9) for j in range(len(g))))
            bg=inter.argmax(1)
            for i,j in enumerate(bg):
                if inter[i,j]<=0:continue
                other=[g[k] for k in range(len(g)) if k!=j and inter[i,k]>0]
                o=p[i].intersection(unary_union(other).difference(g[j])).area/max(ap[i],1e-9) if other else 0
                s[i]=iou[i,j]*(1-o)
            for j in range(len(g)):
                inds=np.where(bg==j)[0]
                if len(inds)>1:
                    keep=inds[np.argmax(s[inds])]
                    for i in inds:
                        if i!=keep:s[i]=0
        stats[c]=[r,float(s.sum()),len(g),len(p)]
    return stats

def aggregate(stats):
    result={};f1s=[]
    for c in CLASSES:
        r,s,ng,npred=np.sum([x[c] for x in stats],axis=0)
        recall=r/ng if ng else 0;precision=s/npred if npred else 0
        f1=2*recall*precision/(recall+precision) if recall+precision else 0
        result[c]={'recall':float(recall),'precision':float(precision),'F1':float(f1),'GT':int(ng),'predictions':int(npred)}
        if ng or npred:f1s.append(f1)
    result['F1_TIoU']=float(np.mean(f1s)) if f1s else 0
    return result

def cv_fit(obj,args):
    X=obj['X'];y,groups,mods,labels,quality=row_meta(obj)
    report={'version':VERSION,'feature_signature':obj['signature'],'split':'GroupKFold; both modalities and every module in a frame share group',
            'folds':args.folds,'seed':args.seed,'text_score':None,'text_score_note':'Official root-cause category identities and reference sets are hidden; no official total score is claimed.'}
    oof={};chosen={};validmask=(y!='ignore')&(quality>=.65)
    for mod in ['EO','IR']:
        idx=np.flatnonzero(mods==mod);pdict=[]
        names=sorted(set(y[idx][validmask[idx]]));P=np.zeros((len(idx),len(names)))
        fold_reports=[]
        for fold,(tr,va) in enumerate(GroupKFold(n_splits=args.folds).split(idx,y[idx],groups[idx])):
            it=idx[tr];it=it[validmask[it]]
            log('CV',mod,'fold',fold+1,'train',len(it),'val',len(va),'groups',sorted(set(groups[idx[va]])))
            models=fit_models(X[it],y[it],args)
            prob,pnames=probabilities(models,X[idx[va]])
            for j,name in enumerate(pnames):P[va,names.index(name)]=prob[:,j]
            fold_reports.append({'fold':fold,'train_groups':sorted(set(groups[it])),'validation_groups':sorted(set(groups[idx[va]])),
                'train_subtypes':dict(collections.Counter(y[it])),'validation_subtypes':dict(collections.Counter(y[idx[va]]))})
        # Threshold selected on out-of-group predictions; localization includes misses.
        scores=[];best=(-1,None)
        meta_mod=[m for m in obj['meta'] if m['key'].split('/')[1]==mod]
        local_obj={'meta':[]}
        offset=0
        for m in meta_mod:
            m=dict(m);m['offset']=offset;offset+=len(m['points']);local_obj['meta'].append(m)
        for t in [.10,.15,.20,.25,.30,.35,.40,.45,.50,.60,.70,.80,.90,.95,.98]:
            pred=decision(P,names,t);preds=build_predictions(local_obj,pred)
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                stats=list(pool.map(lambda m:tiou_stats(m['gt'],preds[m['key']]),meta_mod))
            metric=aggregate(stats)
            # Balance the normal and the modality-specific anomaly classes.
            cc=['solar_panel','crack' if mod=='EO' else 'hotspot']
            score=np.mean([metric[c]['F1'] for c in cc])
            scores.append({'threshold':t,'mean_active_classes':float(score),'metrics':metric})
            if score>best[0]:best=(score,t)
            log('Threshold',mod,t,'F1',round(score,5))
        t=best[1];chosen[mod]=t
        pred=decision(P,names,t)
        report[mod]={'threshold':t,'folds':fold_reports,'threshold_search':scores,
          'classification_report':classification_report(labels[idx][validmask[idx]],[to_label(s) for s in pred[validmask[idx]]],output_dict=True,zero_division=0)}
        oof[mod]={'indices':idx,'probabilities':P,'names':names}
    all_sub=np.empty(len(X),dtype=object)
    for mod,d in oof.items():all_sub[d['indices']]=decision(d['probabilities'],d['names'],chosen[mod])
    preds=build_predictions(obj,all_sub)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        stats=list(pool.map(lambda m:tiou_stats(m['gt'],preds[m['key']]),obj['meta']))
    report['pooled_group_OOF_localization']=aggregate(stats)
    report['threshold_selection_note']='Thresholds are tuned on pooled OOF predictions; this is an internal model-selection estimate, not an untouched final holdout.'
    save_json(ART/'validation_v1.json',report)
    save_json(ART/'thresholds_v1.json',chosen)
    with open(ART/'oof_v1.pkl','wb') as f:pickle.dump(oof,f,protocol=5)
    save_json(ART/'oof_predictions_v1.json',preds)
    log('CV finished',report['pooled_group_OOF_localization'])
    return chosen

def train_final(obj,args):
    X=obj['X'];y,groups,mods,labels,quality=row_meta(obj);models={}
    for mod in ['EO','IR']:
        idx=np.flatnonzero((mods==mod)&(y!='ignore')&(quality>=.65))
        log('Final train',mod,len(idx),dict(collections.Counter(y[idx])))
        models[mod]=fit_models(X[idx],y[idx],args)
    with open(ART/'models_v1.pkl','wb') as f:pickle.dump(models,f,protocol=5)
    save_json(ART/'model_config_v1.json',{'feature_signature':obj['signature'],'parameters':vars(args)})
    return models

def predict(obj,models,thresholds,paths,args):
    config=json.loads((ART/'model_config_v1.json').read_text(encoding='utf-8'))
    if config['feature_signature']!=obj['signature']:raise ValueError('Feature cache and trained model signatures differ')
    mods=np.array([m['key'].split('/')[1] for m in obj['meta'] for _ in m['points']])
    sub=np.empty(len(obj['X']),dtype=object)
    for mod in ['EO','IR']:
        idx=np.flatnonzero(mods==mod);ps,names=probabilities(models[mod],obj['X'][idx]);sub[idx]=decision(ps,names,thresholds[mod])
    out=build_predictions(obj,sub)
    keys=paths[-1]
    if set(out)!=set(keys):raise ValueError('Prediction keys do not exactly cover the official manifest')
    trained=config['parameters']
    name=f'summit_{VERSION}_{args.encoder}-et{trained["trees"]}-lr_c{args.threshold}_e{args.erosion}_eo{thresholds["EO"]:.2f}_ir{thresholds["IR"]:.2f}_s{trained["seed"]}_{stamp()}.json'
    dest=ROOT/'產出'/'Chatgpt'/name;save_json(dest,out)
    check=subprocess.run([sys.executable,str(paths[3]/'make_submission.py'),'--check',str(dest),'--test-images',str(paths[3]/'test_images.csv')],capture_output=True,text=True,encoding='utf-8')
    (ART/'submission_format_check.txt').write_text(check.stdout+'\n'+check.stderr,encoding='utf-8')
    log(check.stdout)
    if check.returncode:raise RuntimeError('Official submission format check failed: '+check.stderr)
    counts=collections.Counter(r['label'] for rows in out.values() for r in rows)
    manifest={'version':VERSION,'submission':str(dest),'sha256':sha256(dest),'bytes':dest.stat().st_size,
        'images':len(out),'objects':dict(counts),'parameters':vars(args),'thresholds':thresholds,
        'automatic_test_predictions':True,'official_format_checker_exit_code':check.returncode,
        'leaderboard_uploaded':False,'public_score':None,'private_score':None,
        'model_sha256':sha256(ART/'models_v1.pkl'),'source_sha256':sha256(__file__)}
    source_paths={Path(__file__).resolve(),Path(sys.argv[0]).resolve(),HERE/'probe_geometry_v1.py'}
    manifest['source_files_sha256']={str(p):sha256(p) for p in sorted(source_paths) if p.is_file()}
    manifest['external_weights_sha256']={p.name:sha256(p) for p in (ART/'external').glob('*.safetensors')}
    save_json(ART/'delivery_manifest_v1.json',manifest)
    save_json(dest.with_suffix('.manifest.json'),manifest)
    log('SUBMISSION',dest,'counts',dict(counts))
    return dest

def selftest():
    p=lambda a,b,c,d:{'label':'crack','points':[[a,b],[c,d]]}
    s=aggregate([tiou_stats([p(0,0,10,10),p(20,0,30,10)],[p(0,0,10,8),p(0,0,10,5),p(5,0,30,10)])])
    assert abs(s['crack']['F1']-.4346268656716418)<1e-8,s
    exact=aggregate([tiou_stats([p(0,0,10,10)],[p(0,0,10,10)])])
    assert exact['F1_TIoU']==1
    dup=aggregate([tiou_stats([p(0,0,10,10)],[p(0,0,10,10),p(0,0,10,10)])])
    assert abs(dup['F1_TIoU']-2/3)<1e-8
    log('Scoring checks passed: official worked example, exact polygon, duplicate penalty.')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['all','prepare','cv','train','predict','selftest'],nargs='?',default='all')
    parser.add_argument('--root',default=str(ROOT));parser.add_argument('--data')
    parser.add_argument('--encoder',choices=['efficientnet','none'],default='efficientnet')
    parser.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    parser.add_argument('--threshold',type=int,default=8);parser.add_argument('--erosion',type=int,default=1)
    parser.add_argument('--trees',type=int,default=256);parser.add_argument('--folds',type=int,default=3)
    parser.add_argument('--workers',type=int,default=4);parser.add_argument('--seed',type=int,default=11481)
    parser.add_argument('--refresh',action='store_true')
    args=parser.parse_args();cv2.setNumThreads(1)
    if args.mode=='selftest':selftest();return
    paths=resolve(args);selftest()
    with threadpool_limits(limits=args.workers):
        enc=get_encoder(args) if args.mode in ['all','prepare','predict'] else None
        if args.mode in ['all','prepare']:
            tr=prepare('train',paths,args,enc)
            te=prepare('test',paths,args,enc)
        else:
            needed=[] if args.mode=='predict' else ['train']
            objs={}
            for split in needed:
                with open(ART/f'features_{split}.pkl','rb') as f:objs[split]=pickle.load(f)
            tr=objs.get('train');te=prepare('test',paths,args,enc) if args.mode=='predict' else None
        if args.mode in ['all','cv']:thresholds=cv_fit(tr,args)
        if args.mode in ['all','train']:models=train_final(tr,args)
        if args.mode in ['all','predict']:
            if args.mode=='predict':
                with open(ART/'models_v1.pkl','rb') as f:models=pickle.load(f)
                thresholds=json.loads((ART/'thresholds_v1.json').read_text())
            predict(te,models,thresholds,paths,args)
    env={'python':sys.version,'executable':sys.executable,'packages':{p:importlib.metadata.version(p) for p in ['numpy','opencv-python','scikit-learn','torch','timm','shapely','safetensors']},'argv':sys.argv}
    save_json(ART/'environment_v1.json',env)

if __name__=='__main__':
    main()
