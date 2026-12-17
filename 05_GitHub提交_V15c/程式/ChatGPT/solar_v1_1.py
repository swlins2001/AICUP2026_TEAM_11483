"""v1.1.0: modular seam separation and a separately calibrated binary classifier."""
import solar_v1 as core
from solar_v1 import np,cv2,Polygon,Path
from probe_geometry_v1 import seam_detect

def fit_binary_models(X,y,args):
    mod='IR' if any(str(v).startswith('hotspot') for v in y) else 'EO'
    cols=np.arange(656) if mod=='IR' else np.arange(630,656)
    target=(y!='normal').astype(int)
    binary=core.make_pipeline(core.StandardScaler(),core.LogisticRegression(C=.01,max_iter=500,class_weight='balanced',random_state=args.seed)).fit(X[:,cols],target)
    pos=np.flatnonzero(target)
    sub=core.ExtraTreesClassifier(n_estimators=args.trees,max_features='sqrt',min_samples_leaf=2,class_weight='balanced',n_jobs=args.workers,random_state=args.seed).fit(X[pos],y[pos])
    return {'binary':binary,'subtype':sub,'columns':cols,'modality':mod}

def binary_probabilities(models,X):
    positive=models['binary'].predict_proba(X[:,models['columns']])[:,1]
    subtype=models['subtype'].predict_proba(X)
    names=['normal']+list(models['subtype'].classes_)
    ps=np.concatenate([(1-positive)[:,None],subtype*positive[:,None]],axis=1)
    return ps,names

BASE_DETECT=core.detect
BASE_TRAIN=core.train_final
BASE_PREDICT=core.predict

def calibrated_train(obj,args):
    models=BASE_TRAIN(obj,args)
    with open(core.ART/'oof_v1.pkl','rb') as f:oof=core.pickle.load(f)
    raw=core.json.loads((core.ART/'thresholds_v1.json').read_text(encoding='utf-8'))
    ys,groups,mods,labels,quality=core.row_meta(obj)
    final={};report={}
    for mod in ['EO','IR']:
        d=oof[mod]
        old=1-d['probabilities'][:,d['names'].index('normal')]
        # Transfer the OOF operating percentile to the refitted model using only
        # training-image candidates. No test features or labels fit this map.
        quantile=float(np.mean(old<raw[mod]))
        idx=np.flatnonzero(mods==mod)
        ps,names=binary_probabilities(models[mod],obj['X'][idx])
        fitted=1-ps[:,names.index('normal')]
        final[mod]=float(np.quantile(fitted,quantile))
        report[mod]={'oof_threshold':raw[mod],'training_only_quantile':quantile,'refit_threshold':final[mod],
            'oof_candidate_count':len(old),'oof_positive_count':int(sum(old>=raw[mod])),
            'refit_training_positive_count':int(sum(fitted>=final[mod]))}
    core.save_json(core.ART/'final_thresholds_v1.json',final)
    core.save_json(core.ART/'threshold_calibration_v1.json',{'method':'OOF percentile transferred to refitted training candidate scores; no test data used','modalities':report})
    core.log('Training-only threshold calibration',report)
    return models

def calibrated_predict(obj,models,thresholds,paths,args):
    thresholds=core.json.loads((core.ART/'final_thresholds_v1.json').read_text(encoding='utf-8'))
    return BASE_PREDICT(obj,models,thresholds,paths,args)

def improved_detect(im,threshold=8,erode=1):
    base=BASE_DETECT(im,threshold,erode)
    mod='IR' if im.shape[1]<1000 else 'EO'
    seams=seam_detect(im,mod,.7 if mod=='IR' else 2.,3 if mod=='IR' else 10)
    if not seams:return base
    result=[]
    sc=[Polygon(s).centroid for s in seams]
    for points in base:
        poly=Polygon(points)
        rect=cv2.minAreaRect(np.asarray(points,np.float32))
        sides=sorted(rect[1]);ratio=sides[1]/max(sides[0],1)
        # Preserve well-separated, module-shaped EO regions, especially large
        # close-ups whose individual cell grid must not be mistaken for modules.
        if mod=='EO' and (sides[0]>140 or (1.3<ratio<2.2 and poly.area/max(sides[0]*sides[1],1)>.97)):
            result.append(points);continue
        indices=[i for i,c in enumerate(sc) if poly.covers(c)]
        sub=[seams[i] for i in indices]
        coverage=sum(Polygon(p).intersection(poly).area for p in sub)/max(poly.area,1)
        if len(sub)>1 and .50<coverage<1.35:
            for p in sub:
                a=np.array(p);a[:,0]=np.clip(a[:,0],0,im.shape[1]-1);a[:,1]=np.clip(a[:,1],0,im.shape[0]-1)
                result.append(np.round(a,3).tolist())
        else:result.append(points)
    return sorted(result,key=lambda p:(min(y for x,y in p),min(x for x,y in p)))

def configure():
    core.VERSION='v1.1.0'
    core.FEATURE_VERSION='hybrid-seams-rectified-stat-texture-efficientnet128-v1.1'
    core.ART=core.HERE/'artifacts_v1.1.0'
    core.detect=improved_detect
    core.fit_models=fit_binary_models
    core.probabilities=binary_probabilities
    core.train_final=calibrated_train
    core.predict=calibrated_predict

if __name__=='__main__':
    configure();core.main()
