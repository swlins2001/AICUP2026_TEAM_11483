"""Group-only binary descriptor ablations; no test-data fitting."""
from solar_v1 import *
from sklearn.utils.class_weight import compute_sample_weight

def main():
    with open(ART/'features_train.pkl','rb') as f:obj=pickle.load(f)
    X=obj['X'];y,groups,mods,labels,quality=row_meta(obj);output={}
    variants={'radiometry':np.r_[504:656], 'invariant':np.r_[216:432,504:656], 'classic':np.arange(656),'all':np.arange(X.shape[1])}
    for mod in ['EO','IR']:
        idx=np.flatnonzero(mods==mod);valid=(y[idx]!='ignore')&(quality[idx]>=.65);target=(labels[idx]!='solar_panel').astype(int)
        output[mod]={}
        for name,cols in variants.items():
            for kind in ['hgb','lr']:
                if kind=='hgb' and name=='all':continue
                P=np.zeros(len(idx))
                for tr,va in GroupKFold(3).split(idx,target,groups[idx]):
                    tr=tr[valid[tr]];yt=target[tr];xt=X[idx[tr]][:,cols]
                    if kind=='hgb':
                        model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=7,l2_regularization=10,learning_rate=.08,random_state=11481)
                        model.fit(xt,yt,sample_weight=compute_sample_weight('balanced',yt))
                    else:model=make_pipeline(StandardScaler(),LogisticRegression(C=.01,max_iter=300,class_weight='balanced')).fit(xt,yt)
                    P[va]=model.predict_proba(X[idx[va]][:,cols])[:,1]
                rows=[]
                for t in [.1,.2,.3,.4,.5,.6,.7,.8,.9]:
                    pred=P[valid]>=t;score=f1_score(target[valid],pred,zero_division=0)
                    rows.append({'threshold':t,'defect_f1_matched_candidates':float(score)})
                best=max(rows,key=lambda r:r['defect_f1_matched_candidates'])
                output[mod][name+'_'+kind]={'best':best,'search':rows}
                log(mod,name,kind,best)
        save_json(ART/'classifier_ablation_v1.json',output)

if __name__=='__main__':
    cv2.setNumThreads(1)
    with threadpool_limits(limits=4):main()
