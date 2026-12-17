"""Fast invariant binary-model ablation over the official training groups."""
from solar_v1 import *
def main():
    with open(ART/'features_train.pkl','rb') as f:obj=pickle.load(f)
    X=obj['X'];y,groups,mods,labels,quality=row_meta(obj);out={}
    variants={'radiometry':np.r_[504:656],'stats':np.r_[630:656],'invariant':np.r_[216:432,504:656],'classic':np.arange(656)}
    for mod in ['IR','EO']:
        idx=np.flatnonzero(mods==mod);valid=(y[idx]!='ignore')&(quality[idx]>=.65);target=(labels[idx]!='solar_panel').astype(int);out[mod]={}
        for name,cols in variants.items():
            P=np.zeros(len(idx))
            for tr,va in GroupKFold(3).split(idx,target,groups[idx]):
                tr=tr[valid[tr]]
                model=make_pipeline(StandardScaler(),LogisticRegression(C=.01,max_iter=300,class_weight='balanced')).fit(X[idx[tr]][:,cols],target[tr])
                P[va]=model.predict_proba(X[idx[va]][:,cols])[:,1]
            rows=[{'threshold':t,'F1':float(f1_score(target[valid],P[valid]>=t,zero_division=0))} for t in [.1,.2,.3,.4,.5,.6,.7,.8,.9]]
            out[mod][name]={'best':max(rows,key=lambda r:r['F1']),'search':rows};log(mod,name,out[mod][name]['best'])
        save_json(ART/'linear_probe_v1.json',out)
if __name__=='__main__':
    with threadpool_limits(limits=2):main()
