from solar_v1 import *
from invariant_model_v1 import invariant_descriptor
from sklearn.utils.class_weight import compute_sample_weight

def main():
    with open(ART/'features_train.pkl','rb') as f:obj=pickle.load(f)
    X=invariant_descriptor(obj['X']);y,groups,mods,labels,quality=row_meta(obj);out={}
    for mod in ['IR','EO']:
        idx=np.flatnonzero(mods==mod);valid=(y[idx]!='ignore')&(quality[idx]>=.65);target=(labels[idx]!='solar_panel').astype(int);out[mod]={}
        for kind in ['lr','hgb']:
            P=np.zeros(len(idx))
            for tr,va in GroupKFold(3).split(idx,target,groups[idx]):
                tr=tr[valid[tr]];yt=target[tr]
                if kind=='lr':model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=300,class_weight='balanced')).fit(X[idx[tr]],yt)
                else:
                    model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=7,l2_regularization=10,random_state=11481)
                    model.fit(X[idx[tr]],yt,sample_weight=compute_sample_weight('balanced',yt))
                P[va]=model.predict_proba(X[idx[va]])[:,1]
            rows=[{'threshold':t,'F1':float(f1_score(target[valid],P[valid]>=t,zero_division=0))} for t in [.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,.95]]
            out[mod][kind]={'best':max(rows,key=lambda r:r['F1']),'search':rows};log(mod,kind,out[mod][kind]['best'])
        save_json(ART/'invariant_probe_v1.json',out)
if __name__=='__main__':
    with threadpool_limits(limits=2):main()
