"""Fairer baseline: v1.1 pipeline on v2's fixed frame-group folds."""
import collections,pickle
from types import SimpleNamespace
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
import solar_v1 as core
from solar_v1_1 import fit_binary_models,binary_probabilities
from solar_v2_data import ART,HERE,prepare
from solar_v2 import MODS,ANOM,CAUSES,CAUSE_INDEX,metric_cache,cached_stats,evaluated_gt,match_causes

def main():
    index=prepare();lookup={m['key']:m for m in index['frames']}
    with open(HERE/'artifacts_v1.1.0/features_train.pkl','rb') as f:old=pickle.load(f)
    X=old['X'];sub,group,mods,labels,quality=core.row_meta(old);folds=np.empty(len(X),np.int32)
    for m in old['meta']:
        off=m['offset'];folds[off:off+len(m['points'])]=lookup[m['key']]['fold']
    out={};total=[];args=SimpleNamespace(trees=256,workers=4,seed=11481)
    for mod in MODS:
        p=np.zeros(len(X));reason=np.zeros(len(X),np.int32)
        for fold in range(3):
            tr=np.flatnonzero((mods==mod)&(folds!=fold)&(sub!='ignore')&(quality>=.65))
            va=np.flatnonzero((mods==mod)&(folds==fold));m=fit_binary_models(X[tr],sub[tr],args);ps,names=binary_probabilities(m,X[va])
            p[va]=1-ps[:,names.index('normal')];which=ps[:,1:].argmax(1)
            reason[va]=[CAUSE_INDEX[mod].index(CAUSES.index(names[1+i])) for i in which]
        metas=[m for m in old['meta'] if m['key'].split('/')[1]==mod]
        with ThreadPoolExecutor(max_workers=4) as pool:caches=list(pool.map(lambda m:metric_cache(m,evaluated_gt(lookup[m['key']]),mod),metas))
        cause_total=collections.Counter(c for _,r in caches for c in r[1]);scores=[];all_stats=[]
        for t in np.round(np.arange(.10,.951,.05),2):
            stats=[];matched=collections.Counter()
            for m,(cache,root) in zip(metas,caches):
                s=slice(m['offset'],m['offset']+len(m['points']));pos=p[s]>=t
                stats.append(cached_stats(cache,pos,mod));a,_=match_causes(root,pos,reason[s],mod);matched.update(a)
            met=core.aggregate(stats);coverage=sum(matched[c]>0 for c in cause_total)/max(len(cause_total),1)
            scores.append({'threshold':float(t),'objective':(met['solar_panel']['F1']+2*met[ANOM[mod]]['F1'])/3,'root_coverage':coverage,'metrics':met,'matches':dict(matched)})
            all_stats.append(stats)
        eligible=[i for i,s in enumerate(scores) if s['root_coverage']==1] or list(range(len(scores)))
        i=max(eligible,key=lambda i:scores[i]['objective']+.03*scores[i]['root_coverage']);out[mod]={'selected':scores[i],'grid':scores};total+=all_stats[i]
        core.log('Matched-fold v1.1 baseline',mod,scores[i])
    out['pooled_group_OOF_localization']=core.aggregate(total)
    core.save_json(ART/'matched_fold_baseline_v1_1.json',out);core.log('Matched-fold baseline',out['pooled_group_OOF_localization'])

if __name__=='__main__':
    with threadpool_limits(limits=4):main()
