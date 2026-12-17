"""Validate edge/cell evidence and wider view retrieval, then export a submission."""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import os
import subprocess
import sys

import cv2
import numpy as np
import torch
from threadpoolctl import threadpool_limits

import solar_v1 as common
import solar_v2 as metric
import solar_v3 as v3
import solar_v4 as v4
from solar_v2_data import ROOT, paths
from solar_v4_views import make_tracks, train_graph, track_stats, view_stats
from solar_v5_train import ART, MODS, cache_path, describe, scene_vector, score
from solar_v5_views import make_graph, training_graph


VERSION = 'v5.0.0'
BASE = {'IR':(.29,'track',.65), 'EO':(.20,'mean',.60)}
SETTINGS = ('graph','branch','weight','threshold','mode','strength','rescue','floor','size_cut','size_delta','scene_delta')


def submission_filename(settings, timestamp):
    encoded = json.dumps(settings, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    parameter_id = hashlib.sha256(encoded).hexdigest()[:8]
    version = VERSION.replace('.', '_')
    return f'summit_{version}_p{parameter_id}_{timestamp}.json'


def evidence(scores,graph,mode,tracks=None):
    if mode=='track':
        if tracks is None:
            tracks=make_tracks([len(x) for x in scores],graph)
        return track_stats(scores,tracks)
    return view_stats(scores,graph)


def smoothed(scores,views,strength):
    return [(1-strength)*a+strength*b for a,b in zip(scores,views[0])]


def widths(points):
    return np.asarray([np.sqrt(cv2.contourArea(np.asarray(p,np.float32))) for p in points])


def apply_policy(scores,views,config,sizes=None,cell=None,scene=None):
    out=[]
    smooth=smoothed(scores,views,config['strength'])
    for i,s in enumerate(smooth):
        t=config['threshold']
        if config['size_delta']:
            t=t+config['size_delta']*np.where(sizes[i]<config['size_cut'],1.,-1.)
        if config['scene_delta']:
            t=t+config['scene_delta']*(.5-scene[i])
        flags=s>=t
        if config['rescue']:
            flags=flags|((s>=config['floor'])&(cell[i]>=config['rescue']))
        out.append(flags)
    return out


def prior_oof(mod, ps, keys, sizes):
    split=np.cumsum(sizes)[:-1]
    before=[v3.baseline_scores(p,mod) for p in ps]
    if mod=='IR':
        pack=np.load(v4.ART/'thermal_maps.npz')
        extra=np.load(v4.ART/'thermal_cnn_oof.npy')
        weight=.25
    else:
        pack=np.load(v3.ART/'features_EO.npz')
        extra=np.load(v3.ART/'oof_scores_EO.npy')[:,1]
        weight=.5
    if list(pack['keys'])!=keys:
        raise ValueError('Prior OOF frame order differs')
    return v4.blend(before,np.split(extra,split),weight)


def validate_mod(index,pred,mod,workers):
    g=training_graph(index,pred,mod,workers)
    prior=train_graph(mod,workers)
    pack=np.load(cache_path(mod,'features'))
    keys=list(pack['keys'])
    if keys!=g['keys'] or keys!=prior['keys']:
        raise ValueError('Cell features and view graph have different image order')
    by_key={f['key']:f for f in index['frames']}
    frames=[by_key[k] for k in keys]
    ps=[pred[k] for k in keys]
    sizes=pack['sizes']
    before=prior_oof(mod,ps,keys,sizes)
    cut=np.cumsum(sizes)[:-1]
    cells=np.load(cache_path(mod,'oof'))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        caches,roots=zip(*pool.map(v4.cached_frame,zip(frames,ps)))
    groups=collections.defaultdict(list)
    for i,f in enumerate(frames):
        groups[f['split_group']].append(i)
    all_causes=set().union(*(set(r[1]) for r in roots))
    label=metric.ANOM[mod]
    threshold,mode,strength=BASE[mod]
    graphs={'strict':prior['graph'],'wide':g['graph']}
    tracks={key:make_tracks(sizes,a) for key,a in graphs.items()} if mode=='track' else {}

    def assess(flags,config):
        per=[metric.cached_stats(x,y,mod) for x,y in zip(caches,flags)]
        total=common.aggregate(per)
        by_group={k:common.aggregate([per[i] for i in ids])[label] for k,ids in groups.items()}
        group_f1=np.mean([x['F1'] for x in by_group.values() if x['GT']>=4])
        objective=.80*total[label]['F1']+.15*group_f1+.05*total['solar_panel']['F1']
        return {**config,'metrics':total,'group_metrics':by_group,'objective':float(objective)},per

    def flags_for(s,views,t):
        return v4.decision(s,views,t,mode,strength)

    def cause_audit(r,flags):
        counts=collections.Counter()
        for root,x,p in zip(roots,flags,ps):
            c,_=metric.match_causes(root,x,p['cause'],mod)
            counts.update(c)
        r['causes']=dict(counts)
        r['covers_all_training_causes']=all_causes<=set(counts)

    def diagnosis(flags):
        missing,no_match=0,0
        for (iou,_),p in zip(roots,flags):
            a=iou>=.5
            missing+=int((a.any(0)&~a[p].any(0)).sum())
            no_match+=int((~a[p].any(1)).sum())
        return {'classification_misses_IoU50':missing,'unmatched_predictions_IoU50':no_match}

    def config(graph,branch,weight,t,rescue=0.,floor=0.,size_cut=0.,size_delta=0.,scene_delta=0.):
        return dict(zip(SETTINGS,(graph,branch,weight,t,mode,strength,rescue,floor,size_cut,size_delta,scene_delta)))

    strict_evidence=evidence(before,graphs['strict'],mode,tracks.get('strict'))
    old_flags=flags_for(before,strict_evidence,threshold)
    baseline,old_stats=assess(old_flags,config('strict','base',0.,threshold))
    cause_audit(baseline,old_flags)
    candidates=[(baseline,old_flags)]
    branches={'linear':cells[:,0],'boost':cells[:,1],'blend':cells.mean(1)}
    branch_specs=[('base',0.)]+[(b,w) for b in branches for w in (.25,.5,.75,1.)]
    for b,w in branch_specs:
        s=v4.blend(before,np.split(branches[b],cut),w) if w else before
        for name,graph in graphs.items():
            views=evidence(s,graph,mode,tracks.get(name))
            ts=(threshold,) if not w else (.04,.07,.10,.14,.18,.22,.26,.30,.35,.40,.47,.55,.65)
            for t in ts:
                flags=flags_for(s,views,t)
                r,_=assess(flags,config(name,b,w,t))
                candidates.append((r,flags))
    if mod=='IR':
        # Require both a plausible baseline score and a separate cell-scale signal.
        for branch,a in branches.items():
            scores=np.split(a,cut)
            witness=smoothed(scores,evidence(scores,graphs['strict'],mode,tracks['strict']),strength)
            for hi in (.22,.34,.48,.62):
                for lo in (.12,.19,.24):
                    for t in (.29,.34):
                        c=config('strict',branch,0.,t,rescue=hi,floor=lo)
                        f=apply_policy(before,strict_evidence,c,cell=witness)
                        candidates.append((assess(f,c)[0],f))
        # Control the operating point for images with small or large module footprints.
        scales=[widths(p['points']) for p in ps]
        for mid in np.quantile(np.concatenate(scales),[.35,.65]):
            for delta in (-.065,-.035,.035,.065):
                for t in (.26,.29,.32):
                    c=config('strict','base',0.,t,size_cut=float(mid),size_delta=delta)
                    f=apply_policy(before,strict_evidence,c,sizes=scales)
                    candidates.append((assess(f,c)[0],f))
        scene=np.load(ART/'scene_oof_IR.npy')
        for delta in (.08,.16,.26,.38):
            for t in (.22,.25,.29,.32):
                c=config('strict','base',0.,t,scene_delta=delta)
                f=apply_policy(before,strict_evidence,c,scene=scene)
                candidates.append((assess(f,c)[0],f))
    ranked=sorted(candidates,key=lambda a:a[0]['objective'],reverse=True)
    chosen,new_flags=baseline,old_flags
    for r,f in ranked:
        cause_audit(r,f)
        if r['covers_all_training_causes'] and r['metrics'][label]['F1']>=baseline['metrics'][label]['F1']:
            chosen,new_flags=r,f
            break
    _,new_stats=assess(new_flags,chosen)
    report={'baseline':baseline,'selected':chosen,'strict_pairs':g['strict_pairs'],
            'wide_pairs':len(g['graph']),'cross_group_pairs':g['cross_group_pairs'],
            'baseline_diagnosis':diagnosis(old_flags),'selected_diagnosis':diagnosis(new_flags),
            'graph_only':next(r['metrics'][label]['F1'] for r,_ in candidates if r['graph']=='wide' and r['branch']=='base'),
            'alternatives':[r for r,_ in ranked[:15]]}
    common.log(mod,'v4 vs v5 OOF',baseline['metrics'][label]['F1'],chosen['metrics'][label]['F1'],
               {k:chosen[k] for k in config('strict','base',0.,threshold)},report['baseline_diagnosis'],report['selected_diagnosis'])
    return report,old_stats,new_stats


def validate(workers):
    index,pred=v3.load_training()
    out={'version':VERSION,'method':'TIoU on previous group-held-out crops and fold-restricted graph. Selection uses these same folds.'}
    before,after=[],[]
    for mod in MODS:
        out[mod],a,b=validate_mod(index,pred,mod,workers)
        before.extend(a)
        after.extend(b)
    out['baseline']=common.aggregate(before)
    out['selected']=common.aggregate(after)
    common.save_json(ART/'validation_v5.json',out)
    return out


def load_submissions():
    _,test,kit,_,keys=paths()
    manifests=[v3.read_json(path) for path in (v4.V2/'delivery_manifest_v2.json',v3.ART/'delivery_manifest_v3.json',v4.ART/'delivery_manifest_v4.json')]
    submissions=[]
    for m in manifests:
        p=Path(m['submission'])
        if common.sha256(p)!=m['sha256']:
            raise ValueError(f'Submission dependency hash mismatch {p}')
        obj=v3.read_json(p)
        if set(obj)!=set(keys):
            raise ValueError('Submission dependency has different key set')
        submissions.append(obj)
    return test.parent,kit,keys,submissions,[m['sha256'] for m in manifests]


def prior_test_scores(mod,keys,root,v2,previous,digests,workers):
    path=ART/f'test_v4_scores_{mod}.npz'
    if path.exists():
        pack=np.load(path)
        if list(pack['digests'])==digests and list(pack['keys'])==keys:
            return np.split(pack['scores'],np.cumsum(pack['sizes'])[:-1])
    s=v4.test_scores(mod,keys,root,v2,previous,.25 if mod=='IR' else 0.,workers)
    with path.with_suffix('.tmp').open('wb') as f:
        np.savez(f,keys=keys,scores=np.concatenate(s),sizes=[len(x) for x in s],digests=digests)
    os.replace(path.with_suffix('.tmp'),path)
    return s


def cell_test_scores(mod,keys,root,rows,branch,need_scene,workers):
    models=v3.load_pickle(cache_path(mod,'model')) if branch!='base' else []
    scene_models=v3.load_pickle(ART/'scene_models_IR.pkl') if need_scene else []
    out,scene=[],[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        def one(key):
            return describe(common.read_im(root/key),[r['points'] for r in rows[key]],mod)
        for start in range(0,len(keys),48):
            x=list(pool.map(one,keys[start:start+48]))
            sizes=[len(a) for a in x]
            if models:
                if sum(sizes):
                    feats=np.concatenate([a for a in x if len(a)])
                    s=np.mean([score(m,feats) for m in models],axis=0)
                    p=s.mean(1) if branch=='blend' else s[:,0 if branch=='linear' else 1]
                else:
                    p=np.empty(0)
                out.extend(np.split(p,np.cumsum(sizes)[:-1]))
            if scene_models:
                columns=(scene_models[0][0].n_features_in_-1)//4
                feat=np.stack([scene_vector(a,columns) for a in x])
                scene.extend(np.mean([m.predict_proba(s.transform(feat))[:,1] for s,m in scene_models],axis=0))
            if start%144==0:
                common.log('Cell test scores',mod,min(start+48,len(keys)),'/',len(keys))
    return out,scene


def test_graph(mod,keys,root,v2,digests,workers):
    path=ART/f'test_graph_{mod}.json'
    if path.exists():
        pack=v3.read_json(path)
        if pack['digests']==digests and pack['keys']==keys:
            return pack['strict'],pack['wide']
    items=[(root/k,[p['points'] for p in v2[k]]) for k in keys]
    strict,wide=make_graph(items,[0]*len(items),workers)
    common.save_json(path,{'digests':digests,'keys':keys,'strict':strict,'wide':wide})
    return strict,wide


def predict(report,workers):
    root,kit,keys,(v2,previous,v4pred),digests=load_submissions()
    result=dict(v4pred)
    audit,settings={},{}
    for mod in MODS:
        c=report[mod]['selected']
        settings[mod]={k:c[k] for k in SETTINGS}
        selected=[k for k in keys if k.split('/')[1]==mod]
        if c['graph']=='strict' and not (c['weight'] or c['rescue'] or c['size_delta'] or c['scene_delta']) and c['threshold']==BASE[mod][0]:
            audit[mod]={'promoted':0,'demoted':0}
            continue
        s=prior_test_scores(mod,selected,root,v2,previous,digests,workers)
        cells,scene=(None,None)
        if c['weight'] or c['rescue'] or c['scene_delta']:
            cells,scene=cell_test_scores(mod,selected,root,previous,c['branch'],bool(c['scene_delta']),workers)
        if c['weight']:
            s=v4.blend(s,cells,c['weight'])
        strict,wide=test_graph(mod,selected,root,v2,digests,workers)
        graph=wide if c['graph']=='wide' else strict
        views=evidence(s,graph,c['mode'])
        cell=smoothed(cells,evidence(cells,graph,c['mode']),c['strength']) if c['rescue'] else None
        sz=[widths([p['points'] for p in v2[k]]) for k in selected] if c['size_delta'] else None
        f=apply_policy(s,views,c,sizes=sz,cell=cell,scene=scene)
        label=metric.ANOM[mod]
        promoted=[]
        demoted=0
        for key,prediction in zip(selected,f):
            result[key]=[dict(p) for p in v4pred[key]]
            if len(prediction)!=len(result[key]):
                raise ValueError(f'Score rows differ from v4 geometry {key}')
            for i,(r,yes) in enumerate(zip(result[key],prediction)):
                old=r['label']==label
                if old and not yes:
                    r['label']='solar_panel'
                    r.pop('reason',None)
                    demoted+=1
                elif yes and not old:
                    r['label']=label
                    promoted.append((key,i))
        v4.add_reasons(result,promoted,root,mod)
        audit[mod]={'promoted':len(promoted),'demoted':demoted,'strict_pairs':len(strict),'used_pairs':len(graph)}
        common.log('Test v5 classification changes',mod,audit[mod])
    if not any(a['promoted'] or a['demoted'] for a in audit.values()):
        raise ValueError('Candidate produced no changed predictions')
    dest=ROOT/'產出'/'ChatGPT'/submission_filename(settings, common.stamp())
    common.save_json(dest,result)
    check=subprocess.run([sys.executable,str(kit/'make_submission.py'),'--check',str(dest),'--test-images',str(kit/'test_images.csv')],
                         capture_output=True,encoding='utf-8')
    (ART/'format_check_v5.txt').write_text(check.stdout+check.stderr,encoding='utf-8')
    common.log(check.stdout+check.stderr)
    check.check_returncode()
    manifest={'version':VERSION,'submission':str(dest),'sha256':common.sha256(dest),'images':len(result),
              'objects':dict(collections.Counter(p['label'] for rows in result.values() for p in rows)),
              'dependencies_sha256':digests,'settings':settings,'audit':audit,'heldout_v4':report['baseline'],
              'heldout_v5':report['selected'],'official_format_checker_exit_code':check.returncode,'public_score':None}
    common.save_json(ART/'delivery_manifest_v5.json',manifest)
    common.save_json(dest.with_suffix('.manifest.json'),manifest)
    common.log('FINAL SUBMISSION',dest)
    return dest


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('validate','predict','finish','cache','cache-graph'))
    p.add_argument('--workers',type=int,default=5)
    args=p.parse_args()
    ART.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(args.workers)
    with threadpool_limits(limits=args.workers):
        if args.stage in ('cache','cache-graph'):
            root,_,keys,(v2,previous,_),digests=load_submissions()
            for mod in ('EO','IR'):
                sub=[k for k in keys if k.split('/')[1]==mod]
                if args.stage=='cache':
                    prior_test_scores(mod,sub,root,v2,previous,digests,args.workers)
                else:
                    test_graph(mod,sub,root,v2,digests,args.workers)
        else:
            report=validate(args.workers) if args.stage!='predict' else v3.read_json(ART/'validation_v5.json')
            if args.stage!='validate':
                predict(report,args.workers)
