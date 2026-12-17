"""Validate and apply defect classifiers and within-split view evidence."""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import torch

import solar_v1 as common
import solar_v2 as baseline
import solar_v3 as prior
from solar_v2_data import ART as V2, ROOT, crop_module, paths, radiometry
from solar_v2_net import device_available, load_classifier
from solar_v2_thermal import describe, predict_thermal
from solar_v3_geometry import refine
from solar_v4_thermal import ART, RIM, context_maps, load_net, score
from solar_v4_views import make_graph, make_tracks, track_stats, train_graph, view_stats


VERSION = 'v4.0.0'


def cached_frame(task):
    f, p = task
    points = refine(common.read_im(f['image']), p['points'], RIM)
    return baseline.metric_cache({'points': points}, baseline.evaluated_gt(f), f['mod'])


def blend(old, thermal, weight):
    return [a*(1-weight)+b*weight for a,b in zip(old,thermal)]


def decision(scores, neighbor, threshold, mode, strength):
    med, second, count = neighbor
    result = []
    for s, m, t, n in zip(scores, med, second, count):
        p = s >= threshold
        if mode in ('mean','track'):
            p = (1-strength)*s+strength*m >= threshold
        elif mode == 'support':
            p = p | ((n >= 2) & (t*strength >= threshold))
        elif mode == 'vote':
            p = p | ((n >= 2) & (t == 1) & (m >= .5))
            if strength:
                p = p & ~((n >= 3) & (t == 0) & (m == 0))
        result.append(p)
    return result


def evaluate_mod(index, predicted, mod, workers):
    g = train_graph(mod, workers)
    by_key = {f['key']: f for f in index['frames']}
    frames = [by_key[k] for k in g['keys']]
    ps = [predicted[f['key']] for f in frames]
    sizes = [len(p['points']) for p in ps]
    split = np.cumsum(sizes)[:-1]
    base = [prior.baseline_scores(p, mod) for p in ps]
    if mod == 'EO':
        pack = np.load(prior.ART/'features_EO.npz')
        if list(pack['keys']) != g['keys']:
            raise ValueError('EO baseline frame order mismatch')
        extra = np.load(prior.ART/'oof_scores_EO.npy')[:,1]
        base = blend(base, np.split(extra, split), .5)
    else:
        pack = np.load(ART/'thermal_maps.npz')
        if list(pack['keys']) != g['keys']:
            raise ValueError('IR model frame order mismatch')
        extra = np.load(ART/'thermal_cnn_oof.npy')
    old_flags = [s >= .2 for s in base]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        cache, roots = zip(*pool.map(cached_frame, zip(frames, ps)))
    groups = collections.defaultdict(list)
    for i, f in enumerate(frames):
        groups[f['split_group']].append(i)
    label = baseline.ANOM[mod]
    complete = set().union(*(set(r[1]) for r in roots))

    def metrics(flags, conf):
        stats = [baseline.cached_stats(c, p, mod) for c,p in zip(cache,flags)]
        all_metrics = common.aggregate(stats)
        by_group = {g:common.aggregate([stats[i] for i in ids])[label] for g,ids in groups.items()}
        macro = np.mean([r['F1'] for r in by_group.values() if r['GT'] >= 4])
        objective = .80*all_metrics[label]['F1'] + .15*macro + .05*all_metrics['solar_panel']['F1']
        return {**conf, 'metrics':all_metrics,'group_metrics':by_group,'objective':float(objective)}, stats

    def coverage(row, flags):
        cause = collections.Counter()
        for r,p,s in zip(roots,flags,ps):
            c,_ = baseline.match_causes(r,p,s['cause'],mod)
            cause.update(c)
        row['cause_matches'] = dict(cause)
        row['covers_all_training_causes'] = complete <= set(cause)

    def diagnosis(flags):
        count = collections.Counter()
        for (iou,_), p in zip(roots, flags):
            loc = (iou>=.5).any(0)
            matched = (iou[p]>=.5).any(0)
            count['defects_with_candidate_IoU50'] += int(loc.sum())
            count['defects_without_candidate_IoU50'] += int((~loc).sum())
            count['defects_missed_by_classification_IoU50'] += int((loc & ~matched).sum())
            count['predictions_without_defect_IoU50'] += int((~(iou[p]>=.5).any(1)).sum())
        return dict(count)

    old_conf = {'weight':0., 'threshold':.2, 'mode':'single', 'strength':0.}
    old, old_stats = metrics(old_flags, old_conf)
    coverage(old, old_flags)
    rows = [(old, old_flags)]

    def add(scores, views, weight, t, mode, strength):
        flags = decision(scores, views, t, mode, strength)
        conf = {'weight':weight,'threshold':t,'mode':mode,'strength':strength}
        row,_ = metrics(flags,conf)
        rows.append((row,flags))

    votes = [p.astype(float) for p in old_flags]
    vote_views = view_stats(votes, g['graph'])
    tracks = make_tracks(sizes,g['graph'])
    for strength in (0., 1.):
        add(votes, vote_views, 0., .5, 'vote', strength)
    weights = (0., .25, .5, .75, 1.) if mod == 'IR' else (0.,)
    thermal = np.split(extra, split) if mod == 'IR' else base
    for w in weights:
        s = blend(base, thermal, w)
        v = view_stats(s, g['graph'])
        tr = track_stats(s,tracks)
        # EO also tests hard votes, allowing reuse of the exact submitted labels.
        thresholds = (.08,.12,.16,.20,.24,.29,.35,.43,.54,.65) if mod=='IR' else (.16,.20,.24,.30)
        for t in thresholds:
            for mode, strength in (('single',0.),('mean',.6),('support',.9)):
                if mod == 'EO' and mode == 'single':
                    continue
                add(s,v,w,t,mode,strength)
            add(s,tr,w,t,'track',.65)
    ranked = sorted(rows, key=lambda x:x[0]['objective'], reverse=True)
    best, flags = old, old_flags
    for row,p in ranked:
        coverage(row,p)
        if row['covers_all_training_causes'] and row['metrics'][label]['F1'] >= old['metrics'][label]['F1']:
            best,flags = row,p
            break
    _, best_stats = metrics(flags,best)
    report = {'baseline':old,'selected':best, 'geometry_pairs':len(g['graph']), 'tracks':len(tracks),
              'baseline_diagnosis':diagnosis(old_flags),'selected_diagnosis':diagnosis(flags),
              'alternatives':[r for r,_ in ranked[:12]]}
    common.log(mod, 'OOF', old['metrics'][label]['F1'], '->', best['metrics'][label]['F1'],
               {k:best[k] for k in old_conf}, report['baseline_diagnosis'], report['selected_diagnosis'])
    return report, old_stats, best_stats


def validate(workers):
    index, predicted = prior.load_training()
    result = {'version':VERSION}
    before, after = [], []
    for mod in ('IR','EO'):
        result[mod], a, b = evaluate_mod(index, predicted, mod, workers)
        before.extend(a)
        after.extend(b)
    result['baseline'] = common.aggregate(before)
    result['selected'] = common.aggregate(after)
    result['method'] = 'Official-style TIoU on group-held-out predictions. Matching restricted to each held-out fold. Parameters selected on these predictions.'
    common.save_json(ART/'validation_v4.json',result)
    return result


def test_scores(mod, keys, root, v2, v3, weight, workers):
    device = device_available()
    need_base = weight < 1
    models = prior.load_pickle(V2/('thermal_models_v2.pkl' if mod=='IR' else 'surface_context_models_v2.pkl')) if need_base else []
    old_cnn = [load_classifier(V2/'models'/f'clf_EO_fold{f}.pt', device) for f in range(3)] if mod=='EO' else []
    new_cnn = [load_net(ART/f'thermal_cnn_fold{f}.pt',device) for f in range(3)] if mod=='IR' and weight else []
    boost = prior.load_pickle(prior.ART/'models_EO.pkl') if mod=='EO' else []

    def prepare(k):
        im = common.read_im(root/k)
        points = [r['points'] for r in v2[k]]
        crops = []
        desc = None
        maps = None
        if need_base and points:
            normalized = radiometry(im,mod)
            crops = [crop_module(normalized,p) for p in points]
            desc = describe(crops,points,mod)
        if new_cnn:
            maps = context_maps(im,[r['points'] for r in v3[k]])
        if boost:
            desc = (desc,prior.describe(im,points,mod))
        return crops,desc,maps

    output = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0,len(keys),24):
            batch = list(pool.map(prepare,keys[start:start+24]))
            counts = [len(v2[k]) for k in keys[start:start+24]]
            base = np.zeros(sum(counts))
            if need_base and sum(counts):
                feats = np.concatenate([(x[1][0] if boost else x[1]) for x,n in zip(batch,counts) if n])
                base = np.mean([predict_thermal(m,feats) for m in models],0)
            if old_cnn and sum(counts):
                net,_ = baseline.classify_crops([p for x in batch for p in x[0]],old_cnn,device)
                x = np.concatenate([r[1][1] for r,n in zip(batch,counts) if n])
                b = np.mean([m[2].predict_proba(x)[:,1] for m in boost],axis=0)
                base = .5*(.75*base+.25*net)+.5*b
            if new_cnn and sum(counts):
                x = np.concatenate([r[2] for r,n in zip(batch,counts) if n])
                base = (1-weight)*base+weight*np.mean([score(net,x,device) for net in new_cnn],axis=0)
            output.extend(np.split(base,np.cumsum(counts)[:-1]))
            if start%120==0:
                common.log('Test defect scores',mod,min(start+24,len(keys)),'/',len(keys))
    return output


def add_reasons(result, changes, root, mod):
    if not changes:
        return
    device = device_available()
    models = [load_classifier(V2/'models'/f'clf_{mod}_fold{f}.pt',device) for f in range(3)]
    crops = []
    for key,i in changes:
        im = radiometry(common.read_im(root/key),mod)
        crops.append(crop_module(im,result[key][i]['points']))
    _, reason = baseline.classify_crops(crops,models,device)
    allowed = baseline.CAUSE_INDEX[mod]
    for (key,i), j in zip(changes,reason[:,allowed].argmax(1)):
        result[key][i]['reason'] = common.REASONS[baseline.CAUSES[allowed[j]]]


def predict(report, workers):
    _,test,kit,_,keys = paths()
    v2m = prior.read_json(V2/'delivery_manifest_v2.json')
    v3m = prior.read_json(prior.ART/'delivery_manifest_v3.json')
    v2path,v3path = Path(v2m['submission']),Path(v3m['submission'])
    for p,m in ((v2path,v2m),(v3path,v3m)):
        if common.sha256(p) != m['sha256']:
            raise ValueError(f'Dependency hash mismatch {p}')
    v2,v3 = prior.read_json(v2path),prior.read_json(v3path)
    audit, result = {}, dict(v3)
    for mod in ('IR','EO'):
        sub = [k for k in keys if k.split('/')[1] == mod]
        c = report[mod]['selected']
        weight, threshold, mode, strength = (c[k] for k in ('weight','threshold','mode','strength'))
        if (weight,threshold,mode)==(0.,.2,'single'):
            audit[mod] = {'promoted':0,'demoted':0}
            continue
        defect = baseline.ANOM[mod]
        before = [np.asarray([p['label']==defect for p in v3[k]],dtype=bool) for k in sub]
        if mode == 'vote':
            s = [p.astype(float) for p in before]
        else:
            s = test_scores(mod,sub,test.parent,v2,v3,weight,workers)
        g = make_graph([(test.parent/k,[p['points'] for p in v2[k]]) for k in sub], [0]*len(sub),workers) if mode!='single' else []
        if mode == 'track':
            evidence = track_stats(s,make_tracks([len(a) for a in s],g))
        else:
            evidence = view_stats(s,g)
        flags = decision(s,evidence,threshold,mode,strength)
        new = []
        demoted = 0
        for key,old,sel in zip(sub,before,flags):
            result[key] = [dict(r) for r in v3[key]]
            for i in np.flatnonzero(old & ~sel):
                result[key][i]['label'] = 'solar_panel'
                result[key][i].pop('reason',None)
                demoted += 1
            for i in np.flatnonzero(sel & ~old):
                result[key][i]['label'] = defect
                new.append((key,i))
        add_reasons(result,new,test.parent,mod)
        audit[mod] = {'promoted':len(new),'demoted':demoted,'verified_view_pairs':len(g)}
        common.log('Test label changes',mod,audit[mod])
    if set(result) != set(keys):
        raise ValueError('Test key set differs from official test set')
    if not any(a['promoted'] or a['demoted'] for a in audit.values()):
        raise ValueError('Selected settings yielded no test label changes')
    settings = {mod:{k:report[mod]['selected'][k] for k in ('weight','threshold','mode','strength')} for mod in ('IR','EO')}
    tags = [f'{m}{c["mode"]}w{c["weight"]:.2f}t{c["threshold"]:.2f}s{c["strength"]:.2f}' for m,c in settings.items()]
    dest = ROOT/'產出'/'ChatGPT'/f'summit_{VERSION}_{"_".join(tags)}_{common.stamp()}.json'
    common.save_json(dest,result)
    check = subprocess.run([sys.executable,str(kit/'make_submission.py'),'--check',str(dest),'--test-images',str(kit/'test_images.csv')],
                           capture_output=True,encoding='utf-8')
    (ART/'format_check_v4.txt').write_text(check.stdout+check.stderr,encoding='utf-8')
    common.log(check.stdout+check.stderr)
    check.check_returncode()
    manifest = {'version':VERSION,'submission':str(dest),'sha256':common.sha256(dest),
                'images':len(result),'objects':dict(collections.Counter(p['label'] for r in result.values() for p in r)),
                'audit':audit,'settings':settings,'v3_sha256':v3m['sha256'],'v2_sha256':v2m['sha256'],
                'heldout_v3':report['baseline'],'heldout_v4':report['selected'],
                'official_format_checker_exit_code':check.returncode,'public_score':None}
    common.save_json(ART/'delivery_manifest_v4.json',manifest)
    common.save_json(dest.with_suffix('.manifest.json'),manifest)
    common.log('FINAL SUBMISSION',dest)
    return dest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('validate','predict','finish'))
    parser.add_argument('--workers',type=int,default=5)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(args.workers)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=args.workers):
        report = validate(args.workers) if args.stage!='predict' else prior.read_json(ART/'validation_v4.json')
        if args.stage!='validate':
            predict(report,args.workers)
