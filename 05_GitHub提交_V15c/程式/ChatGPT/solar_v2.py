"""SolarDefect v2.0.0: cleaned GT training + learned polygon localization + image heads."""
from __future__ import annotations
import argparse,collections,importlib.metadata,json,math,os,pickle,subprocess,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2,numpy as np,torch
from shapely.geometry import Polygon
from shapely.ops import unary_union
from sklearn.metrics import average_precision_score
import solar_v1 as common
from solar_v1_1 import improved_detect as old_detect
from solar_v2_data import ART,HERE,ROOT,H,W,CAUSES,prepare,paths,crop_module,radiometry
from solar_v2_net import load_classifier,train_classifier,device_available,seed_all
from solar_v2_seg import resize_frame,polygons_from_probability,load_segmenter,prepare_frames,train_segmenter
from solar_v2_thermal import describe,fit_thermal,predict_thermal,context_path

VERSION='v2.0.0'
MODS=['EO','IR']
ANOM={'EO':'crack','IR':'hotspot'}
CAUSE_INDEX={'EO':[0,1],'IR':[2,3,4,5]}

def sigmoid(z):return 1/(1+np.exp(-np.clip(z,-30,30)))

def evaluated_gt(m):return m.get('evaluation_gt',m['gt'])

def fuse_geometry(learned,contours):
    """Keep learned seams, snap matching outlines, and recover missed modules."""
    if not learned:return contours
    if not contours:return learned
    I,U,areas,oldareas=common.overlaps([common.as_polygon(p) for p in learned],[common.as_polygon(p) for p in contours])
    result=[];used=set();snap=[];unmatched=[]
    for i,p in enumerate(learned):
        j=int(U[i].argmax())
        if U[i,j]>=.66:
            if j not in used:result.append(contours[j]);used.add(j);snap.append(j)
            continue
        children=np.flatnonzero(I[i]/np.maximum(oldareas,1e-9)>.86)
        if len(children)>1 and I[i,children].sum()>.67*areas[i]:
            for j in children:
                if j not in used:result.append(contours[j]);used.add(int(j));snap.append(int(j))
        else:unmatched.append(i)
    for i in unmatched:
        if not snap or I[i,snap].max()/max(areas[i],1e-9)<.78:result.append(learned[i])
    for j,p in enumerate(contours):
        if j not in used and U[:,j].max()<.22 and I[:,j].sum()/max(oldareas[j],1e-9)<.34:result.append(p)
    return sorted(result,key=lambda p:(min(y for x,y in p),min(x for x,y in p)))

def geometries(im,mod,prob,config):
    if config['method']=='old':points=old_detect(im,8,1)
    else:
        padded,scale,shape=resize_frame(im,mod)
        fg=padded.max(2)>8
        method=config['method'];points=polygons_from_probability(prob,fg,scale,im.shape,config['threshold'],'direct' if method=='hybrid' else method)
        if method=='hybrid':points=fuse_geometry(points,old_detect(im,8,1))
    # Enforce platform limits deterministically; filter degenerate polygons.
    out=[]
    for p in points:
        poly=Polygon(p)
        if not poly.is_valid or poly.area<16:continue
        if len(p)>100:
            p=np.asarray(poly.simplify(1.5,preserve_topology=True).exterior.coords[:-1]).tolist()
        if 3<=len(p)<=100:out.append(p)
    if len(out)>500:out=sorted(out,key=lambda p:Polygon(p).area,reverse=True)[:500]
    return out

def geom_score_case(task):
    m,prob,config=task;im=common.read_im(m['image'])
    g=[{'label':'solar_panel','points':s['points']} for s in evaluated_gt(m)]
    p=[{'label':'solar_panel','points':x} for x in geometries(im,m['mod'],prob,config)]
    return common.tiou_stats(g,p)

def select_geometry(index,workers):
    dest=ART/'geometry_selection_v2.json'
    if dest.exists():return json.loads(dest.read_text(encoding='utf-8'))['selected']
    maps=np.load(ART/'oof_seg_probability.npy',mmap_mode='r');scores={};selected={}
    configs=[{'method':'old','threshold':0.}]+[{'method':method,'threshold':t} for method in ['direct','hybrid'] for t in [.40,.55,.70,.83]]+[{'method':'watershed','threshold':t} for t in [.55,.70]]
    for mod in MODS:
        subset=[]
        for group in sorted({m['split_group'] for m in index['frames']}):
            ids=[i for i,m in enumerate(index['frames']) if m['mod']==mod and m['split_group']==group]
            subset.extend(np.random.default_rng(20261111).choice(ids,min(16,len(ids)),replace=False).tolist())
        rows=[]
        for cfg in configs:
            tasks=[(index['frames'][i],maps[i],cfg) for i in subset]
            with ThreadPoolExecutor(max_workers=workers) as pool:stats=list(pool.map(geom_score_case,tasks))
            metric=common.aggregate(stats)['solar_panel'];rows.append({'config':cfg,'F1':metric['F1'],'precision':metric['precision'],'recall':metric['recall']})
            common.log('Geometry validation',mod,cfg,'F1',round(metric['F1'],5))
        best=max(rows,key=lambda r:r['F1']);selected[mod]=best['config'];scores[mod]={'sample_frames':len(subset),'variants':rows,'best':best}
    common.save_json(dest,{'selected':selected,'scores':scores,'metric':'class-agnostic TIoU on group-held-out train frames; original geometry used as GT'});return selected

@torch.inference_mode()
def classify_crops(crops,models,device,batch=48,tta=True):
    if not crops:return np.empty(0,np.float32),np.empty((0,len(CAUSES)),np.float32)
    all_scores=[];all_causes=[]
    mean=np.array([.485,.456,.406],np.float32);sd=np.array([.229,.224,.225],np.float32)
    for start in range(0,len(crops),batch):
        raw=np.stack(crops[start:start+batch])[:,:,:,::-1].astype(np.float32)/255
        arr=((raw-mean)/sd).transpose(0,3,1,2).copy();x=torch.from_numpy(arr).to(device)
        scores=[];causes=[]
        with torch.autocast(device_type=device,dtype=torch.float16,enabled=device=='cuda'):
            for model in models:
                z,r=model(x);scores.append(z.float().sigmoid());causes.append(r.float())
                if tta:
                    z,r=model(x.flip(-1));scores.append(z.float().sigmoid());causes.append(r.float())
        all_scores.append(torch.stack(scores).mean(0).cpu().numpy());all_causes.append(torch.stack(causes).mean(0).cpu().numpy())
    return np.concatenate(all_scores),np.concatenate(all_causes)

def prepare_oof_frame(task):
    m,prob,cfg=task;im=common.read_im(m['image']);mod=m['mod'];points=geometries(im,mod,prob,cfg)
    norm=radiometry(im,mod);crops=[crop_module(norm,p) for p in points]
    return m,points,crops

def oof_predict(index,configs,workers=4,partial=False):
    outpath=ART/'oof_pipeline_v2.json'
    if outpath.exists():return json.loads(outpath.read_text(encoding='utf-8'))
    device=device_available();maps=np.load(ART/'oof_seg_probability.npy',mmap_mode='r');out=[]
    for mod in MODS:
        context=fit_thermal(index,workers,mod)
        for fold in range(3):
            checkpoint_path=ART/'models'/f'clf_{mod}_fold{fold}.pt'
            if not checkpoint_path.with_suffix('.done.json').exists():
                if partial:continue
                raise RuntimeError(f'Classifier fold not ready: {mod} {fold}')
            fold_path=ART/f'oof_pipeline_{mod}_fold{fold}.json'
            if fold_path.exists():
                out.extend(json.loads(fold_path.read_text(encoding='utf-8')));continue
            fold_out=[]
            net=load_classifier(checkpoint_path,device)
            indices=[i for i,m in enumerate(index['frames']) if m['mod']==mod and m['fold']==fold]
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for start in range(0,len(indices),workers*2):
                    ids=indices[start:start+workers*2]
                    cases=list(pool.map(prepare_oof_frame,[(index['frames'][i],maps[i],configs[mod]) for i in ids]))
                    crops=[c for _,_,cs in cases for c in cs];scores,causes=classify_crops(crops,[net],device)
                    features=list(pool.map(lambda c:describe(c[2],c[1],mod),cases))
                    cscores=predict_thermal(context[fold],np.concatenate([x for x in features if len(x)]) if crops else np.empty((0,0)))
                    offset=0
                    for m,points,cs in cases:
                        n=len(points);fold_out.append({'key':m['key'],'mod':mod,'fold':fold,'group':m['group'],'points':points,
                            'probability':scores[offset:offset+n].tolist(),'context_probability':cscores[offset:offset+n].tolist(),
                            'cause':causes[offset:offset+n,CAUSE_INDEX[mod]].argmax(1).tolist() if n else []});offset+=n
                    if start%80==0:common.log('Pipeline OOF',mod,fold,min(start+len(ids),len(indices)),'/',len(indices))
            common.save_json(fold_path,fold_out);out.extend(fold_out)
            del net;torch.cuda.empty_cache()
    if len(out)==len(index['frames']):common.save_json(outpath,out)
    elif not partial:raise RuntimeError('Incomplete pipeline OOF output')
    common.log('Pipeline OOF frames available',len(out),'/',len(index['frames']));return out

def metric_cache(pred,gt,mod):
    polys=[common.as_polygon(p) for p in pred['points']];cache={};root_match=None
    for label in ['solar_panel',ANOM[mod]]:
        g=[s for s in gt if s['label']==label];gpoly=[common.as_polygon(s['points']) for s in g]
        inter,iou,ap,ag=common.overlaps(polys,gpoly)
        r=iou*inter/np.maximum(ag[None,:],1e-9)
        best=np.zeros(len(polys),np.int64);prec=np.zeros(len(polys),np.float64)
        if len(polys) and len(gpoly):
            best=inter.argmax(1)
            for i,j in enumerate(best):
                if inter[i,j]<=0:continue
                other=[gpoly[k] for k in np.flatnonzero(inter[i]>0) if k!=j]
                o=polys[i].intersection(unary_union(other).difference(gpoly[j])).area/max(ap[i],1e-9) if other else 0
                prec[i]=iou[i,j]*(1-o)
        cache[label]=(inter,r,best,prec,len(gpoly))
        if label!= 'solar_panel':root_match=(iou,[common.subtype(label,s.get('reason')) for s in g])
    return cache,root_match

def cached_stats(entry,positive,mod):
    out={label:[0.,0.,0,0] for label in common.CLASSES}
    for label in ['solar_panel',ANOM[mod]]:
        I,R,best,prec,ng=entry[label];selected=np.flatnonzero(positive if label!= 'solar_panel' else ~positive)
        if len(selected) and ng:
            j=np.arange(ng);i=selected[I[selected].argmax(0)];rs=float(R[i,j].sum())
            tmp=np.zeros(ng,np.float64);np.maximum.at(tmp,best[selected],prec[selected]);ps=float(tmp.sum())
        else:rs=ps=0.
        out[label]=[rs,ps,ng,len(selected)]
    return out

def match_causes(cache,positive,guess,mod):
    iou,cause=cache;ids=np.flatnonzero(positive)
    pairs=[(float(iou[i,j]),int(i),int(j)) for i in ids for j in np.flatnonzero(iou[i]>=.5)]
    used_p=set();used_g=set();matched=collections.Counter();correct=collections.Counter()
    for _,i,j in sorted(pairs,key=lambda x:(-x[0],x[2],x[1])):
        if i in used_p or j in used_g:continue
        used_p.add(i);used_g.add(j);matched[cause[j]]+=1
        if CAUSES[CAUSE_INDEX[mod][guess[i]]]==cause[j]:correct[cause[j]]+=1
    return matched,correct

def selftest():
    common.selftest()
    # Two touching modules with a learned low-probability seam must not merge.
    p=np.zeros((96,112),np.uint8);p[15:75,10:48]=240;p[15:75,52:90]=240
    fg=np.zeros_like(p);fg[15:75,10:90]=1
    for method in ['direct','watershed']:
        boxes=polygons_from_probability(p,fg,1.,(96,112,3),.55,method)
        assert len(boxes)==2,(method,boxes)
        assert all(Polygon(q).area>1000 for q in boxes)
        assert len(fuse_geometry(boxes,[[[10,15],[90,15],[90,75],[10,75]]]))==2
    gt=[{'label':'solar_panel','points':[[0,0],[10,0],[10,12],[0,12]]},
        {'label':'crack','points':[[10,0],[20,0],[20,12],[10,12]],'reason':'模組表面局部破損。'}]
    pp={'points':[[[0,0],[9,0],[9,12],[0,12]],[[9,0],[20,0],[20,12],[9,12]]]}
    cache,root=metric_cache(pp,gt,'EO');a=cached_stats(cache,np.array([False,True]),'EO')
    b=common.tiou_stats(gt,[{'label':x,'points':y} for x,y in zip(['solar_panel','crack'],pp['points'])]);assert all(np.allclose(a[k],b[k]) for k in a)
    m,c=match_causes(root,np.array([False,True]),[0,1],'EO');assert m['crack_surface']==c['crack_surface']==1
    common.log('v2 tests passed: split touching regions, cached TIoU, one-to-one cause matching')

def score_oof(index,predictions,configs,workers):
    by_key={m['key']:m for m in index['frames']};thresholds={};report={'version':VERSION,'geometry':configs,'public_score_reference_v1_1':.1321394,'public_rank_reference_v1_1':'200/211',
        'method':'Three group-held-out folds; all valid original annotation polygons, class-specific official-style TIoU. Geometry and thresholds selected internally on OOF.'}
    stats_final=[];mixes={}
    for mod in MODS:
        pp=[p for p in predictions if p['mod']==mod]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            caches=list(pool.map(lambda p:metric_cache(p,evaluated_gt(by_key[p['key']]),mod),pp))
        probabilities=[np.asarray(p['probability'],np.float64) for p in pp];guesses=[p['cause'] for p in pp]
        causes_total=collections.Counter(c for _,r in caches for c in r[1])
        # Compare cached calculation with the original scoring implementation on real frames.
        for p,probs,(cache,r) in list(zip(pp,probabilities,caches))[:8]:
            positive=probs>=.5
            rows=[{'label':ANOM[mod] if yes else 'solar_panel','points':pts} for yes,pts in zip(positive,p['points'])]
            a=cached_stats(cache,positive,mod);b=common.tiou_stats(evaluated_gt(by_key[p['key']]),rows)
            if any(not np.allclose(a[k],b[k],rtol=1e-9,atol=1e-9) for k in a):raise AssertionError('Cached metric disagreement on '+p['key'])
        rows=[];allstats=[];context_probs=[np.asarray(p['context_probability'],np.float64) for p in pp]
        for alpha in [0.,.25,.5,.75,1.]:
            mixed=[(1-alpha)*p+alpha*q for p,q in zip(probabilities,context_probs)]
            for t in np.round(np.arange(.10,.951,.05),2):
                stats=[];m=collections.Counter();c=collections.Counter()
                for probs,guess,(cache,root) in zip(mixed,guesses,caches):
                    pos=probs>=t;stats.append(cached_stats(cache,pos,mod));a,b=match_causes(root,pos,guess,mod);m.update(a);c.update(b)
                metric=common.aggregate(stats);coverage=sum(m[k]>0 for k in causes_total)/max(len(causes_total),1)
                objective=(metric['solar_panel']['F1']+2*metric[ANOM[mod]]['F1'])/3
                rows.append({'threshold':float(t),'context_weight':alpha,'loc_objective':objective,'root_coverage':coverage,'metric':metric,'matches_by_derived_cause':dict(m),'correct_subtype_by_derived_cause':dict(c)})
                allstats.append(stats)
        # Prefer full observed cause coverage, unless every operating point misses a type.
        indices=[i for i,r in enumerate(rows) if r['root_coverage']==1] or list(range(len(rows)))
        bi=max(indices,key=lambda i:rows[i]['loc_objective']+.03*rows[i]['root_coverage']);best=rows[bi];thresholds[mod]=best['threshold'];mixes[mod]=best['context_weight'];stats_final+=allstats[bi]
        fold_ap={}
        for fold in range(3):
            val=np.load(ART/f'oof_clf_{mod}_fold{fold}.npz')
            fold_ap[str(fold)]={'gt_crop_AP':float(average_precision_score(val['labels'],val['logits'])),'positive':int(val['labels'].sum()),'modules':len(val['labels'])}
        report[mod]={'threshold_grid':rows,'selected':best,'derived_cause_GT_counts':dict(causes_total),'classifier_gt_crop_AP_by_fold':fold_ap}
        common.log('Selected operating point',mod,best)
    report['thresholds']=thresholds;report['context_weights']=mixes;report['pooled_group_OOF_localization']=common.aggregate(stats_final)
    report['text_metric_limit']='Root-cause coverage and subtype accuracy are on derived training categories only. Official reference groups and BERTScore are unavailable; no official total score is estimated.'
    common.save_json(ART/'validation_v2.json',report);common.log('FINAL OOF',report['pooled_group_OOF_localization']);return report

@torch.inference_mode()
def segment_batch(images,mod,models,device):
    if not models:return [None]*len(images)
    rgb=np.stack([resize_frame(im,mod)[0][:,:,::-1] for im in images]).astype(np.float32)/127.5-1
    flag=np.full((*rgb.shape[:3],1),float(mod=='IR'),np.float32)
    x=torch.from_numpy(np.concatenate([rgb,flag],3).transpose(0,3,1,2).copy()).to(device)
    with torch.autocast(device_type=device,dtype=torch.float16,enabled=device=='cuda'):
        p=torch.stack([m(x).float().sigmoid() for m in models]).mean(0).cpu().numpy()[:,0]
    return [np.round(q*255).astype(np.uint8) for q in p]

def infer_test(report,workers=4):
    train,test,kit,groups,keys=paths();device=device_available();out={}
    loc=report['geometry'];th=report['thresholds'];mixes=report['context_weights'];seg=[load_segmenter(ART/'models'/f'seg_fold{f}.pt',device) for f in range(3)] if any(v['method']!='old' for v in loc.values()) else []
    for mod in MODS:
        models=[load_classifier(ART/'models'/f'clf_{mod}_fold{f}.pt',device) for f in range(3)]
        alpha=mixes[mod];context=[]
        if alpha>0:
            with open(context_path(mod),'rb') as f:context=pickle.load(f)
        ids=[k for k in keys if k.split('/')[1]==mod]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0,len(ids),4):
                subset=ids[start:start+4];images=list(pool.map(common.read_im,[test.parent/k for k in subset]))
                maps=segment_batch(images,mod,seg if loc[mod]['method']!='old' else [],device)
                fake=[{'image':str(test.parent/k),'key':k,'mod':mod} for k in subset]
                def one(x):
                    m,im,prob=x;p=geometries(im,mod,prob,loc[mod]);norm=radiometry(im,mod)
                    return m,p,[crop_module(norm,q) for q in p]
                cases=list(pool.map(one,zip(fake,images,maps)));crops=[c for _,_,cs in cases for c in cs]
                if alpha>0 and crops:
                    features=list(pool.map(lambda c:describe(c[2],c[1],mod),cases))
                    X=np.concatenate([x for x in features if len(x)]);cscores=np.mean([predict_thermal(m,X) for m in context],0)
                else:cscores=np.zeros(len(crops))
                if alpha==1:
                    scores=cscores;positive=np.flatnonzero(scores>=th[mod]);causes=np.zeros((len(crops),len(CAUSES)))
                    if len(positive):causes[positive]=classify_crops([crops[i] for i in positive],models,device)[1]
                else:
                    scores,causes=classify_crops(crops,models,device);scores=(1-alpha)*scores+alpha*cscores
                offset=0
                for m,points,cs in cases:
                    rows=[]
                    for i,p in enumerate(points):
                        j=offset+i;label=ANOM[mod] if scores[j]>=th[mod] else 'solar_panel';row={'label':label,'points':p}
                        if label!='solar_panel':
                            code=CAUSE_INDEX[mod][int(causes[j,CAUSE_INDEX[mod]].argmax())];row['reason']=common.REASONS[CAUSES[code]]
                        rows.append(row)
                    out[m['key']]=rows;offset+=len(points)
                if start%80==0:common.log('Test inference',mod,min(start+len(subset),len(ids)),'/',len(ids))
        del models;torch.cuda.empty_cache()
    if set(out)!=set(keys):raise ValueError('Test filename coverage mismatch')
    loc_tag=lambda cfg:'old' if cfg['method']=='old' else cfg['method'][0]+str(int(round(100*cfg['threshold'])))
    stamp=common.stamp();name=f'summit_{VERSION}_gtclean_effb0_3fold_e8_s6_EO{loc_tag(loc["EO"])}-{th["EO"]:.2f}m{mixes["EO"]:.2f}_IR{loc_tag(loc["IR"])}-{th["IR"]:.2f}m{mixes["IR"]:.2f}_{stamp}.json'
    dest=ROOT/'產出'/'ChatGPT'/name;common.save_json(dest,out)
    check=subprocess.run([sys.executable,str(kit/'make_submission.py'),'--check',str(dest),'--test-images',str(kit/'test_images.csv')],capture_output=True,text=True,encoding='utf-8')
    (ART/'submission_format_check_v2.txt').write_text(check.stdout+'\n'+check.stderr,encoding='utf-8');common.log(check.stdout)
    if check.returncode:raise RuntimeError('Official submission format check failed')
    counts=dict(collections.Counter(r['label'] for rows in out.values() for r in rows))
    causes=dict(collections.Counter(r['reason'] for rows in out.values() for r in rows if r.get('reason')))
    ckpts=sorted(p for p in (ART/'models').glob('*.pt') if not p.name.endswith('.last.pt'))
    manifest={'version':VERSION,'submission':str(dest),'sha256':common.sha256(dest),'images':len(out),'objects':counts,'reason_counts':causes,'bytes':dest.stat().st_size,
        'geometry':loc,'thresholds':th,'context_weights':mixes,'checkpoint_sha256':{p.name:common.sha256(p) for p in ckpts},'source_sha256':{p.name:common.sha256(p) for p in HERE.glob('solar_v2*.py')},
        'context_model_sha256':{context_path(mod).name:common.sha256(context_path(mod)) for mod in MODS},
        'official_format_checker_exit_code':check.returncode,'public_score':None,'leaderboard_uploaded':False,'automatic_inference':True,
        'validation':report['pooled_group_OOF_localization'],'previous_public_score_reported_by_user':.1321394,'previous_public_rank_reported_by_user':'200/211',
        'environment':{'python':sys.version,'packages':{k:importlib.metadata.version(k) for k in ['numpy','opencv-python','scikit-learn','torch','timm','shapely','safetensors']}}}
    common.save_json(ART/'delivery_manifest_v2.json',manifest);common.save_json(dest.with_suffix('.manifest.json'),manifest)
    common.log('FINAL SUBMISSION',dest,counts);return manifest

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['all','segment','geometry','oof','validate','finish','predict','selftest'],default='all',nargs='?');p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    seed_all(20261111);selftest()
    if a.mode=='selftest':return
    done_models=[ART/'models'/f'clf_{mod}_fold{f}.done.json' for mod in MODS for f in range(3)]+[ART/'models'/f'seg_fold{f}.done.json' for f in range(3)]
    if a.mode=='predict' or (a.mode=='all' and (ART/'validation_v2.json').exists() and all(p.exists() for p in done_models)):
        infer_test(json.loads((ART/'validation_v2.json').read_text(encoding='utf-8')),a.workers);return
    index=prepare(a.workers)
    if a.mode=='all':
        for fold in range(3):
            for mod in MODS:train_classifier(index,mod,fold)
    if a.mode in ['all','segment']:
        prepare_frames(index,a.workers)
        for fold in range(3):train_segmenter(index,fold)
    if a.mode in ['geometry','oof']:
        if not all(p.exists() for p in done_models[-3:]):raise RuntimeError('All three localization folds must finish first')
        config=select_geometry(index,a.workers)
        if a.mode=='oof':oof_predict(index,config,a.workers,partial=True)
    if a.mode in ['all','validate','finish']:
        config=select_geometry(index,a.workers);pred=oof_predict(index,config,a.workers);report=score_oof(index,pred,config,a.workers)
        if a.mode in ['all','finish']:infer_test(report,a.workers)

if __name__=='__main__':main()
