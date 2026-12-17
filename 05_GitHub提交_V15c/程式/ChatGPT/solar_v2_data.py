"""Audited training-only cleaning, stable group splits and high-resolution crops."""
from __future__ import annotations
import collections,csv,hashlib,json,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2,numpy as np
from sklearn.model_selection import GroupKFold
from shapely.geometry import Polygon,box
import solar_v1 as common

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
ART=HERE/'artifacts_v2.0.0'
W,H=144,224
CAUSES=list(common.REASONS)

def paths():
    data=next(ROOT/n for n in ['資料集','資料'] if (ROOT/n).is_dir())
    train=next(p for p in data.rglob('train') if (p/'EO/label').is_dir())
    test=next(p for p in data.rglob('test') if (p/'EO/image').is_dir())
    kit=next(data.rglob('make_submission.py')).parent
    groups={r['frame_id']:r['group'] for r in csv.DictReader(next(data.rglob('train_groups.csv')).open(encoding='utf-8-sig'))}
    keys=[r['filename'] for r in csv.DictReader((kit/'test_images.csv').open(encoding='utf-8-sig'))]
    return train,test,kit,groups,keys

def polygon_quad(points):
    p=np.asarray(points,np.float32);hull=cv2.convexHull(p).reshape(-1,2)
    if len(hull)!=4:hull=cv2.boxPoints(cv2.minAreaRect(hull))
    center=hull.mean(0);hull=hull[np.argsort(np.arctan2(hull[:,1]-center[1],hull[:,0]-center[0]))]
    hull=np.roll(hull,-np.argmin(hull.sum(1)),0)
    if np.linalg.norm(hull[1]-hull[0])>np.linalg.norm(hull[2]-hull[1]):hull=np.roll(hull,-1,0)
    return hull.astype(np.float32)

def radiometry(im,mod):
    if mod=='EO':return im
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);fg=gray[im.max(2)>8]
    if len(fg)<100:return im
    lo,hi=np.quantile(fg,[.01,.99]);span=max(float(hi-lo),20)
    normalized=np.clip((gray.astype(np.float32)-lo)*230/span+12,0,255).astype(np.uint8)
    normalized[im.max(2)<=5]=0
    # Preserve the relative thermal image; no normalization per defect crop.
    return cv2.cvtColor(normalized,cv2.COLOR_GRAY2BGR)

def crop_module(im,points):
    p=polygon_quad(points);center=p.mean(0);p=center+(p-center)*1.025
    dst=np.array([[0,0],[W-1,0],[W-1,H-1],[0,H-1]],np.float32)
    return cv2.warpPerspective(im,cv2.getPerspectiveTransform(p,dst),(W,H))

def phash(im):
    small=cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(32,32)).astype(np.float32)
    d=cv2.dct(small)[:8,:8].ravel()[1:]
    return np.packbits(d>np.median(d)).tobytes().hex()

def clean_frame(task):
    p,mod,group=task;image=p.parent.parent/'image'/f'{p.stem}.jpg'
    issues=[];raw=image.read_bytes();sha=hashlib.sha256(raw).hexdigest()
    im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    if im is None:return None,[],[{'file':str(image),'action':'exclude_image','reason':'decode_failure'}]
    height,width=im.shape[:2];d=json.loads(p.read_text(encoding='utf-8-sig'));shapes=[];seen=set()
    if (d.get('imageWidth'),d.get('imageHeight'))!=(width,height):
        issues.append({'file':str(p),'action':'use_decoded_dimensions','declared':[d.get('imageWidth'),d.get('imageHeight')],'decoded':[width,height]})
    for j,s in enumerate(d.get('shapes',[])):
        label=str(s.get('label','')).strip()
        if label not in ['solar_panel','crack','hotspot'] or (mod=='EO' and label=='hotspot') or (mod=='IR' and label=='crack'):
            issues.append({'file':str(p),'object':j,'action':'exclude_training_object','reason':'invalid_modality_class','label':label});continue
        a=np.asarray(s.get('points',[]),dtype=float)
        if a.ndim!=2 or a.shape[1]!=2 or len(a)<3 or not np.isfinite(a).all():
            issues.append({'file':str(p),'object':j,'action':'exclude_training_object','reason':'invalid_coordinates'});continue
        poly=Polygon(a)
        if not poly.is_valid:
            poly=poly.buffer(0)
            issues.append({'file':str(p),'object':j,'action':'repair_polygon','reason':'invalid_topology'})
        clipped=poly.intersection(box(0,0,width-1,height-1))
        if clipped.is_empty or clipped.area<16 or clipped.geom_type!='Polygon':
            issues.append({'file':str(p),'object':j,'action':'exclude_training_object','reason':'empty_tiny_or_multipart_polygon'});continue
        if abs(clipped.area-poly.area)>1:
            issues.append({'file':str(p),'object':j,'action':'clip_to_image','original_area':poly.area,'clipped_area':clipped.area})
        points=np.round(np.asarray(clipped.exterior.coords[:-1]),4).tolist()
        key=(label,tuple(map(tuple,np.round(points,2))))
        if key in seen:
            issues.append({'file':str(p),'object':j,'action':'deduplicate_annotation','reason':'same_label_coordinates'});continue
        seen.add(key)
        reason=s.get('reason') or ''
        reason=str(reason).replace('\u200b','').replace('\ufeff','').strip()
        cause=common.subtype(label,reason)
        shapes.append({'label':label,'points':points,'reason':reason,'cause':cause,'source_object':j,'train_eligible':True})
    # Only quarantine almost identical regions with contradictory class labels.
    if shapes:
        polys=[Polygon(s['points']) for s in shapes]
        _,ious,_,_=common.overlaps(polys,polys)
        for i in range(len(shapes)):
            for j in range(i):
                if shapes[i]['label']!=shapes[j]['label'] and ious[i,j]>.95:
                    shapes[i]['train_eligible']=shapes[j]['train_eligible']=False
                    issues.append({'file':str(p),'objects':[i,j],'action':'quarantine_training_labels','reason':'same_region_conflicting_classes','iou':float(ious[i,j])})
    norm=radiometry(im,mod)
    crops=[crop_module(norm,s['points']) for s in shapes]
    meta={'key':f'train/{mod}/image/{p.stem}.jpg','image':str(image),'mod':mod,'frame':p.stem,'group':group,
          'sha256':sha,'phash':phash(im),'width':width,'height':height,'gt':shapes,
          'evaluation_gt':[{'label':s['label'],'points':s['points'],'reason':s.get('reason')} for s in d.get('shapes',[]) if s.get('label') in ['solar_panel','crack','hotspot']],
          'keep_training_frame':True}
    return meta,crops,issues

def prepare(workers=4):
    ART.mkdir(parents=True,exist_ok=True)
    if (ART/'index_v2.json').exists():
        obj=json.loads((ART/'index_v2.json').read_text(encoding='utf-8'))
        if (ART/'train_crops.npy').is_file():
            if any('evaluation_gt' not in m for m in obj['frames']):
                for m in obj['frames']:
                    p=Path(m['image']).parent.parent/'label'/f'{m["frame"]}.json'
                    d=json.loads(p.read_text(encoding='utf-8-sig'))
                    m['evaluation_gt']=[{'label':s['label'],'points':s['points'],'reason':s.get('reason')} for s in d['shapes'] if s['label'] in ['solar_panel','crack','hotspot']]
                common.save_json(ART/'index_v2.json',obj)
            common.log('Reusing audited v2 data',len(obj['rows']));return obj
    train,test,kit,groups,keys=paths();tasks=[]
    for mod in ['EO','IR']:
        tasks += [(p,mod,groups[p.stem]) for p in sorted((train/mod/'label').glob('*.json'))]
    # Count is an upper bound; compact after cleaning so every kept GT is indexed.
    n=sum(len(json.loads(p.read_text(encoding='utf-8-sig')).get('shapes',[])) for p,_,_ in tasks)
    arr=np.lib.format.open_memmap(ART/'train_crops.npy',mode='w+',dtype=np.uint8,shape=(n,H,W,3))
    frames=[];rows=[];issues=[];offset=0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0,len(tasks),workers*2):
            for meta,crops,problems in pool.map(clean_frame,tasks[start:start+workers*2]):
                issues.extend(problems)
                if meta is None:continue
                meta['offset']=offset;meta['count']=len(crops)
                for j,(crop,s) in enumerate(zip(crops,meta['gt'])):
                    arr[offset]=crop
                    rows.append({'frame_index':len(frames),'group':meta['group'],'mod':meta['mod'],'label':s['label'],
                        'binary':int(s['label']!='solar_panel'),'cause':-1 if s['label']=='solar_panel' or not s['reason'] else CAUSES.index(s['cause']),
                        'train_eligible':s['train_eligible'],'crop_sha256':hashlib.sha256(crop.tobytes()).hexdigest()})
                    offset+=1
                frames.append(meta)
            if start%80==0:common.log('Clean/crop',min(start+workers*2,len(tasks)),'/',len(tasks),'GT modules',offset)
    arr.flush();del arr
    # Identical input frames are grouped together even if supplied group codes differ.
    parent={g:g for g in set(groups.values())}
    def find(g):
        while parent[g]!=g:parent[g]=parent[parent[g]];g=parent[g]
        return g
    sha_seen={};duplicates=[]
    for i,m in enumerate(frames):
        key=(m['mod'],m['sha256'])
        if key in sha_seen:
            other=sha_seen[key];old=frames[other];parent[find(m['group'])]=find(old['group'])
            sig=lambda x:[(s['label'],s['points'],s['cause']) for s in x['gt']]
            same=sig(m)==sig(old)
            if same:m['keep_training_frame']=False
            duplicates.append({'first':old['key'],'duplicate':m['key'],'same_annotations':same,'excluded_repeated_training_frame':same})
        else:sha_seen[key]=i
    for m in frames:m['split_group']=find(m['group'])
    # Exact crop conflicts affect supervised fitting, not validation ground truth.
    buckets=collections.defaultdict(list)
    for i,r in enumerate(rows):buckets[(r['mod'],r['crop_sha256'])].append(i)
    crop_conflicts=[]
    for _,indices in buckets.items():
        if len({rows[i]['binary'] for i in indices})>1:
            crop_conflicts.append(indices)
            for i in indices:rows[i]['train_eligible']=False
        elif len({rows[i]['cause'] for i in indices if rows[i]['cause']>=0})>1:
            for i in indices:rows[i]['cause']=-1
        for i in indices:rows[i]['duplicate_weight']=1/len(indices)**.5
    frame_ids=sorted({m['frame'] for m in frames})
    frame_groups={m['frame']:m['split_group'] for m in frames}
    fold_map={}
    for fold,(_,va) in enumerate(GroupKFold(3).split(frame_ids,groups=[frame_groups[f] for f in frame_ids])):
        for i in va:fold_map[frame_ids[i]]=fold
    for m in frames:m['fold']=fold_map[m['frame']]
    for r in rows:
        m=frames[r['frame_index']];r['fold']=m['fold'];r['split_group']=m['split_group'];r['train_eligible'] &= m['keep_training_frame']
    stats={'images':len(frames),'GT_modules':len(rows),'classes':dict(collections.Counter(r['label'] for r in rows)),
        'eligible_training_classes':dict(collections.Counter(r['label'] for r in rows if r['train_eligible'])),
        'issue_counts':dict(collections.Counter(x['action'] for x in issues)),
        'exact_duplicate_frames':duplicates,'exact_conflicting_crop_sets':len(crop_conflicts),
        'phash_collision_buckets':sum(v>1 for v in collections.Counter((m['mod'],m['phash']) for m in frames).values()),
        'policy':'Never delete originals; geometric repairs and training exclusions are logged; perceptual hashes are diagnostic only; validation retains all valid GT.',
        'folds':{str(f):{'groups':sorted({m['split_group'] for m in frames if m['fold']==f}),
            'classes':dict(collections.Counter(r['label'] for r in rows if r['fold']==f))} for f in range(3)}}
    obj={'version':'v2.0.0','crop_shape':[H,W,3],'array_allocated_rows':n,'rows':rows,'frames':frames,'test_keys':keys,'cleaning':stats}
    common.save_json(ART/'cleaning_report_v2.json',{'summary':stats,'issues':issues,'conflicting_crop_row_ids':crop_conflicts})
    common.save_json(ART/'index_v2.json',obj)
    common.log('DATA CLEANING COMPLETE',stats)
    return obj

if __name__=='__main__':
    cv2.setNumThreads(1);prepare()
