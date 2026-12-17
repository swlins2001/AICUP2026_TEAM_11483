"""Supervised module separation, with held-out-group localization predictions."""
from __future__ import annotations
import argparse,collections,json,os,random,time
from concurrent.futures import ThreadPoolExecutor
import cv2,numpy as np,torch
from torch.nn import functional as F
from torch.utils.data import Dataset,DataLoader,WeightedRandomSampler
from shapely.geometry import Polygon
import solar_v1 as common
from solar_v2_data import ART,prepare,radiometry
from solar_v2_net import ModuleNet,seed_all,device_available,cpu_half_state,checkpoint

FH,FW=512,768

def resize_frame(im,mod):
    scale=min(FW/im.shape[1],FH/im.shape[0],1. if mod=='IR' else 10.)
    width=round(im.shape[1]*scale);height=round(im.shape[0]*scale)
    padded=np.zeros((FH,FW,3),np.uint8)
    padded[:height,:width]=cv2.resize(radiometry(im,mod),(width,height),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    return padded,scale,(height,width)

def cache_one(m):
    im=common.read_im(m['image']);padded,scale,(height,width)=resize_frame(im,m['mod'])
    target=np.zeros((FH,FW),np.uint8);polys=[]
    for s in m['gt']:
        p=np.round(np.asarray(s['points'])*scale).astype(np.int32);polys.append(p)
        cv2.fillPoly(target,[p],255)
    # Zero both sides of each module edge even when adjacent annotations touch.
    cv2.polylines(target,polys,True,0,2,cv2.LINE_8)
    out=np.concatenate([padded,target[:,:,None]],2)
    return out

def prepare_frames(index,workers=4):
    dest=ART/'train_frames.npy';ready=ART/'train_frames.ready.json'
    if dest.exists() and ready.exists():return
    arr=np.lib.format.open_memmap(dest,mode='w+',shape=(len(index['frames']),FH,FW,4),dtype=np.uint8)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0,len(index['frames']),workers*2):
            for j,out in enumerate(pool.map(cache_one,index['frames'][start:start+workers*2])):arr[start+j]=out
            if start%160==0:common.log('Frame masks',start,'/',len(index['frames']))
    arr.flush();common.save_json(ready,{'frames':len(index['frames']),'shape':[FH,FW,4],'boundary_width':2})

class SegDataset(Dataset):
    def __init__(self,index,ids,augment=False):
        self.index=index;self.ids=list(ids);self.augment=augment;self.arr=np.load(ART/'train_frames.npy',mmap_mode='r')
    def __len__(self):return len(self.ids)
    def __getitem__(self,i):
        frame_id=self.ids[i];m=self.index['frames'][frame_id];arr=self.arr[frame_id]
        if self.augment:
            if m['gt'] and random.random()<.8:
                p=random.choice(m['gt'])['points'];center=np.mean(p,0)
                scale=min(FW/m['width'],FH/m['height'],1. if m['mod']=='IR' else 10.)
                cx,cy=center*scale
                x=int(np.clip(cx-random.uniform(20,236),0,FW-256));y=int(np.clip(cy-random.uniform(20,236),0,FH-256))
            else:x=random.randint(0,FW-256);y=random.randint(0,FH-256)
            arr=np.array(arr[y:y+256,x:x+256],copy=True)
            if random.random()<.5:arr=arr[:,::-1].copy()
            if random.random()<.5:arr=arr[::-1].copy()
        else:arr=np.array(arr,copy=True)
        im=arr[:,:,:3][:,:,::-1].copy();target=arr[:,:,3].astype(np.float32)/255;fg=im.max(2)>8
        if self.augment and random.random()<.8:
            im=np.clip(im.astype(np.float32)*random.uniform(.8,1.2)+random.uniform(-10,10),0,255)
        im=im.astype(np.float32)/127.5-1
        flag=np.full((*im.shape[:2],1),float(m['mod']=='IR'),np.float32)
        x=np.concatenate([im,flag],2)
        weight=1+4*(fg&(target<.5)).astype(np.float32)
        return torch.from_numpy(x.transpose(2,0,1).copy()),torch.from_numpy(target[None]),torch.from_numpy(weight[None]),frame_id

@torch.inference_mode()
def seg_monitor(net,loader,device):
    net.eval();inter=0.;denom=0.;correct=0.;count=0.
    for x,y,w,ids in loader:
        with torch.autocast(device_type=device,dtype=torch.float16,enabled=device=='cuda'):z=net(x.to(device)).float().sigmoid().cpu()
        hard=z>.5;target=y>.5;inter+=float((hard&target).sum());denom+=float(hard.sum()+target.sum())
        boundary=w>1;correct+=float((~hard&boundary).sum());count+=float(boundary.sum())
    dice=2*inter/max(denom,1);boundary_accuracy=correct/max(count,1)
    return {'dice':dice,'boundary_accuracy':boundary_accuracy,'selection_score':.6*dice+.4*boundary_accuracy}

def train_segmenter(index,fold,epochs=6,samples=2400,batch=8,seed=20261111):
    seed_all(seed+3000+fold);device=device_available();dest=ART/'models'/f'seg_fold{fold}.pt';dest.parent.mkdir(exist_ok=True)
    done=dest.with_suffix('.done.json')
    if done.exists():common.log('Reuse segmenter',fold);return
    tr=[i for i,m in enumerate(index['frames']) if m['fold']!=fold and m['keep_training_frame']]
    va=[i for i,m in enumerate(index['frames']) if m['fold']==fold]
    monitor=[]
    for mod in ['EO','IR']:
        for group in sorted({index['frames'][i]['split_group'] for i in va}):
            ids=[i for i in va if index['frames'][i]['mod']==mod and index['frames'][i]['split_group']==group]
            if ids:monitor.extend(np.random.default_rng(seed).choice(ids,min(6,len(ids)),replace=False).tolist())
    val=DataLoader(SegDataset(index,monitor),batch_size=2,num_workers=0)
    counts=collections.Counter(index['frames'][i]['split_group'] for i in tr)
    weights=torch.tensor([1/counts[index['frames'][i]['split_group']] for i in tr],dtype=torch.double)
    ds=SegDataset(index,tr,True);net=ModuleNet().to(device);opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=1e-5);scaler=torch.amp.GradScaler('cuda',enabled=device=='cuda')
    best=-1.;history=[];start=0;last=dest.with_suffix('.last.pt')
    if last.exists():
        ck=torch.load(last,map_location='cpu',weights_only=False);net.load_state_dict(ck['state']);opt.load_state_dict(ck['optimizer']);sched.load_state_dict(ck['scheduler']);scaler.load_state_dict(ck['scaler']);start=ck['epoch'];best=ck['best'];history=ck['history']
    for epoch in range(start,epochs):
        loader=DataLoader(ds,batch_size=batch,sampler=WeightedRandomSampler(weights,samples,replacement=True,generator=torch.Generator().manual_seed(seed+epoch)),num_workers=0,drop_last=True)
        net.train();total=0.;t0=time.time()
        for step,(x,y,w,ids) in enumerate(loader):
            x=x.to(device);y=y.to(device);w=w.to(device);opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device,dtype=torch.float16,enabled=device=='cuda'):
                z=net(x);bce=F.binary_cross_entropy_with_logits(z,y,reduction='none',pos_weight=torch.tensor(2.,device=device))
                p=z.float().sigmoid();dice=1-(2*(p*y).sum((1,2,3))+1)/(p.sum((1,2,3))+y.sum((1,2,3))+1)
                loss=.65*(bce*w).mean()+.35*dice.mean()
            scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(net.parameters(),5);scaler.step(opt);scaler.update();total+=float(loss.detach())
            if step%50==0:common.log('Segmenter',fold,'epoch',epoch+1,'step',step,'/',len(loader),'loss',round(total/(step+1),4))
        sched.step();metric=seg_monitor(net,val,device);entry={'epoch':epoch+1,'loss':total/len(loader),'seconds':time.time()-t0,**metric};history.append(entry);common.log('Seg validation',fold,entry)
        if metric['selection_score']>best:
            best=metric['selection_score'];checkpoint(dest,{'state':cpu_half_state(net),'fold':fold,'epoch':epoch+1,'metric':metric,'config':{'epochs':epochs,'samples':samples,'batch':batch,'seed':seed,'arch':'ModuleNet16-32-64-96','boundary':2}})
        checkpoint(last,{'state':net.state_dict(),'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),'scaler':scaler.state_dict(),'epoch':epoch+1,'best':best,'history':history})
        common.save_json(ART/f'training_seg_fold{fold}.json',history)
    net.load_state_dict(torch.load(dest,map_location='cpu',weights_only=False)['state']);net.eval()
    dest_map=ART/'oof_seg_probability.npy'
    arr=np.lib.format.open_memmap(dest_map,mode='r+' if dest_map.exists() else 'w+',shape=(len(index['frames']),FH,FW),dtype=np.uint8)
    loader=DataLoader(SegDataset(index,va),batch_size=2,num_workers=0)
    with torch.inference_mode():
        for j,(x,y,w,ids) in enumerate(loader):
            with torch.autocast(device_type=device,dtype=torch.float16,enabled=device=='cuda'):p=net(x.to(device)).float().sigmoid().cpu().numpy()[:,0]
            arr[ids.numpy()]=np.round(p*255).astype(np.uint8)
            if j%80==0:common.log('Seg OOF',fold,j*2,'/',len(va))
    arr.flush();common.save_json(done,{'best':best,'train_frames':len(tr),'validation_frames':len(va)});del net,opt,arr;torch.cuda.empty_cache()

def load_segmenter(path,device):
    net=ModuleNet();net.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['state']);return net.to(device).eval()

def polygons_from_probability(probability,foreground,scale,orig_shape,threshold=.5,method='watershed'):
    prob=probability.astype(np.float32)
    if np.issubdtype(probability.dtype,np.integer):prob/=255
    fg=foreground.astype(np.uint8)
    seeds=((prob>threshold)&(fg>0)).astype(np.uint8)
    count,labels,stats,centroids=cv2.connectedComponentsWithStats(seeds,connectivity=8)
    good=[i for i in range(1,count) if stats[i,cv2.CC_STAT_AREA]>=12]
    if method=='watershed' and good:
        markers=np.zeros(prob.shape,np.int32);markers[fg==0]=1
        for i,old in enumerate(good,2):markers[labels==old]=i
        height=cv2.cvtColor(np.round((1-prob)*255).astype(np.uint8),cv2.COLOR_GRAY2BGR)
        markers=cv2.watershed(height,markers);markers[fg==0]=1
        regions=((markers==i).astype(np.uint8) for i in range(2,len(good)+2))
        expand=.6
    else:regions=((labels==i).astype(np.uint8) for i in good);expand=1.2
    out=[];height,width=orig_shape[:2]
    for region in regions:
        cs,_=cv2.findContours(region,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        if not cs:continue
        c=max(cs,key=cv2.contourArea)
        if cv2.contourArea(c)<12:continue
        hull=cv2.convexHull(c);p=cv2.approxPolyDP(hull,max(.6,.002*cv2.arcLength(hull,True)),True).reshape(-1,2)
        if len(p)<3:continue
        poly=Polygon(p).buffer(expand,join_style=2)
        if not poly.is_valid or poly.area<16:continue
        p=np.asarray(poly.exterior.coords[:-1])/scale
        p[:,0]=np.clip(p[:,0],0,width-1);p[:,1]=np.clip(p[:,1],0,height-1)
        if Polygon(p).area<16:continue
        out.append(np.round(p,3).tolist())
    return sorted(out,key=lambda p:(min(y for x,y in p),min(x for x,y in p)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['cache','train'],default='train',nargs='?');p.add_argument('--fold',type=int,default=-1)
    p.add_argument('--epochs',type=int,default=6);p.add_argument('--samples',type=int,default=2400);p.add_argument('--batch',type=int,default=8);a=p.parse_args()
    index=prepare();prepare_frames(index)
    if a.mode=='train':
        for fold in (range(3) if a.fold<0 else [a.fold]):train_segmenter(index,fold,a.epochs,a.samples,a.batch)
