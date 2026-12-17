"""Trainable image classifiers and a supervised module-interior segmenter."""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')
os.environ.setdefault('HF_HUB_OFFLINE','1')
import copy,json,math,random,time,collections
from pathlib import Path
import cv2,numpy as np,torch,timm
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset,DataLoader,WeightedRandomSampler
from sklearn.metrics import average_precision_score,roc_auc_score
from safetensors.torch import load_file
import solar_v1 as common
from solar_v2_data import ART,HERE,H,W,CAUSES

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4);cv2.setNumThreads(1)

def device_available():
    if not torch.cuda.is_available():return 'cpu'
    free,total=torch.cuda.mem_get_info()
    if free<1500*1024**2:raise RuntimeError('Less than 1.5 GiB free GPU memory; retry after the other GPU job frees memory.')
    return 'cuda'

def checkpoint(path,obj):
    temp=Path(path).with_suffix('.tmp');torch.save(obj,temp);os.replace(temp,path)

def cpu_half_state(net):
    return {k:v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for k,v in net.state_dict().items()}

class DefectNet(nn.Module):
    def __init__(self,pretrained=True):
        super().__init__();self.backbone=timm.create_model('efficientnet_b0',pretrained=False)
        if pretrained:
            weights=HERE/'artifacts_v1.1.0/external/efficientnet_b0.ra_in1k.safetensors'
            if not weights.exists():weights=ART/'external/efficientnet_b0.ra_in1k.safetensors'
            self.backbone.load_state_dict(load_file(str(weights)))
        self.backbone.reset_classifier(0)
        self.dropout=nn.Dropout(.2);self.binary=nn.Linear(1280,1);self.cause=nn.Linear(1280,len(CAUSES))
        nn.init.zeros_(self.binary.bias)
    def forward(self,x):
        feature=self.dropout(self.backbone(x))
        return self.binary(feature).squeeze(1),self.cause(feature)

class CropDataset(Dataset):
    def __init__(self,index,ids,augment=False):
        self.rows=index['rows'];self.ids=np.array(ids);self.augment=augment
        self.array=np.load(ART/'train_crops.npy',mmap_mode='r')
    def __len__(self):return len(self.ids)
    def __getitem__(self,i):
        row=int(self.ids[i]);r=self.rows[row];im=np.array(self.array[row][:,:,::-1],copy=True)
        if self.augment:
            if random.random()<.5:im=im[:,::-1].copy()
            if random.random()<.5:im=im[::-1].copy()
            if random.random()<.8:
                gain=random.uniform(.75,1.25);bias=random.uniform(-15,15)
                im=np.clip(im.astype(np.float32)*gain+bias,0,255).astype(np.uint8)
            if random.random()<.20:im=cv2.GaussianBlur(im,(3,3),random.uniform(.1,.8))
            if r['mod']=='EO' and random.random()<.15:im=cv2.cvtColor(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),cv2.COLOR_GRAY2RGB)
            # Jitter crop edges to match imperfect detector quadrilaterals.
            if random.random()<.65:
                M=cv2.getRotationMatrix2D((W/2,H/2),random.uniform(-3,3),random.uniform(.94,1.06))
                M[:,2]+=np.array([random.uniform(-3,3),random.uniform(-4,4)])
                im=cv2.warpAffine(im,M,(W,H),borderMode=cv2.BORDER_REFLECT_101)
        x=im.astype(np.float32)/255
        x=(x-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
        return torch.from_numpy(x.transpose(2,0,1).copy()),float(r['binary']),int(r['cause']),row

def training_weights(index,ids):
    rows=index['rows'];counts=collections.Counter((rows[i]['binary'],rows[i]['split_group']) for i in ids)
    ng=sum(k[0]==0 for k in counts);positive_norm=sum(math.sqrt(v) for k,v in counts.items() if k[0]==1)
    weights=[]
    for i in ids:
        r=rows[i];n=counts[(r['binary'],r['split_group'])]
        weight=.25/max(positive_norm*math.sqrt(n),1) if r['binary'] else .75/max(ng*n,1)
        weights.append(weight*r.get('duplicate_weight',1))
    return torch.tensor(weights,dtype=torch.double)

@torch.inference_mode()
def classify_loader(net,loader,device):
    net.eval();rows=[];logits=[];causes=[];labels=[]
    for x,y,c,ids in loader:
        with torch.autocast(device_type=device,dtype=torch.float16,enabled=device=='cuda'):
            z,reason=net(x.to(device,non_blocking=True))
        rows.extend(ids.tolist());logits.extend(z.float().cpu().tolist());causes.extend(reason.float().cpu().tolist());labels.extend(y.tolist())
    return {'row_ids':np.array(rows),'logits':np.array(logits),'causes':np.array(causes),'labels':np.array(labels)}

def train_classifier(index,mod,fold,epochs=8,samples=6000,batch=24,seed=20261111):
    seed_all(seed+fold*37+(mod=='IR')*1000);device=device_available()
    dest=ART/'models'/f'clf_{mod}_fold{fold}.pt';done=dest.with_suffix('.done.json');dest.parent.mkdir(exist_ok=True)
    if done.exists():common.log('Reuse classifier',mod,fold);return dest
    train_ids=[i for i,r in enumerate(index['rows']) if r['mod']==mod and r['fold']!=fold and r['train_eligible']]
    val_ids=[i for i,r in enumerate(index['rows']) if r['mod']==mod and r['fold']==fold]
    positives=[i for i in val_ids if index['rows'][i]['binary']]
    normals=[i for i in val_ids if not index['rows'][i]['binary']]
    rng=np.random.default_rng(seed+fold)
    monitor=positives+list(rng.choice(normals,min(4000,len(normals)),replace=False))
    val=DataLoader(CropDataset(index,monitor),batch_size=batch*2,num_workers=0,pin_memory=device=='cuda')
    ds=CropDataset(index,train_ids,True);weights=training_weights(index,train_ids)
    net=DefectNet().to(device)
    opt=torch.optim.AdamW([{'params':net.backbone.parameters(),'lr':1e-4},{'params':list(net.binary.parameters())+list(net.cause.parameters()),'lr':5e-4}],weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=1e-5)
    scaler=torch.amp.GradScaler('cuda',enabled=device=='cuda')
    best=-1.;history=[];start=0;last=dest.with_suffix('.last.pt')
    if last.exists():
        ck=torch.load(last,map_location='cpu',weights_only=False);net.load_state_dict(ck['state']);opt.load_state_dict(ck['optimizer']);scheduler.load_state_dict(ck['scheduler']);scaler.load_state_dict(ck['scaler'])
        best=ck['best'];start=ck['epoch'];history=ck['history'];common.log('Resume classifier',mod,fold,'epoch',start)
    for epoch in range(start,epochs):
        sampler=WeightedRandomSampler(weights,samples,replacement=True,generator=torch.Generator().manual_seed(seed+fold*101+epoch))
        loader=DataLoader(ds,batch_size=batch,sampler=sampler,num_workers=0,pin_memory=device=='cuda',drop_last=True)
        net.train()
        # Keep pretraining BN running statistics stable across cameras and tiny batches.
        for m in net.modules():
            if isinstance(m,nn.BatchNorm2d):m.eval()
        total=0.;t0=time.time()
        for step,(x,y,c,ids) in enumerate(loader):
            x=x.to(device,non_blocking=True);y=y.float().to(device);c=c.to(device);opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device,dtype=torch.float16,enabled=device=='cuda'):
                z,reason=net(x);soft_y=y*.98+.01
                ce=F.binary_cross_entropy_with_logits(z,soft_y,reduction='none')
                pt=torch.where(y>.5,z.sigmoid(),1-z.sigmoid())
                loss=(ce*(.25+.75*(1-pt).pow(1.5))).mean()
                valid=(y>.5)&(c>=0)
                if valid.any():loss=loss+.15*F.cross_entropy(reason[valid],c[valid],label_smoothing=.03)
            scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(net.parameters(),5)
            scaler.step(opt);scaler.update();total+=float(loss.detach())
            if step%50==0:common.log('Classifier',mod,'fold',fold,'epoch',epoch+1,'step',step,'/',len(loader),'loss',round(total/(step+1),4))
        scheduler.step()
        if (epoch+1)%2==0 or epoch+1==epochs:
            pred=classify_loader(net,val,device);ap=float(average_precision_score(pred['labels'],pred['logits']))
            entry={'epoch':epoch+1,'train_loss':total/len(loader),'monitor_average_precision':ap,'seconds':time.time()-t0};history.append(entry)
            common.log('Classifier validation',mod,fold,entry)
            if ap>best:
                best=ap;checkpoint(dest,{'state':cpu_half_state(net),'mod':mod,'fold':fold,'epoch':epoch+1,'ap':ap,
                    'train_groups':sorted({index['rows'][i]['split_group'] for i in train_ids}),
                    'validation_groups':sorted({index['rows'][i]['split_group'] for i in val_ids}),
                    'config':{'epochs':epochs,'samples':samples,'batch':batch,'seed':seed,'arch':'efficientnet_b0','crop':[H,W],
                              'training':'all eligible GT crops; positive/group-balanced sampling; full backbone fine tuning; binary + root-cause heads'}})
        checkpoint(last,{'state':net.state_dict(),'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),
                         'epoch':epoch+1,'best':best,'history':history})
        common.save_json(ART/f'training_clf_{mod}_fold{fold}.json',history)
    ck=torch.load(dest,map_location='cpu',weights_only=False);net.load_state_dict(ck['state']);net.eval()
    all_val=DataLoader(CropDataset(index,val_ids),batch_size=batch*2,num_workers=0,pin_memory=device=='cuda')
    prediction=classify_loader(net,all_val,device)
    np.savez_compressed(ART/f'oof_clf_{mod}_fold{fold}.npz',**prediction)
    common.save_json(done,{'best_AP':best,'epochs':epochs,'train_rows':len(train_ids),'validation_rows':len(val_ids)})
    del net,opt,scaler;torch.cuda.empty_cache();return dest

def load_classifier(path,device):
    ck=torch.load(path,map_location='cpu',weights_only=False);net=DefectNet(pretrained=False);net.load_state_dict(ck['state']);net.to(device).eval();return net

class ConvBlock(nn.Module):
    def __init__(self,a,b):
        super().__init__();self.net=nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.GroupNorm(4,b),nn.SiLU(),nn.Conv2d(b,b,3,padding=1,bias=False),nn.GroupNorm(4,b),nn.SiLU())
    def forward(self,x):return self.net(x)

class ModuleNet(nn.Module):
    def __init__(self):
        super().__init__();self.a=ConvBlock(4,16);self.b=ConvBlock(16,32);self.c=ConvBlock(32,64);self.d=ConvBlock(64,96)
        self.u=ConvBlock(160,64);self.v=ConvBlock(96,32);self.w=ConvBlock(48,16);self.out=nn.Conv2d(16,1,1)
    def forward(self,x):
        a=self.a(x);b=self.b(F.avg_pool2d(a,2));c=self.c(F.avg_pool2d(b,2));d=self.d(F.avg_pool2d(c,2))
        d=self.u(torch.cat([F.interpolate(d,size=c.shape[2:],mode='bilinear',align_corners=False),c],1))
        d=self.v(torch.cat([F.interpolate(d,size=b.shape[2:],mode='bilinear',align_corners=False),b],1))
        return self.out(self.w(torch.cat([F.interpolate(d,size=a.shape[2:],mode='bilinear',align_corners=False),a],1)))
