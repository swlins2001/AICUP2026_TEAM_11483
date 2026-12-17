"""Training-only check of whether the two camera views admit calibration."""
from solar_v1 import *
with open(ART/'features_train.pkl','rb') as f:obj=pickle.load(f)
frames=collections.defaultdict(dict)
for m in obj['meta']:frames[Path(m['key']).stem][m['key'].split('/')[1]]=m
a=[];b=[];groups=[]
for pair in frames.values():
    eo=[g for g in pair['EO']['gt'] if g['label']=='crack']
    ir=[g for g in pair['IR']['gt'] if g['label']=='hotspot']
    if len(eo)==len(ir)==1:
        a.append(np.mean(eo[0]['points'],0));b.append(np.mean(ir[0]['points'],0));groups.append(pair['EO']['group'])
a=np.float32(a);b=np.float32(b);groups=np.array(groups)
out={}
for group in sorted(set(groups)):
    train=groups!=group;val=~train
    if sum(train)<8:continue
    H,inliers=cv2.findHomography(a[train],b[train],cv2.RANSAC,10)
    if H is None:continue
    pred=cv2.perspectiveTransform(a[val,None,:],H)[:,0,:]
    dist=np.linalg.norm(pred-b[val],axis=1)
    out[group]={'train':int(sum(train)),'val':int(sum(val)),'median_error_px':float(np.median(dist)),'q90_error_px':float(np.quantile(dist,.9)),'H':H.tolist()}
log(out);save_json(ART/'camera_pairing_probe_v1.json',out)
