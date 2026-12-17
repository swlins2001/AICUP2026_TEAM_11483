from solar_v1 import *
with open(ART/'features_train.pkl','rb') as f:obj=pickle.load(f)
train=next(p for p in (ROOT/'資料').rglob('train') if (p/'EO/label').exists())
for mod,group in [('EO','G09'),('EO','G02'),('IR','G03'),('IR','G02')]:
    m=next(m for m in obj['meta'] if m['group']==group and m['key'].split('/')[1]==mod)
    im=read_im(train.parent/m['key']);raw=im.copy()
    for g in m['gt']:cv2.polylines(im,[np.array(g['points'],np.int32)],True,(0,255,0),1)
    for p in m['points']:cv2.polylines(im,[np.array(p,np.int32)],True,(0,0,255),1)
    vis=np.concatenate([raw,im],axis=0)
    if vis.shape[1]>1200:vis=cv2.resize(vis,(1200,int(vis.shape[0]*1200/vis.shape[1])))
    cv2.imencode('.jpg',vis)[1].tofile(ART/f'inspect_{mod}_{group}.jpg')
