"""Compare foreground/seam variants on training groups only."""
from solar_v1 import *

def seam_detect(im,mod,sigma=1.2,delta=5):
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    blurred=cv2.GaussianBlur(gray,(0,0),sigma)
    base=(im.max(2)>8).astype(np.uint8)*255
    local=cv2.GaussianBlur(blurred,(0,0),5)
    if mod=='IR':cut=blurred.astype(float)<local.astype(float)-delta
    else:cut=blurred.astype(float)>local.astype(float)+delta
    cut=cv2.dilate(cut.astype(np.uint8),np.ones((3,3),np.uint8))
    base[cut>0]=0
    contours,_=cv2.findContours(base,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    pts=[]
    for c in contours:
        if cv2.contourArea(c)<(60 if mod=='EO' else 30):continue
        hull=cv2.convexHull(c)
        a=cv2.approxPolyDP(hull,max(.5,.003*cv2.arcLength(hull,True)),True).reshape(-1,2)
        if len(a)<3:continue
        p=Polygon(a).buffer(2,join_style=2)
        pts.append(np.array(p.exterior.coords[:-1]).tolist())
    return pts

def main():
    train=next(p for p in (ROOT/'資料').rglob('train') if (p/'EO/label').exists())
    groups={r['frame_id']:r['group'] for r in csv.DictReader(next((ROOT/'資料').rglob('train_groups.csv')).open())}
    results=[]
    for mod in ['EO','IR']:
        seen=collections.Counter()
        for p in sorted((train/mod/'label').glob('*.json')):
            g=groups[p.stem]
            if seen[g]>=2:continue
            seen[g]+=1;im=read_im(train/mod/'image'/f'{p.stem}.jpg')
            gt=json.loads(p.read_text(encoding='utf-8'))['shapes'];polys=[as_polygon(s['points']) for s in gt]
            scores={}
            variants={'base':detect(im)}
            for s in [.7,1.2,2.0]:
                for d in [3,6,10]:variants[f's{s}_d{d}']=seam_detect(im,mod,s,d)
            for name,points in variants.items():
                inter,iou,ap,ag=overlaps([as_polygon(q) for q in points],polys)
                scores[name]={'n':len(points),'gt':len(gt),'good':int((iou.max(0)>.7).sum()) if len(points) else 0,'mean_iou':float(iou.max(0).mean()) if len(points) else 0}
            results.append({'mod':mod,'group':g,'frame':p.stem,'scores':scores})
            log(mod,g,p.stem,'base',scores['base'],'best',max(scores,key=lambda k:scores[k]['mean_iou']))
    save_json(ART/'geometry_probe_v1.json',results)

if __name__=='__main__':main()
