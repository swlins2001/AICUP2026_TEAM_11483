from pathlib import Path
import sys, json, email, collections, re
import cv2, numpy as np
from bs4 import BeautifulSoup

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).parent/'artifacts_v1.0.0'
OUT.mkdir(exist_ok=True)
data=ROOT/('資料集' if (ROOT/'資料集').exists() else '資料')
summary={}
for mod in ['EO','IR']:
    labels=sorted(data.glob(f'**/train/{mod}/label/*.json'))
    counts=collections.Counter(); reasons=collections.Counter(); sizes=collections.Counter()
    for p in labels:
        d=json.loads(p.read_text(encoding='utf-8-sig'))
        sizes[str((d['imageWidth'],d['imageHeight']))]+=1
        for s in d['shapes']:
            counts[s['label']]+=1
            if s.get('reason'): reasons[s['reason']]+=1
    summary[mod]={'images':len(labels),'classes':dict(counts),'sizes':dict(sizes),'reasons':dict(reasons)}
    p=labels[0]; im=cv2.imdecode(np.fromfile(p.parent.parent/'image'/f'{p.stem}.jpg',np.uint8),1)
    orig=im.copy()
    for s in json.loads(p.read_text(encoding='utf-8'))['shapes']:
        pts=np.array(s['points'],np.int32); cv2.polylines(im,[pts],True,(0,255,0),2)
        cv2.putText(im,s['label'],tuple(pts[0]),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
    cv2.imencode('.jpg',cv2.resize(im,(960,int(im.shape[0]*960/im.shape[1]))))[1].tofile(OUT/f'sample_{mod}.jpg')
    for threshold in [3,8,16,24]:
        mask=(orig.max(2)>threshold).astype(np.uint8)*255
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        print(mod,threshold,[(int(cv2.contourArea(c)),len(cv2.approxPolyDP(c,0.01*cv2.arcLength(c,True),True))) for c in contours if cv2.contourArea(c)>300])
(OUT/'data_audit.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False,indent=2))
for p in sorted((ROOT/'說明').glob('*.mhtml')):
    msg=email.message_from_bytes(p.read_bytes())
    part=next(x for x in msg.walk() if x.get_content_type()=='text/html')
    soup=BeautifulSoup(part.get_payload(decode=True).decode('utf-8'),'html.parser')
    for el in soup(['script','style','nav','header','footer']): el.decompose()
    txt=soup.get_text('\n',strip=True)
    (OUT/(p.stem+'.txt')).write_text(txt,encoding='utf-8')
    lines=txt.splitlines()
    for i,line in enumerate(lines):
        if any(w in line for w in ['外部','預訓練','資料使用','禁止','智慧財產','測試集','Public Leaderboard']):
            print(p.name,':',' '.join(lines[max(0,i-1):i+4])[:1000])
print('DONE',OUT)
