import json,glob,cv2,numpy as np,collections,os
fs=sorted(glob.glob(r"產出/gemini/*.json"))
col={}
for f in glob.glob(r"資料/test/9_30_test_set/test/IR/image/*.jpg"):
    im=cv2.imdecode(np.fromfile(f,np.uint8),1); m=im.max(2)>15
    col["test/IR/image/"+os.path.basename(f)]=(np.abs(im[...,2].astype(int)-im[...,0])[m].mean()>20)
for f in fs:
    d=json.load(open(f,encoding="utf-8"))
    c=collections.Counter()
    for k,v in d.items():
        for o in v:
            if o["label"]=="hotspot": c["COLOR" if col.get(k) else "MONO"]+=1
            c[o["label"]]+=1
    print(os.path.basename(f),dict(c))
