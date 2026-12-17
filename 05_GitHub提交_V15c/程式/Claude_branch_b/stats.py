import json,glob,os,collections
import numpy as np
from PIL import Image
root=r"資料/Train/9_16_train_set/train"
for mod in ["EO","IR"]:
    files=sorted(glob.glob(f"{root}/{mod}/label/*.json"))
    cnt=collections.Counter(); per=[]; reasons=collections.Counter(); sizes=collections.Counter(); hs_per=[]
    for f in files:
        d=json.load(open(f,encoding="utf-8"))
        sizes[(d.get("imageWidth"),d.get("imageHeight"))]+=1
        labs=[s["label"] for s in d["shapes"]]
        cnt.update(labs); per.append(len(labs))
        hs_per.append(sum(l!="solar_panel" for l in labs))
        for s in d["shapes"]:
            if s["label"]!="solar_panel": reasons[(s["label"],s["reason"])]+=1
    print(mod,len(files),cnt,"objs/img mean",np.mean(per),"max",max(per))
    print(" sizes",sizes.most_common(5))
    print(" anomalies/img hist",collections.Counter(hs_per).most_common(12))
    for (l,r),c in reasons.most_common(30): print("  ",c,l,r)
