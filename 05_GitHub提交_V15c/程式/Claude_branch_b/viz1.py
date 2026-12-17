import json,cv2,numpy as np,os
d=json.load(open(r"產出/gemini/summit_v4_logo_e88_c48_w68_20261125_095331_v4.json",encoding="utf-8"))
out=os.environ["SP"]
for t in ["test_524","test_098"]:
    k=f"test/IR/image/{t}.jpg"
    im=cv2.imdecode(np.fromfile(r"資料/test/9_30_test_set/test/"+k[5:],np.uint8),1)
    raw=im.copy()
    for o in d[k]:
        p=np.array(o["points"],np.int32)
        cv2.polylines(im,[p],True,(0,255,0) if o["label"]=="hotspot" else (255,255,0),2 if o["label"]=="hotspot" else 1)
    cv2.imwrite(f"{out}/{t}.png",np.hstack([raw,im]))
