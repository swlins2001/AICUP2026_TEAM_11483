import cv2,numpy as np,glob,os,random
fs=sorted(glob.glob(r"資料/test/9_30_test_set/test/IR/image/*.jpg"))
out=os.environ["SP"]
rows=[]
for f in fs:
    im=cv2.imdecode(np.fromfile(f,np.uint8),1)
    b,g,r=[im[...,i].astype(int) for i in range(3)]
    m=im.max(2)>15
    col=(np.abs(r-b)[m].mean() if m.any() else 0)>20
    n,_=cv2.connectedComponents(m.astype(np.uint8))
    rows.append((os.path.basename(f),col,m.mean(),n-1,im.shape))
import collections
print(collections.Counter(r[1] for r in rows), collections.Counter(r[4] for r in rows))
random.seed(0); sel=random.sample(fs,48)
tiles=[]
for f in sel:
    im=cv2.imdecode(np.fromfile(f,np.uint8),1); im=cv2.resize(im,(320,256))
    cv2.putText(im,os.path.basename(f)[5:8],(4,16),0,0.5,(0,255,0),1); tiles.append(im)
grid=np.vstack([np.hstack(tiles[i*8:(i+1)*8]) for i in range(6)])
cv2.imwrite(out+"/test_ir_grid.jpg",grid)
