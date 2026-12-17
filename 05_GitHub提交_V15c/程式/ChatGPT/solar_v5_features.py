"""Module-scale and cell-scale contrast, including edges and corners."""
from __future__ import annotations

import cv2
import numpy as np

from solar_v2_data import polygon_quad


def rectified(image, points, mod):
    w,h = (48,72) if mod=='IR' else (64,96)
    dst = np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]],np.float32)
    grey = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    quads = [polygon_quad(p) for p in points]
    patches = [cv2.warpPerspective(grey,cv2.getPerspectiveTransform(q,dst),(w,h)) for q in quads]
    return np.asarray(patches,np.float32),np.asarray(quads)


def smooth_valid(x, valid, k):
    valid = valid.astype(np.float32)
    a = cv2.blur(x*valid,(k,k),borderType=cv2.BORDER_REPLICATE)
    b = cv2.blur(valid,(k,k),borderType=cv2.BORDER_REPLICATE)
    return a/np.maximum(b,.01),b


def regions(h,w):
    yy,xx = np.mgrid[:h,:w]
    edge_x = np.minimum(xx,w-1-xx) < .19*w
    edge_y = np.minimum(yy,h-1-yy) < .19*h
    return (np.ones((h,w),bool),~(edge_x|edge_y),edge_x|edge_y,edge_x&edge_y)


def percent(x,q):
    return np.quantile(x,q) if x.size else np.zeros(len(q))


def cell_evidence(x, valid, masks, mod):
    vals = x[valid]
    q = percent(vals,[.02,.10,.25,.5,.75,.9,.97,.99,.997])
    center = q[3]
    spread = max(q[4]-q[2],3.)
    rows = [q/255.,(q-center)/32.,(q-center)/spread,[valid.mean(),spread/32.]]
    small,coverage = smooth_valid(x,valid,5)
    large,_ = smooth_valid(x,valid,17)
    supports = (coverage>.76) & valid
    # Whole-panel shifts, single cells and small edge hotspots differ in scale.
    for m in (small-center,small-large):
        for zone in masks:
            v = m[supports & zone]
            rows.append(percent(v,[.02,.15,.50,.85,.95,.99,1.])/25.)
        for axis in (0,1):
            line = (m*supports).sum(axis)/np.maximum(supports.sum(axis),1)
            rows.append(np.r_[line.min(),line.max(),line.std(),np.diff(line).max(initial=0.)]/25.)
    return np.concatenate(rows),small,supports,center,spread


def masked_batch_quantiles(x,valid,q):
    a=x.reshape(len(x),-1)
    mask=valid.reshape(a.shape)
    count=mask.sum(1)
    ordered=np.sort(np.where(mask,a,np.float32(np.inf)),axis=1)
    ordered[count==0,0]=0.
    t=np.maximum(count[:,None]-1,0)*np.asarray(q)[None,:]
    i=np.floor(t).astype(int)
    j=np.ceil(t).astype(int)
    lo=np.take_along_axis(ordered,i,axis=1)
    hi=np.take_along_axis(ordered,j,axis=1)
    return lo+(t-i)*(hi-lo)


def eo_texture(x,quad):
    """Remove the regular grid before measuring local glare and fracture texture."""
    valid=x>8
    center=masked_batch_quantiles(x,valid,[.5]).astype(np.float32)[:,0]
    filled=np.where(valid,x,center[:,None,None])
    high=np.stack([a-cv2.GaussianBlur(a,(0,0),1.2) for a in filled])
    residual=np.abs(high-np.median(high,axis=1,keepdims=True)-np.median(high,axis=2,keepdims=True))
    sx=np.stack([cv2.Sobel(a,cv2.CV_32F,1,0,ksize=3) for a in filled])
    sy=np.stack([cv2.Sobel(a,cv2.CV_32F,0,1,ksize=3) for a in filled])
    diag=np.minimum(np.abs(sx),np.abs(sy))/4.
    row=[masked_batch_quantiles(x,valid,[.10,.25,.50,.75,.90,.97,.995])/255.,valid.mean((1,2))[:,None]]
    masks=regions(*x.shape[1:])
    for m in (residual,diag):
        p,c=zip(*(smooth_valid(a,b,7) for a,b in zip(m,valid)))
        p,c=np.stack(p),np.stack(c)
        for zone in masks:
            row.append(masked_batch_quantiles(p[:,zone],c[:,zone]>.90,[.25,.5,.85,.97,1.])/25.)
        row.append(masked_batch_quantiles(m,valid,[.5,.9,.97,.99,.999])/25.)
    f=np.concatenate(row,axis=1)
    xy=quad.mean(1)
    d=np.linalg.norm(xy[:,None]-xy[None,:],axis=2)
    np.fill_diagonal(d,np.inf)
    near=np.argsort(d,axis=1)[:,:min(8,len(x)-1)]
    ref=np.median(f[near],axis=1) if near.shape[1] else f
    area=np.array([cv2.contourArea(q) for q in quad])
    return np.column_stack([f,f-ref,f-np.median(f,axis=0),np.log1p(area)/10.]).astype(np.float32)


def describe(image, points, mod):
    if not len(points):
        return np.empty((0,0),np.float32)
    x,quad = rectified(image,points,mod)
    if mod=='EO':
        return eo_texture(x,quad)
    masks = regions(*x.shape[1:])
    out = [cell_evidence(a,a>8,masks,mod) for a in x]
    single,smooth,valid,med,iqr = (np.stack(a) for a in zip(*out))
    centers = quad.mean(1)
    area = np.maximum([cv2.contourArea(q) for q in quad],1.)
    d = np.linalg.norm(centers[:,None]-centers[None,:],axis=2)
    d *= 1+np.abs(np.log(area[:,None]/area[None,:]))
    np.fill_diagonal(d,np.inf)
    near = np.argsort(d,axis=1)[:,:min(len(x)-1,8)]
    context = []
    for i,nn in enumerate(near):
        ref = smooth[nn] if len(nn) else smooth[i:i+1]
        rv = valid[nn] if len(nn) else valid[i:i+1]
        m = med[nn] if len(nn) else med[i:i+1]
        cen = np.median(m)
        ref_abs = np.median(np.where(rv,ref,m[:,None,None]),axis=0)
        ref_rel = np.median(np.where(rv,ref-m[:,None,None],0.),axis=0)
        rows = [(single[i]-np.median(single[nn],axis=0)) if len(nn) else np.zeros(single.shape[1])]
        for residual in (smooth[i]-ref_abs,smooth[i]-med[i]-ref_rel):
            for zone in masks:
                val = residual[valid[i] & zone]
                rows.append(percent(val,[.01,.10,.5,.90,.97,.995,1.])/25.)
        rows.append([(med[i]-cen)/25.,np.log1p(area[i])/10.,iqr[i]/25.])
        context.append(np.concatenate(rows))
    return np.column_stack([single,np.asarray(context)]).astype(np.float32)
