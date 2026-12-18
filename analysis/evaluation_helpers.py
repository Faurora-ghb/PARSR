"""Evaluation helpers for the proposed additional PARSR protocol.

Input fields must be co-located physical precipitation rates (mm/h).
No model outputs are synthesized. Existing published table values are not recomputed.
Requires numpy; scipy is needed only for masked SSIM.
Undefined scores return NaN (leave the result cell blank if no contributing maps).
"""
import numpy as np

def _arrays(ref,pred,valid=None,cap=140.0):
    ref=np.asarray(ref,dtype=float);pred=np.asarray(pred,dtype=float)
    if ref.shape!=pred.shape or ref.ndim!=2:
        raise ValueError("ref/pred must be co-located 2-D HR arrays")
    mask=np.isfinite(ref)&np.isfinite(pred)
    if valid is not None:
        valid=np.asarray(valid,dtype=bool)
        if valid.shape!=ref.shape:raise ValueError("valid shape mismatch")
        mask &= valid
    if cap is not None:
        ref=np.clip(ref,0,cap);pred=np.clip(pred,0,cap)
    return ref,pred,mask

def ratio(a,b):
    return float(a/b) if b else np.nan

def window_sums(a,k):
    if k<1:raise ValueError("k must be positive")
    if min(a.shape)<k:return np.empty((0,0))
    c=np.pad(np.asarray(a,dtype=float),((1,0),(1,0))).cumsum(0).cumsum(1)
    return c[k:,k:]-c[:-k,k:]-c[k:,:-k]+c[:-k,:-k]

def event_scores(ref,pred,valid=None,threshold=.1,cap=140.):
    r,p,m=_arrays(ref,pred,valid,cap)
    t=(r>=threshold);q=(p>=threshold)
    tp=int(np.sum(m&t&q));fp=int(np.sum(m&~t&q))
    fn=int(np.sum(m&t&~q));tn=int(np.sum(m&~t&~q))
    return {"tp":tp,"fp":fp,"fn":fn,"tn":tn,
        "far":ratio(fp,tp+fp),"pod":ratio(tp,tp+fn),
        "csi":ratio(tp,tp+fp+fn),
        "hss":ratio(2*(tp*tn-fn*fp),(tp+fn)*(fn+tn)+(tp+fp)*(fp+tn))}

def fss(ref,pred,valid=None,threshold=.1,k=13,cap=140.):
    r,p,m=_arrays(ref,pred,valid,cap)
    support=window_sums(m,k)==k*k
    if not support.any():return np.nan
    o=window_sums((r>=threshold)&m,k)[support]/(k*k)
    f=window_sums((p>=threshold)&m,k)[support]/(k*k)
    denom=np.sum(f*f+o*o)
    return float(1-np.sum((f-o)**2)/denom) if denom>0 else np.nan

def block_mae(ref,pred,valid=None,k=13,cap=140.):
    r,p,m=_arrays(ref,pred,valid,cap)
    h,w=r.shape;h=(h//k)*k;w=(w//k)*k
    if not h or not w:return np.nan
    def blocks(x):return x[:h,:w].reshape(h//k,k,w//k,k)
    support=blocks(m).all(axis=(1,3))
    if not support.any():return np.nan
    diff=np.where(m,p-r,0)
    return float(np.mean(np.abs(blocks(diff).mean(axis=(1,3))[support])))

def masked_ssim(ref,pred,valid=None,cap=140.,sigma=1.5,k=11):
    """Candidate common Gaussian SSIM for added evaluation; verify legacy window."""
    from scipy.ndimage import gaussian_filter
    r,p,m=_arrays(ref,pred,valid,cap)
    if min(r.shape)<k:return np.nan
    assert k%2==1 and cap>0
    a=np.where(m,r/cap,0.);b=np.where(m,p/cap,0.)
    gf=lambda x:gaussian_filter(x,sigma=sigma,truncate=((k-1)/2)/sigma,mode="constant")
    u,v=gf(a),gf(b)
    va=np.maximum(gf(a*a)-u*u,0);vb=np.maximum(gf(b*b)-v*v,0);cov=gf(a*b)-u*v
    score=((2*u*v+.01**2)*(2*cov+.03**2))/((u*u+v*v+.01**2)*(va+vb+.03**2))
    c=k//2;support=window_sums(m,k)==k*k
    return float(np.mean(score[c:r.shape[0]-c,c:r.shape[1]-c][support])) if support.any() else np.nan

def evaluate_hourly(ref,pred,valid=None,cap=140.,psnr_floor=1e-8,include_ssim=False):
    r,p,m=_arrays(ref,pred,valid,cap)
    if not m.any():return {k:np.nan for k in ("mae_x1000","rmse","psnr_r","far","hss","csi","pod","fss3","fss13","fss27","block_mae","ssim")}
    diff=(p-r)[m]
    rmse=float(np.sqrt(np.mean(diff*diff)))
    out={"mae_x1000":1000*float(np.mean(np.abs(diff)))/cap,
         "rmse":rmse,"psnr_r":10*np.log10(1/max(rmse/cap,psnr_floor))}
    out.update(event_scores(r,p,m,.1,cap))
    for k in (3,13,27):out[f"fss{k}"]=fss(r,p,m,.1,k,cap)
    out["block_mae"]=block_mae(r,p,m,13,cap)
    if include_ssim:out["ssim"]=masked_ssim(r,p,m,cap)
    return out

def macro_average(rows,keys):
    """Equal weight per valid hour; returns scores AND contributing map counts."""
    result={}
    for key in keys:
        x=np.array([r.get(key,np.nan) for r in rows],dtype=float)
        good=np.isfinite(x)
        result[key]=float(x[good].mean()) if good.any() else np.nan
        result["n_"+key]=int(good.sum())
    return result

def intensity_errors(ref,pred,valid=None,cap=140.):
    r,p,m=_arrays(ref,pred,valid,cap)
    out={}
    for name,lo,hi in [("dry",0,.1),("light",.1,2),("moderate",2,10),("heavy",10,30),("storm",30,np.inf)]:
        sel=m&(r>=lo)&(r<hi);d=(p-r)[sel]
        out[name+"_n"]=int(d.size)
        out[name+"_mae"]=float(np.mean(abs(d))) if d.size else np.nan
        out[name+"_rmse"]=float(np.sqrt(np.mean(d*d))) if d.size else np.nan
    return out

def wet_token_counts(token_map,mask,vocab=256):
    """Actual quantizer assignments, same reference-derived scale mask for all variants."""
    ids=np.asarray(token_map);wet=np.asarray(mask,dtype=bool)
    if ids.shape!=wet.shape or not np.issubdtype(ids.dtype,np.integer):raise ValueError("bad token/mask")
    if ids.size and (ids.min()<0 or ids.max()>=vocab):raise ValueError("invalid token id")
    return np.bincount(ids[wet],minlength=vocab),np.bincount(ids[~wet],minlength=vocab)

def wet_codebook_statistics(counts):
    n=np.asarray(counts,dtype=float)
    if np.any(~np.isfinite(n)) or np.any(n<0) or np.any(n!=np.floor(n)):raise ValueError("invalid count")
    if n.sum()==0:return np.nan,np.nan
    p=n[n>0]/n.sum()
    return float(np.count_nonzero(n)/n.size),float(np.exp(-np.sum(p*np.log(p))))

def radial_power(field,dx_km,dy_km,bin_edges):
    """Radial mean Fourier-mode power on a complete common valid rectangle.
    Remove mean, use separable Hann, normalize |FFT|^2 by N^2 mean(window^2).
    bin_edges must be shared across fields and within the common radial Nyquist.
    """
    a=np.asarray(field,dtype=float)
    if a.ndim!=2 or min(a.shape)<4 or not np.isfinite(a).all():raise ValueError("complete finite rectangle required")
    h,w=a.shape
    win=np.outer(np.hanning(h),np.hanning(w))
    z=(a-a.mean())*win
    power=np.abs(np.fft.fft2(z))**2/(a.size**2*np.mean(win**2))
    fy=np.fft.fftfreq(h,d=dy_km);fx=np.fft.fftfreq(w,d=dx_km)
    k=np.sqrt(fy[:,None]**2+fx[None,:]**2)
    edges=np.asarray(bin_edges,dtype=float)
    if np.any(np.diff(edges)<=0) or edges[0]<0 or edges[-1]>min(.5/dx_km,.5/dy_km)+1e-12:
        raise ValueError("invalid radial bins")
    vals=[]
    for lo,hi in zip(edges[:-1],edges[1:]):
        sel=(k>=lo)&(k<hi)&(k>0)
        vals.append(float(power[sel].mean()) if sel.any() else np.nan)
    center=(edges[1:]+edges[:-1])/2
    return 1/center,np.asarray(vals)

if __name__=="__main__":
    # Deterministic unit tests of metric identities only; not research data.
    a=np.ones((27,27));b=a.copy()
    m=evaluate_hourly(a,b)
    assert m["rmse"]==0 and m["csi"]==1 and m["fss13"]==1 and m["block_mae"]==0
    assert np.isnan(event_scores(np.zeros_like(a),np.zeros_like(a))["pod"])
    assert wet_codebook_statistics(np.ones(4))[1]==4
    print("Metric helper identity checks passed.")
