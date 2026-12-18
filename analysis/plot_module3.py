"""Reproducible journal-format figures for PARSR Module 4.

No measured token counts, precipitation arrays, spectra, or timing values are
invented. Empty result CSV cells produce blank, labelled panels.
Usage: python plot_module3.py [--results DIR] [--out-dir DIR]
Optional case_fields.npz: hr, pre, refined (H,W, physical mm/h), optional valid.
Optional radolan_valid.npy: (900,900) bool, rows increasing northward.
Optional spectra.csv: wavelength_km,hr,pre,refined,reference_residual,generated_residual.
Token counts are taken from actual quantizer assignments, not new lookup.
"""
from pathlib import Path
import argparse
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D

parser=argparse.ArgumentParser()
here=Path(__file__).resolve().parent
parser.add_argument("--results",type=Path,default=here/"results")
parser.add_argument("--out-dir",type=Path,default=here.parent/"outputs"/"figs")
args=parser.parse_args()
data=args.results
out=args.out_dir; out.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({
    "font.family":"DejaVu Sans","font.size":10,"axes.labelsize":10,
    "axes.titlesize":10.5,"xtick.labelsize":8.5,"ytick.labelsize":8.5,
    "legend.fontsize":8.5,"axes.spines.top":False,"axes.spines.right":False,
    "svg.fonttype":"none","pdf.fonttype":42,"savefig.facecolor":"white",
    "axes.unicode_minus":False,
})
ink="#213647"; muted="#657787"; blue="#307EAA"; teal="#187C72"; orange="#B86D26"
gray="#B5C1CB"; pale="#EDF2F5"; border="#D5DFE5"
colors={"Full PARSR":teal,"PARSR":teal,"w/o Dry Token":blue,
        "Vanilla VQ Loss":orange,"CorrDiff":blue,"EdgeGeoDiff":orange}
markers={"Full PARSR":"o","PARSR":"o","w/o Dry Token":"s","Vanilla VQ Loss":"^",
         "CorrDiff":"s","EdgeGeoDiff":"^"}
scales=[1,2,3,5,8,12,17,24,32,39]
variants=["Full PARSR","w/o Dry Token","Vanilla VQ Loss"]

def rows(name):
    path=data/name
    if not path.exists(): return []
    with path.open(newline="",encoding="utf-8") as f: return list(csv.DictReader(f))

def num(v):
    try:
        if v is None or not str(v).strip(): return np.nan
        x=float(v); return x if np.isfinite(x) else np.nan
    except (ValueError,TypeError): return np.nan

def save(fig,name):
    for ext in ["pdf","png","svg"]:
        fig.savefig(out/f"{name}.{ext}",dpi=500,bbox_inches="tight",pad_inches=.08)
    plt.close(fig)

def title(ax,s):
    ax.set_title(s,loc="left",fontweight="bold",color=ink,pad=9)

def pending(ax,text="Awaiting measured data",y=.5):
    ax.text(.5,y,text,transform=ax.transAxes,ha="center",va="center",
            fontsize=9.3,color=muted,
            bbox={"boxstyle":"round,pad=.35","facecolor":"white","edgecolor":border})
def empty_field(ax,text):
    ax.add_patch(Rectangle((0,0),1,1,transform=ax.transAxes,fc=pale,ec=border,lw=.9))
    ax.text(.5,.5,text,ha="center",va="center",transform=ax.transAxes,color=muted,fontsize=8.5)
    ax.set_xticks([]);ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
def legend_handles(names):
    return [Line2D([0],[0],color=colors[n],marker=markers[n],lw=1.5,label=n) for n in names]

# Figure 1. Native grid partition; coordinates are proposal, not measured coverage.
fig=plt.figure(figsize=(8.0,3.9),layout="constrained")
gs=fig.add_gridspec(1,2,width_ratios=[1,1.13])
ax=fig.add_subplot(gs[0])
ax.set_facecolor(pale)
ax.set_xlim(0,900);ax.set_ylim(0,900);ax.set_aspect("equal")
ax.set_xticks([0,300,600,900]);ax.set_yticks([0,300,600,900])
ax.grid(color="white",lw=1.3)
maskfile=data/"radolan_valid.npy"
if maskfile.exists():
    valid=np.load(maskfile,allow_pickle=False)
    if valid.shape!=(900,900): raise ValueError("radolan_valid.npy must be 900x900, north-up")
    ax.imshow(np.asarray(valid,dtype=float),origin="lower",extent=[0,900,0,900],
              cmap=matplotlib.colors.ListedColormap(["#F6F7F8","#DCE7EA"]),vmin=0,vmax=1)
else:
    ax.text(30,850,"Native grid extent only",fontsize=9,color=muted,va="top")
for c,r,lab,col in [(330,540,"Sample HR",blue),(480,90,"Sample HR",orange)]:
    ax.add_patch(Rectangle((c,r),192,192,fc=col,alpha=.18,ec="none"))
    ax.add_patch(Rectangle((c,r),192,192,fill=False,ec=col,lw=2,ls="--"))
    ax.text(c+96,r+114,lab,ha="center",va="center",fontweight="bold",color=col,fontsize=10.5)
    ax.text(c+96,r+74,"192 x 192",ha="center",va="center",color=ink,fontsize=8.5)
ax.text(28,42,"Paired windows:\n192x192 HR / 64x64 LR",fontsize=8.5,color=ink,va="bottom")
ax.set_xlabel("Projected column index (1 km)")
ax.set_ylabel("Projected row index (1 km)")
for k in ["top","right"]:ax.spines[k].set_visible(True);ax.spines[k].set_color(border)
title(ax,"(a) RADKLIM RW 1-km grid")
ax=fig.add_subplot(gs[1])
ax.set_xlim(0,10);ax.set_ylim(0,10);ax.axis("off")
title(ax,"(b) Aggregation and split")
for i in range(3):
    for j in range(3):
        ax.add_patch(Rectangle((.65+j*.75,6.60+i*.75),.68,.68,fc="#D9E8EF",ec="white",lw=1))
ax.text(1.75,6.22,"3 x 3 HR cells (1 km)",ha="center",fontsize=9,color=ink)
ax.annotate("",xy=(6.05,7.7),xytext=(3.15,7.7),arrowprops={"arrowstyle":"-|>","lw":1.6,"color":muted})
ax.text(4.6,8.13,"Mean of 9 rates",ha="center",fontsize=9,color=ink)
ax.add_patch(Rectangle((6.25,6.66),2.13,2.13,fc="#B8D5E2",ec=blue,lw=1.5))
ax.text(7.31,7.72,r"$\mathcal{Y}_{i,j}$",ha="center",va="center",fontsize=15,color=ink)
ax.text(7.31,6.22,"1 LR cell (3 km)",ha="center",fontsize=9,color=ink)
ax.plot([.25,9.65],[5.52,5.52],color=border,lw=1)
ax.text(.32,5.08,"July-November 2005-2022 (90 months)",fontsize=10,fontweight="bold",color=ink)
for y,lab,period,col in [(4.1,"Training","72 months (seed 42)",teal),(3.1,"Validation","9 months (seed 42)",blue),(2.1,"Testing","9 months (seed 42)",orange)]:
    ax.add_patch(Rectangle((.35,y-.34),.18,.68,fc=col,ec="none"))
    ax.text(.72,y,lab,va="center",fontsize=10,color=ink,fontweight="bold")
    ax.text(4.65,y,period,va="center",fontsize=10,color=ink)
ax.text(.35,.65,"Calendar months randomly assigned (NumPy seed 42).\nPaired 64x64 LR (3 km) and 192x192 HR (1 km) windows.",fontsize=9,color=muted,va="bottom")
save(fig,"radolan_partition")

# Figure 2. Direct codebook statistics and source-reported RMSE.
counts=rows("token_counts.csv")
lookup={}
for r in counts:
    try:
        key=(r["variant"],int(r["scale"]),int(r["codeword"]))
        if key in lookup: raise ValueError(f"Duplicate token row: {key}")
        lookup[key]=num(r.get("wet_count"))
    except (KeyError,ValueError) as e:
        raise ValueError(f"Malformed token-count row: {r}") from e
U={};Q={}
for n in variants:
    U[n]=[]; Q[n]=[]
    for k in scales:
        z=np.array([lookup.get((n,k,j),np.nan) for j in range(256)])
        if not np.all(np.isfinite(z)):
            U[n].append(np.nan);Q[n].append(np.nan);continue
        if np.any(z<0) or np.any(z!=np.floor(z)): raise ValueError("Counts must be nonnegative integers")
        if z.sum()==0:
            U[n].append(np.nan);Q[n].append(np.nan);continue
        p=z[z>0]/z.sum()
        U[n].append(100*np.count_nonzero(z)/256)
        Q[n].append(np.exp(-np.sum(p*np.log(p))))
fig=plt.figure(figsize=(7.25,5.65),layout="constrained")
gs=fig.add_gridspec(2,2,height_ratios=[1.2,.95])
axs=[fig.add_subplot(gs[0,0]),fig.add_subplot(gs[0,1]),fig.add_subplot(gs[1,:])]
for ax,series,lab,ylim,t in [(axs[0],U,"Active wet codewords (%)",(0,105),"(a) Wet-code utilization"),
                             (axs[1],Q,"Effective codeword count",(0,270),"(b) Wet-token perplexity")]:
    title(ax,t);ax.set_ylim(*ylim);ax.set_xlim(-.4,len(scales)-.6)
    ax.set_xticks(range(len(scales)),[str(x) for x in scales],rotation=35)
    ax.set_xlabel("Latent scale size");ax.set_ylabel(lab)
    ax.grid(axis="y",color=border,lw=.7);ax.set_axisbelow(True)
    for n in variants:
        arr=np.array(series[n],dtype=float)
        if np.isfinite(arr).any():
            ax.plot(range(len(scales)),arr,color=colors[n],marker=markers[n],ms=4,lw=1.4,label=n)
    if not any(np.isfinite(series[n]).any() for n in variants): pending(ax,"Wet-token counts pending")
    bound=255/256*100 if ax is axs[0] else 255
    ax.axhline(bound,ls=":",lw=1.3,color=muted,label="Reserved-token bound")
    ax.text(.02,.88,f"Bound: {bound:.2f}%" if ax is axs[0] else "Bound: 255",transform=ax.transAxes,ha="left",va="top",fontsize=8.1,color=muted)
ax=axs[2];title(ax,"(c) Reported end-to-end RMSE")
ab={r["variant"]:num(r.get("rmse_mm_h")) for r in rows("ablation_metrics.csv")}
v=[ab.get(n,np.nan) for n in variants]
m=max([x for x in v if np.isfinite(x)]+[.8]);ax.set_xlim(0,m*1.22)
for i,(n,x) in enumerate(zip(variants,v)):
    if np.isfinite(x):
        ax.barh(i,x,color=colors[n],height=.56)
        ax.text(x+.018,i,f"{x:.3f}",ha="left",va="center",fontweight="bold",fontsize=10,color=ink)
    else: ax.text(.02,i,"Pending",ha="left",va="center",fontsize=9,color=muted)
ax.set_xlabel(r"RMSE (mm h$^{-1}$)")
ax.set_yticks(range(3),variants);ax.set_ylim(2.6,-.6);ax.grid(axis="x",color=border,lw=.7);ax.set_axisbelow(True)
ax.legend(handles=legend_handles(variants),loc="upper center",bbox_to_anchor=(.5,-.34),ncol=3,frameon=False)
save(fig,"codebook_analysis")

# Figure 3. Optional measured paired fields and optional test-set radial spectra.
casepath=data/"case_fields.npz"
case=None
if casepath.exists():
    with np.load(casepath,allow_pickle=False) as f:
        case={k:np.asarray(f[k],float) for k in ["hr","pre","refined"]}
        valid=np.asarray(f["valid"],bool) if "valid" in f.files else np.ones_like(case["hr"],dtype=bool)
    shape=case["hr"].shape
    if len(shape)!=2 or any(x.shape!=shape for x in case.values()) or valid.shape!=shape:
        raise ValueError("case arrays and valid must have matching H,W")
    valid &= np.logical_and.reduce([np.isfinite(x) for x in case.values()])
    if not valid.any(): raise ValueError("No common valid case cells")
    for k in case: case[k]=np.where(valid,case[k],np.nan)
    case["ref_resid"]=case["hr"]-case["pre"]
    case["gen_resid"]=case["refined"]-case["pre"]
    case["improve"]=np.abs(case["pre"]-case["hr"])-np.abs(case["refined"]-case["hr"])
fig=plt.figure(figsize=(7.25,7.25),layout="constrained")
gs=fig.add_gridspec(3,6,height_ratios=[1,1,1.1])
axs=np.array([[fig.add_subplot(gs[r,2*c:2*c+2]) for c in range(3)] for r in range(2)])
specaxes=[fig.add_subplot(gs[2,:3]),fig.add_subplot(gs[2,3:])]
fields=[(0,0,"(a) HR reference","hr"),(0,1,"(b) AR-only","pre"),(0,2,"(c) Refined field","refined"),
        (1,0,"(d) Reference correction","ref_resid"),(1,1,"(e) Generated correction","gen_resid"),
        (1,2,"(f) Abs. error reduction","improve")]
if case is not None:
    vmax=max(np.nanmax(case[x]) for x in ["hr","pre","refined"])
    vmax=max(vmax,1e-6)
    rmax=max(np.nanmax(np.abs(case[x])) for x in ["ref_resid","gen_resid","improve"])
    rmax=max(rmax,1e-6)
for r,c,t,k in fields:
    ax=axs[r,c];title(ax,t)
    if case is None:
        empty_field(ax,"Measured field\npending" if r==0 else "Paired field\npending")
    else:
        im=ax.imshow(case[k],origin="upper",cmap="YlGnBu" if r==0 else "RdBu_r",
                     vmin=0 if r==0 else -rmax,vmax=vmax if r==0 else rmax,interpolation="none")
        ax.set_xticks([]);ax.set_yticks([])
        for s in ax.spines.values():s.set_visible(False)
        if r==0: precip_im=im
        else: resid_im=im
if case is not None:
    fig.colorbar(precip_im,ax=axs[0,:3].tolist(),orientation="horizontal",shrink=.8,pad=.02,label=r"Precipitation (mm h$^{-1}$)")
    fig.colorbar(resid_im,ax=axs[1,:3].tolist(),orientation="horizontal",shrink=.8,pad=.02,label=r"Signed difference (mm h$^{-1}$)")
else:
    for ax in axs[0,:3]:ax.set_xlabel(r"Precipitation (mm h$^{-1}$)",fontsize=8,color=muted)
    for ax in axs[1,:3]:ax.set_xlabel(r"Signed difference (mm h$^{-1}$)",fontsize=8,color=muted)
spec=rows("spectra.csv")
def spectrum(ax,t,keys,labels,cols):
    title(ax,t);ax.set_xlabel("Wavelength (km)");ax.set_ylabel(r"Power ((mm h$^{-1}$)$^2$)",fontsize=8.4)
    ax.set_xscale("log");ax.set_yscale("log")
    plotted=False
    if spec:
        x=np.array([num(r.get("wavelength_km")) for r in spec])
        for k,lab,col in zip(keys,labels,cols):
            y=np.array([num(r.get(k)) for r in spec])
            good=np.isfinite(x)&np.isfinite(y)&(x>0)&(y>0)
            if good.any():
                order=np.argsort(x[good]);ax.plot(x[good][order],y[good][order],label=lab,color=col,lw=1.5)
                plotted=True
    if plotted:ax.legend(frameon=False,fontsize=7.5);ax.grid(alpha=.25)
    else:
        ax.set_xticks([]);ax.set_yticks([]);ax.minorticks_off()
        pending(ax,"Awaiting measured\nradial spectra")
spectrum(specaxes[0],"(g) Field spectra",["hr","pre","refined"],["HR","AR-only","Refined"],[ink,blue,teal])
spectrum(specaxes[1],"(h) Correction spectra",["reference_residual","generated_residual"],["Reference","Generated"],[ink,orange])
save(fig,"residual_refinement")

# Figure 4. Actual operating points only; no illustrative performance trends.
budget=rows("sampling_budget.csv")
fig,axs=plt.subplots(1,2,figsize=(7.25,3.75))
fig.subplots_adjust(left=.115,right=.98,top=.83,bottom=.25,wspace=.38)
for ax,xkey,ykey,t,xlabel,ylabel in [
    (axs[0],"latency_ms","rmse","(a) Quality vs. latency","Median latency (ms)",r"RMSE (mm h$^{-1}$)"),
    (axs[1],"nfe","fss13","(b) Quality vs. NFE","Denoiser evaluations (NFE)","FSS (13 HR cells)")]:
    title(ax,t);ax.set_xlabel(xlabel);ax.set_ylabel(ylabel)
    plotted=False
    for n in ["PARSR","CorrDiff","EdgeGeoDiff"]:
        pts=[]
        for r in budget:
            if r.get("method")!=n:continue
            x,y=num(r.get(xkey)),num(r.get(ykey))
            if np.isfinite(x) and np.isfinite(y):pts.append((x,y,r.get("steps","")))
        if pts:
            pts=sorted(pts)
            ax.plot([p[0] for p in pts],[p[1] for p in pts],color=colors[n],
                    marker=markers[n],lw=1.3,ms=5,ls="--")
            for x,y,s in pts:
                ax.annotate(s,(x,y),xytext=(4,4),textcoords="offset points",fontsize=8,color=colors[n])
            plotted=True
    if not plotted:
        ax.set_xticks([]);ax.set_yticks([])
        pending(ax,"Measured operating\npoints pending")
    else:
        ax.grid(color=border,lw=.8,alpha=.7)
        if ykey=="fss13":ax.set_ylim(0,1.02)
fig.legend(handles=legend_handles(["PARSR","CorrDiff","EdgeGeoDiff"]),
           loc="lower center",bbox_to_anchor=(.5,.012),ncol=3,frameon=False)
fig.text(.5,.92,"Sampling budgets: 0, 2, 5, 10, 20, 50 steps",
         ha="center",fontsize=10,color=ink,fontweight="bold")
save(fig,"efficiency_tradeoff")
