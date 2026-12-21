#!/usr/bin/env python3
"""Draw analytic schematics and quantitative figures from archived fit outputs."""
import sys
import os
sys.dont_write_bytecode = True
from verify_from_npz import (OUT, MTS, SIZES, audit, stat, vector, curves, pick)
DEST = OUT / "figures"
LOG = OUT.parent / "logs" if OUT.name=="out" else OUT / "logs"
(LOG / "mpl").mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(LOG / "mpl")
os.environ["SOURCE_DATE_EPOCH"] = "1797811200"  # fixed metadata, 2026-12-21 UTC
sys.dont_write_bytecode = True

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Rectangle, Patch
from matplotlib.transforms import offset_copy
from matplotlib.text import Text
import numpy as np

BLUE, RED, GREEN = "#0072B2", "#D55E00", "#009E73"  # Okabe-Ito
INK, GREY, LIGHT = "#182630", "#5F6B73", "#D8E0E4"
mpl.rcParams.update({
    "font.family":"sans-serif", "font.sans-serif":["DejaVu Sans"], "font.size":9,
    "pdf.fonttype":42, "ps.fonttype":42, "axes.unicode_minus":True,
    "text.color":INK, "axes.edgecolor":INK, "axes.labelcolor":INK,
    "axes.spines.top":False, "axes.spines.right":False, "axes.linewidth":.75,
    "axes.labelsize":9, "axes.labelpad":5, "xtick.color":INK, "ytick.color":INK,
    "xtick.labelsize":8.4, "ytick.labelsize":8.4, "xtick.major.size":3,
    "ytick.major.size":3, "xtick.major.width":.7, "ytick.major.width":.7,
    "legend.frameon":False, "legend.fontsize":8.4, "legend.handlelength":1.9,
    "legend.handletextpad":.55, "legend.columnspacing":1.8, "axes.axisbelow":True,
    "lines.linewidth":1.4, "hatch.linewidth":.45, "savefig.facecolor":"white",
})
# Dimensions (cm), locked before plotting. No tight bbox rescaling.
DIMENSIONS = [(16.8,12.4), (16.8,12.6), (12.8,9.3), (15.4,9.8), (16.8,9.8), (16.8,8.3)]


def verify():
    global GAINS, BENCH, TREND, CHECK, SAMPLING, MEDIANS, DOTS
    a, DOTS = audit()
    assert all(a["aggregates"].values())
    def values(d=400,b=40,n=300):
        return a["benchmark"][str((d,b,n))]
    GAINS=np.array([[d,*values(d)["gain"]] for d in [0,100,200,400]])
    BENCH=np.array([[d,*values(d)["ratio"][0],*values(d)["ratio"][1],*values(d)["gap"]]
                    for d in [100,200,400]])
    new,old,sat=curves(a["records"])
    TREND=np.array([[m,*stat(vector(g)),vector(h).mean()] for m,g,h in zip(MTS,new,old)])
    CHECK=stat(vector(sat))
    SAMPLING={}
    MEDIANS={}
    for b,n in SIZES:
        v=values(400,b,n)
        SAMPLING[b,n]=(*v['gain'][:2],*v['gap'][:2])
        if n==300:
            MEDIANS[b]=(*v['full'],*v['static'])


def scatter(ax,fig,x,color,halfwidth,**terms):
    """Seeded horizontal placement in data units. Keep the NPZ ordinates intact."""
    rows=pick(DOTS,figure=fig,**terms)
    y=vector(rows,"value")
    assert len(y)==12
    rng=np.random.default_rng(20261221+int(x*1000)+fig+int(color==RED))
    sx,sy=np.diag(ax.transData.get_matrix())[:2]*72/ax.figure.dpi
    # Reserve space for the error bars. Spread near neighbours in display space.
    offsets=[]
    previous=getattr(ax,"placed",[])
    curves={3:[],4:[TREND[:,[0,k]] for k in (1,3)],5:[BENCH[:,[0,k]] for k in (1,3)]}
    for v in y:
        candidates=rng.uniform(-halfwidth,halfwidth,600)
        candidates=candidates[np.abs(candidates*sx)>5.4]
        if previous:
            xs,ys=np.array(previous).T
            sep=np.hypot((x+candidates[:,None]-xs)*sx,(ys-v)*sy).min(axis=1)
        else:
            sep=np.full_like(candidates,10.)
        clear=np.full_like(candidates,10.)
        for line in curves[fig]:
            yy=np.interp(x+candidates,*line.T,left=-10.,right=-10.)
            clear=np.minimum(clear,np.abs(yy-v)*sy)
        valid=np.flatnonzero((sep>4.45)&(clear>3.1))
        quality=np.minimum(sep,4.45)+.32*np.minimum(clear,3.1)
        dx=candidates[valid[0] if valid.size else quality.argmax()]
        offsets.append(dx)
        previous.append((x+dx,v))
    ax.placed=previous
    xx=x+np.array(offsets)
    assert min(xx)>ax.get_xlim()[0] and max(xx)<ax.get_xlim()[1]
    assert min(y)>ax.get_ylim()[0] and max(y)<ax.get_ylim()[1]
    art=ax.scatter(xx,y,s=11.5,color=color,edgecolor="white",linewidth=.23,alpha=.51,zorder=2)
    assert np.array_equal(art.get_offsets()[:,1],y)
    print(fig,terms,len(y),y.min(),y.max())


def canvas(i):
    w,h = DIMENSIONS[i-1]
    return plt.figure(figsize=(w/2.54,h/2.54), dpi=150)


def heading(fig,x,y,label):
    fig.text(x,y,label,fontsize=9.6,weight="bold",va="center")


def axis(fig,box,xlabel,ylabel):
    ax = fig.add_axes(box)
    ax.set(xlabel=xlabel,ylabel=ylabel)
    ax.grid(axis="y",color=LIGHT,lw=.55)
    return ax


def rule(ax,y):
    ax.axhline(y,color=GREY,ls=(0,(4,3)),lw=1,zorder=1.7)


def series(ax,x,y,se,color=BLUE,marker="o",ls="-",**kw):
    return ax.errorbar(x,y,yerr=se,color=color,marker=marker,mfc=color,
                       mec="white",mew=.72,ms=4.7 if marker=="s" else 4.9,lw=1.4,ls=ls,
                       elinewidth=1.1,capsize=4.0,zorder=3,**kw)


def key(color=BLUE,marker="o",ls="-"):
    return Line2D([],[],color=color,marker=marker,ls=ls,ms=5,
                  mfc="white" if color==GREY else color)


def legend(fig,xy,handles,names):
    fig.legend(handles,names,loc="center",bbox_to_anchor=xy,ncols=len(names),
               borderaxespad=0,borderpad=0)


def arrow(ax,start,end,color=INK,style="-|>",lw=1.2):
    ax.annotate("",end,start,arrowprops=dict(arrowstyle=style,lw=lw,color=color,
                shrinkA=0,shrinkB=0,mutation_scale=9))


def note(ax,x,y,s,**kw):
    opts = dict(ha="center",va="center",fontsize=8.3)
    opts.update(kw)
    ax.text(x,y,s,**opts)


def blank(fig,box):
    ax = fig.add_axes(box,xlim=(0,1),ylim=(0,1))
    ax.set_axis_off()
    return ax


def fig1():
    """Concept only. Introduction, Sect. 4.1.2 and Fig. 1 caption.
    All x, widths, relief and mixture weights below are dimensionless drawing
    coordinates. The two end peaks are identically shaped translated Gaussians.
    """
    fig = canvas(1)
    heading(fig,.025,.947,"(a)  Changing zircon populations")
    heading(fig,.520,.947,"(b)  Unroofing within one source")
    a = blank(fig,[.02,.492,.455,.416])
    x = np.linspace(0,1,601)
    def peak(c,width):
        return np.exp(-.5*((x-c)/width)**2)
    # Three schematic equal-area spectra on a common scale.
    arrow(a,(.099,.115),(.099,.865))
    note(a,.044,.49,"Up-section",rotation=90)
    for base,f in [(.11,.25),(.388,.50),(.666,.75)]:
        xp = .16+.82*x
        for y,color in [((1-f)*peak(.24,.065),RED),(f*peak(.76,.065),BLUE)]:
            a.fill_between(xp,base,base+.279*y,color=color,alpha=.27,lw=0)
        a.plot(xp,base+.279*((1-f)*peak(.24,.065)+f*peak(.76,.065)),color=INK,lw=1.0)
        a.hlines(base,.16,.98,lw=.6,color=GREY)
    note(a,.357,.043,"Younger",color=RED,weight="bold")
    note(a,.783,.043,"Older",color=BLUE,weight="bold")
    # Cross sections, lower = earlier. Same contact, progressively eroded top.
    b = blank(fig,[.52,.492,.455,.416])
    xx = np.linspace(0,1,401)
    contact = .181+.10*np.exp(-((xx-.45)/.24)**2)+.028*np.sin(9*xx)
    initial = np.interp(xx,[0,.1,.24,.31,.41,.57,.73,.82,1],
                         [.30,.32,.42,.389,.441,.334,.39,.36,.30])
    eroded = np.interp(xx,[0,.09,.24,.4,.49,.60,.78,.89,1],
                        [.24,.27,.225,.16,.155,.204,.247,.237,.21])
    for base,surface in [(.035,initial),(.515,eroded)]:
        xpos=.014+.968*xx
        interface=base+np.minimum(contact,surface)
        b.fill_between(xpos,base,interface,facecolor="#C3E3F3",edgecolor=BLUE,lw=.7)
        b.fill_between(xpos,interface,base+surface,where=surface>contact,
                       facecolor="#F9D5BA",edgecolor=RED,lw=.65)
        b.plot(xpos,base+surface,color=INK,lw=1.15)
    b.plot(xpos,.515+initial,color=GREY,ls=(0,(3,2)),lw=.9)
    note(b,.49,.142,"Crystalline basement",weight="bold")
    note(b,.35,.350,"Volcanic cover",weight="bold")
    note(b,.469,.585,"Exposed basement",weight="bold")
    arrow(b,(.46,.632),(.46,.673),lw=.85)
    note(b,.48,.802,"Erosion",color=GREY)
    for q in [.33,.63]:
        arrow(b,(q,.829),(q,.739),GREY,lw=.9)
    fig.add_artist(Line2D([.025,.975],[.466,.466],transform=fig.transFigure,color=LIGHT,lw=.8))
    heading(fig,.025,.422,"(c)  Midpoints of two translated peaks")
    legend(fig,(.802,.422),[Line2D([],[],color=GREY,ls="--",lw=1)],
           ["Endpoint distributions"])
    p,q = peak(.22,.051),peak(.78,.051)
    for left,curve,color,title in [(.043,(p+q)/2,BLUE,"Binwise L² midpoint"),
                                   (.533,peak(.50,.051),RED,"Wasserstein midpoint")]:
        ax = blank(fig,[left,.048,.422,.326])
        note(ax,.50,.92,title,weight="bold",color=color,fontsize=9)
        for r in [p,q]:
            ax.plot(x,.205+.585*r,ls=(0,(3,2)),lw=1,color=GREY)
        ax.fill_between(x,.205,.205+.585*curve,color=color,lw=0,alpha=.23)
        ax.plot(x,.205+.585*curve,color=color,lw=1.7)
        arrow(ax,(0,.205),(.999,.205),lw=.75)
        note(ax,.50,.081,"Zircon age")
    return fig


def fig2():
    """Analytic model schematic from Table 1, Eqs. (1),(2),(5), Sects. 2.1-2.5.
    Ellipses show one marginal SD along each axis, before clipping.
    No grain coordinates or observed horizons are generated.
    """
    fig = canvas(2)
    heading(fig,.027,.951,"(a)  Source distributions")
    heading(fig,.607,.951,"(b)  Mixing trend")
    a = axis(fig,[.111,.586,.444,.300],"U-Pb age (Ma)","εHf")
    a.grid(False)
    a.set(xlim=(0,3000),ylim=(-30,15),xticks=[0,1000,2000,3000],
          yticks=[-30,-20,-10,0,15],yticklabels=["−30","−20","−10","0","+15"])
    a.spines[["top","right"]].set_visible(True)
    a.vlines(np.linspace(0,3000,65)[1:-1],-30,15,color=LIGHT,lw=.37,zorder=0)
    a.hlines(np.linspace(-30,15,17)[1:-1],0,3000,color=LIGHT,lw=.37,zorder=0)
    for u,v,col,shade,ls in [(705,2.7,BLUE,"#B0D9EF","-"),
                              (705-400,2.7,BLUE,"white","--"),
                              (1850,-8,RED,"#F9D5BA","-")]:
        a.add_patch(Ellipse((u,v),2*60,2*3,fc=shade,ec=col,lw=1.15,ls=ls))
    arrow(a,(705-60,2.7),(305+60,2.7),BLUE,lw=1.2)
    note(a,880,3,"A  (705, +2.7)",color=BLUE,ha="left",weight="bold")
    note(a,515,9.5,"δs(t)",color=BLUE,weight="bold")
    note(a,1850,-15.5,"B  (1850, −8)",color=RED,weight="bold")
    note(a,1500,-25.2,"64 × 16 bins",weight="bold")
    b = axis(fig,[.700,.586,.267,.300],"Normalised position, s(t)","Linear component of w$_{A}$")
    b.set(xlim=(0,1),ylim=(.40,.655),xticks=[0,.5,1],xticklabels=["0","0.5","1"],
          yticks=[.4,.45,.5,.55,.6,.65])
    for mt,ls,col in [(0,"--",GREY),(.15,"-",BLUE)]:
        b.plot([0,1],[.45,.45+mt],color=col,ls=ls,lw=1.65)
    note(b,.38,.565,"mt = 0.15",color=BLUE,weight="bold")
    note(b,.65,.423,"mt = 0",color=GREY,weight="bold")
    fig.text(.5,.435,"Source A shifts by 400 Ma over the full interval shown. Source B is stationary.",
             fontsize=8.5,ha="center",va="center")
    fig.add_artist(Line2D([.025,.975],[.39,.39],transform=fig.transFigure,color=LIGHT,lw=.8))
    heading(fig,.027,.345,"(c)  Sampling and blind fitting")
    c = blank(fig,[.024,.03,.952,.283])
    note(c,.233,.851,r"$w_{Ai} = \mathrm{clip}(0.45 + \mathrm{mt}\,s_i + \eta_i,\,0.05,\,0.95)$",fontsize=9)
    note(c,.233,.657,r"Independent $\eta_i$ (SD 0.02)",color=GREY)
    arrow(c,(.233,.548),(.233,.389),lw=1)
    note(c,.233,.288,r"$N_{Ai}\sim\mathrm{Binomial}(n, w_{Ai})$",fontsize=9)
    note(c,.233,.091,"Histogram smoothing: SD 1 bin per axis",fontsize=8.1)
    # Same mixture input is passed to both fits.
    c.plot([.42,.49,.49],[.275,.275,.78],color=INK,lw=1)
    for y,model,details,col in [(.78,"FULL","Age and εHf shifts free",BLUE),
                                (.275,"DRIFT0","All shifts fixed at zero",RED)]:
        arrow(c,(.49,y),(.544,y),lw=1)
        note(c,.565,y,model,color=col,weight="bold",ha="left",fontsize=9)
        note(c,.715,y,details,ha="left",fontsize=8.15)
    note(c,.765,.524,"Both fit proportions at each horizon",weight="bold")
    note(c,.765,.091,"Transport blur = 0.02",color=GREY)
    return fig



def fig3():
    fig = canvas(3)
    ax = axis(fig,[.145,.185,.814,.700],"Imposed displacement, δ (Ma)",
              "Relative reduction in error")
    x,y,e,_ = GAINS.T
    ax.set(xlim=(-48,448),ylim=(-.20,1.10),xticks=x,yticks=np.arange(-.2,1.01,.2))
    rule(ax,0)
    for d,m in zip(x,y):
        for mt,color in [(0,BLUE),(.15,RED)]:
            scatter(ax,3,d,color,32,delta=d,mt=mt)
        note(ax,d,1.060,f"{m:+.3f}",color=INK,weight="bold",fontsize=9)
    series(ax,x,y,e,color=INK,ls="none")
    note(ax,312,.055,"Equal errors",color=GREY)
    dots=[Line2D([],[],ls="",marker="o",alpha=.51,color=c,ms=3.5) for c in (BLUE,RED)]
    legend(fig,(.54,.944),[*dots,key(INK,"o","none")],
           ["mt = 0","mt = 0.15","Pooled mean ± 1 SE"])
    return fig


def fig4():
    fig = canvas(4)
    ax = axis(fig,[.119,.177,.845,.673],"Mixing trend, mt","Signed drift recovery")
    x,y,e,old = TREND.T
    ax.set(xlim=(-.033,.324),ylim=(.33,1.12),xticks=x,
           xticklabels=[f"{t:.2f}" for t in x],yticks=np.arange(.4,1.11,.1))
    for d,m in zip(x,y):
        scatter(ax,4,d,BLUE,.013,mt=d)
        high=max(r["value"] for r in pick(DOTS,figure=4,mt=d))
        note(ax,d,high+.058,f"{m:.3f}",color=BLUE,weight="bold")
    ax.plot(x,old,color=GREY,lw=1.2,ls="--",marker="s",mfc="white",ms=4.5,zorder=2.4)
    series(ax,x,y,e)
    off = offset_copy(ax.transData,fig=fig,x=-21,units="points")
    series(ax,[0],[CHECK[0]],[CHECK[1]],GREEN,"D","none",transform=off)
    legend(fig,(.525,.928),[key(),key(GREEN,"D","none"),key(GREY,"s","--")],
           ["6 restarts (±1 SE)","12 restarts (mt = 0, ±1 SE)","Earlier mean (2 restarts)"])
    return fig


def fig5():
    fig = canvas(5)
    heading(fig,.025,.94,"(a)  Signed recovery")
    heading(fig,.518,.94,"(b)  Decision criteria")
    x,u,i,v,j,gap,diff,gap_z = BENCH.T
    label = "Imposed displacement, δ (Ma)"
    a = axis(fig,[.108,.179,.362,.593],label,"Signed drift recovery")
    a.set(xlim=(50,450),ylim=(.30,1.17),xticks=x,yticks=np.arange(.3,1.11,.1))
    rule(a,1)
    for d in x:
        scatter(a,5,d,BLUE,37,delta=d,mt=0)
        scatter(a,5,d,RED,37,delta=d,mt=.15)
    series(a,x,u,i)
    series(a,x,v,j,RED,"s","--")
    legend(fig,(.286,.849),[key(),key(RED,"s","--")],["mt = 0","mt = 0.15"])
    b = axis(fig,[.608,.179,.362,.593],label,"Estimate / SE")
    # Compare discrete conditions side by side. Horizontal labels are the three
    # tested displacements. Bar heights are the unrounded multiples.
    levels = np.arange(len(x))
    b.set(xlim=(-.48,2.48),ylim=(0,12.4),xticks=levels,
          xticklabels=[str(int(t)) for t in x],yticks=[0,3,6,9,12])
    for h,col,dx in [(GAINS[1:,3],BLUE,-.186),(gap_z,RED,.186)]:
        b.bar(levels+dx,h,width=.32,color=col)
        for p,z in zip(levels+dx,h):
            note(b,p,z+(.46 if round(z,1)!=2.2 else -.65),f"{z:.1f}",weight="bold",
                 fontsize=8.1,color=INK if round(z,1)!=2.2 else "white")
    b.axhline(3,color=INK,lw=1.1,ls=(0,(4,2)),zorder=3)
    legend(fig,(.789,.849),[Patch(fc=BLUE),Patch(fc=RED)],["Mean gain","Recovery gap"])
    return fig


def fig6():
    fig = canvas(6)
    for x,title in [(.023,"(a)  B = 40"),(.349,"(b)  n = 300"),(.674,"(c)  n = 300")]:
        heading(fig,x,.936,title)
    legend(fig,(.350,.836),[key(),key(RED,"s","--")],["Mean gain","Recovery gap"])
    legend(fig,(.837,.836),[key(RED,"s","--"),key()],["DRIFT0","FULL"])
    for ix,left in enumerate([.099,.413,.753]):
        xs = [75,150,300,600] if ix==0 else [20,40,80]
        ax = axis(fig,[left,.191,.221,.553],
                  "Grains per sample, n" if ix==0 else "Horizons, B",
                  "Estimate ± 1 SE" if ix==0 else ("" if ix==1 else "Median error ± 1 robust SE"))
        ax.set_xscale("log",base=2)
        ax.set(xlim=(xs[0]/1.34,xs[-1]*1.34),xticks=xs,xticklabels=xs)
        ax.minorticks_off()
        if ix<2:
            data = [SAMPLING[40,x] if ix==0 else SAMPLING[x,300] for x in xs]
            ax.set(ylim=(0,.8),yticks=np.arange(0,.81,.2))
        else:
            data = [MEDIANS[x] for x in xs]
            ax.set(ylim=(0,.4),yticks=np.arange(0,.41,.1))
        u,i,v,j = np.array(data).T
        series(ax,xs,u,i)
        series(ax,xs,v,j,RED,"s","--")
    return fig


def main():
    verify()
    DEST.mkdir(exist_ok=True,parents=True)
    print(f"Python {sys.version.split()[0]}, numpy {np.__version__}, matplotlib {mpl.__version__}")
    for i,draw in enumerate((fig1,fig2,fig3,fig4,fig5,fig6),1):
        fig = draw()
        fig.canvas.draw()
        if i in (3,4,5):
            from matplotlib.collections import PathCollection
            assert sum(len(c.get_offsets()) for ax in fig.axes for c in ax.collections
                       if isinstance(c,PathCollection))=={3:96,4:84,5:72}[i]
        stem = f"fig{i:02d}"
        strings = [t.get_text() for t in fig.findobj(Text) if t.get_visible() and t.get_text()]
        (LOG/f"{stem}_labels.txt").write_text("\n".join(strings)+"\n",encoding="utf-8")
        fig.savefig(DEST/f"{stem}.pdf",metadata={"CreationDate":None,"ModDate":None})
        fig.savefig(DEST/f"{stem}.png",dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    main()

