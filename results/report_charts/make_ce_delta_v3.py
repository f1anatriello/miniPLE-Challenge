import sys,os
sys.path.insert(0,'/tmp/fig/sc')
import analizza_run as a
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
PET,BOR,GR,OR="#006778","#6F0A19","#8c8c8c","#C9822B"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8})
B=a.carica_run("/tmp/fig/base","baseline")
rad="/tmp/fig/data/runs"
R=a.carica_run(f"{rad}/R-like","R-like");W=a.carica_run(f"{rad}/W-like","W-like");N=a.carica_run(f"{rad}/noPLE-25","noPLE-25")
tps=163840; mix=9155*tps/1e9; cool=12817*tps/1e9; PH=[9000,12750,18310]
out="/mnt/project-files/report/figures"
def style(ax):
    ax.spines[["top","right"]].set_visible(False);ax.grid(color="#ececec",lw=0.5);ax.set_axisbelow(True)
    ax.axvspan(mix,cool,color="#f2f2f2",lw=0,zorder=0)
def ce_fig(runs,name):
    vs=sorted(set(B["val"]).intersection(*[set(r["val"]) for r,_,_ in runs]))
    tok,vb=a.serie_val(B,vs);m=tok>=0.4
    fig,ax=plt.subplots(figsize=(3.4,1.9));style(ax)
    ax.plot(tok[m],vb[m],color=GR,lw=1.3,label="Baseline (3.0082)")
    for r,c,l in runs:
        _,v=a.serie_val(r,vs);ax.plot(tok[m],v[m],color=c,lw=1.3,label=f"{l} ({v[-1]:.4f})")
    ax.axhline(3.0082,color="#333",lw=0.6,ls="--")
    ax.set_ylim(2.93,3.45);ax.set_xlim(0.35,3.1);ax.legend(frameon=False,fontsize=7,loc="upper right")
    ax.set_ylabel("Val. CE (nats)");ax.set_xlabel("Training tokens (billions)")
    fig.savefig(f"{out}/{name}.pdf",bbox_inches="tight");fig.savefig(f"{out}/{name}.png",dpi=300,bbox_inches="tight",facecolor="white");plt.close(fig)
ce_fig([(R,PET,"R-like"),(W,BOR,"W-like")],"ce_rlike_wlike")
ce_fig([(N,OR,"noPLE")],"ce_nople25_only")
# delta all
runs=[(R,PET,"R-like",{9000:9,12750:-9}),(N,OR,"noPLE",{9000:-9,12750:9}),(W,BOR,"W-like",{9000:9,12750:9})]
vs=sorted(set(B["val"]).intersection(*[set(r["val"]) for r,_,_,_ in runs]))
tok,vb=a.serie_val(B,vs)
fig,ax=plt.subplots(figsize=(3.4,2.4));style(ax)
ax.axhline(0,color=GR,lw=0.8)
md=tok>=0.25
split={}
for r,c,l,dys in runs:
    _,v=a.serie_val(r,vs);d=v-vb
    ax.plot(tok[md],d[md],color=c,lw=1.0,label=l,alpha=0.9)
    for st in (9000,12750,18310):
        k=vs.index(st)
        if not (st==12750 and l in ("R-like","noPLE")):
            ax.plot([tok[k]],[d[k]],"o",ms=3.6,color=c,mec="white",mew=0.6,zorder=5)
        else:
            split.setdefault("y",[]).append(d[k]);split["x"]=tok[k]
        if st==18310:
            ax.annotate("%+.3f"%d[k],(tok[k],d[k]),xytext=(4,0),textcoords="offset points",ha="left",va="center",fontsize=6.5,color=c,fontweight="bold")
        else:
            ax.annotate("%+.3f"%d[k],(tok[k],d[k]),xytext=(0,dys[st]),textcoords="offset points",ha="center",va="center",fontsize=6.5,color=c,fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.1",fc="white",ec="none",alpha=0.85),zorder=6)
ym=sum(split["y"])/2
ax.plot([split["x"]],[ym],marker="o",ms=6,fillstyle="left",color=PET,markerfacecoloralt=OR,mec="white",mew=0.6,zorder=7,ls="none")
ax.set_ylim(-0.056,0.003);ax.set_xlim(0.2,3.35)
ax.set_ylabel(r"$\Delta$CE vs. baseline (nats)");ax.set_xlabel("Training tokens (billions)")
ax.legend(frameon=False,fontsize=7,loc="upper center",ncol=3,bbox_to_anchor=(0.5,1.14))
fig.savefig(f"{out}/delta_ce_all.pdf",bbox_inches="tight");fig.savefig(f"{out}/delta_ce_all.png",dpi=300,bbox_inches="tight",facecolor="white");plt.close(fig)
