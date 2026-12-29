import sys
sys.path.insert(0,'/tmp/fig/sc')
import analizza_run as a
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import mark_inset
PET,BOR,GR,OR="#006778","#6F0A19","#8c8c8c","#C9822B"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8})
B=a.carica_run("/tmp/fig/base","baseline")
rad="/tmp/fig/data/runs"
runs=[(a.carica_run(f"{rad}/R-like","R-like"),PET,"R-like"),(a.carica_run(f"{rad}/W-like","W-like"),BOR,"W-like"),(a.carica_run(f"{rad}/noPLE-25","noPLE-25"),OR,"noPLE")]
vs=sorted(set(B["val"]).intersection(*[set(r["val"]) for r,_,_ in runs]))
tok,vb=a.serie_val(B,vs)
tps=163840; mix=9155*tps/1e9; cool=12817*tps/1e9
fig,ax=plt.subplots(figsize=(3.4,2.3))
ax.spines[["top","right"]].set_visible(False);ax.grid(color="#ececec",lw=0.5);ax.set_axisbelow(True)
ax.axvspan(mix,cool,color="#f2f2f2",lw=0,zorder=0)
m=tok>=0.4
ser=[(vb,GR,"Baseline (3.0082)",1.3)]
for r,c,l in runs:
    _,v=a.serie_val(r,vs);ser.append((v,c,f"{l} ({v[-1]:.4f})",1.2))
for v,c,l,lw in ser: ax.plot(tok[m],v[m],color=c,lw=lw,label=l)
ax.plot([0.35,3.1],[3.0082,3.0082],color="#333",lw=0.6,ls="--")
ax.set_ylim(2.93,3.45);ax.set_xlim(0.35,4.75);ax.set_xticks([0.5,1.0,1.5,2.0,2.5,3.0]);ax.spines["bottom"].set_bounds(0.35,3.1)
ax.set_ylabel("Val. CE (nats)");ax.set_xlabel("Training tokens (billions)")
ax.legend(frameon=False,fontsize=6.5,loc="upper right",bbox_to_anchor=(1.02,1.03))
ins=ax.inset_axes([0.73,0.05,0.27,0.52]);ins.set_zorder(10)
z=tok>=2.7
for v,c,l,lw in ser: ins.plot(tok[z],v[z],color=c,lw=1.2,marker="o",ms=1.6)
ins.axhline(3.0082,color="#333",lw=0.6,ls="--")
ins.set_xlim(2.7,3.03);ins.set_ylim(2.958,3.03)
ins.tick_params(labelsize=6,length=2);ins.set_xticks([2.75,3.0]);ins.set_xticklabels([]);ins.set_yticks([2.97,3.0]);ins.text(0.5,-0.08,"last 0.3B tokens",ha="center",va="top",transform=ins.transAxes,fontsize=6,color="#555")
ins.set_facecolor("white");ins.yaxis.tick_right()
for s in ins.spines.values(): s.set_visible(True);s.set_color("#999");s.set_linewidth(0.6)
mark_inset(ax,ins,loc1=2,loc2=3,fc="none",ec="#999",lw=0.6)
out="/mnt/project-files/report/figures"
fig.savefig(f"{out}/ce_all_zoom.pdf",bbox_inches="tight");fig.savefig(f"{out}/ce_all_zoom.png",dpi=300,bbox_inches="tight",facecolor="white")
