"""Figure 6. Compare matched probabilities before and after recalibration."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
import numpy as np

base=Path("reports/review")
def grouped(filename,name,field,n):
    with (base/filename).open() as f:
        rows=[r for r in csv.DictReader(f) if r["model"]==name]
    assert len(rows)==3*n
    return np.array([float(r[field]) for r in rows]).reshape(3,n).mean(axis=0)

navy="#173957"
teal="#00766f"
rust="#a1421e"
blue="#416dae"
grey="#53697a"
plt.rcParams.update({"font.size":9.6,"pdf.fonttype":42,"axes.spines.top":False,
    "axes.spines.right":False,"axes.labelcolor":navy,"axes.edgecolor":grey,
    "xtick.color":navy,"ytick.color":navy,"text.color":navy,"legend.frameon":False,
    "axes.titlelocation":"left","axes.titleweight":"bold","axes.titlesize":10})
fig=plt.figure(figsize=(7.4,5.45))
gs=fig.add_gridspec(2,2,left=.097,right=.973,top=.885,bottom=.101,wspace=.31,
                    hspace=.64,height_ratios=[1.16,.84])
axes=[fig.add_subplot(gs[0,j]) for j in range(2)]
for ax,name,label in zip(axes,["fusion","ensemble"],["A   Fusion","B   Ensemble"]):
    ax.set_title(label,pad=5)
    ax.plot([0,1],[0,1],lw=1.2,ls=":",c=grey,zorder=1)
    for key,c,m in [(name,rust,"o"),(name+"_recal",teal,"s")]:
        x,y=[grouped("calibration-deciles.csv",key,k,10) for k in ("predicted","observed")]
        ax.plot(x,y,color=c,lw=1.35,marker=m,ms=4,mec="white",mew=.5)
    ax.set(xlim=(-.014,1.015),ylim=(-.02,1.03),xlabel="Mean predicted probability",
           xticks=np.arange(0,1.01,.2),yticks=np.arange(0,1.01,.2))
    ax.grid(axis="y",color="#e1e7ea",lw=.55)
    ax.set_axisbelow(True)
axes[0].set_ylabel("Observed proportion")
fig.legend([Line2D([],[],color=rust,marker="o",ms=4),Line2D([],[],color=teal,marker="s",ms=4),
            Line2D([],[],color=grey,ls=":")],["Original","Recalibrated","Perfect calibration"],
            loc="upper center",ncol=3,fontsize=9.5,bbox_to_anchor=(.51,1.005))
ax=fig.add_subplot(gs[1,:])
ax.set_title("C   Change in net benefit after recalibration",pad=8)
ax.axhline(0,color=grey,lw=1,ls=":")
for key,label,c,mark in [("fusion","Fusion",teal,"o"),("ensemble","Ensemble",blue,"s")]:
    old,new=[grouped("calibration-curves.csv",k,"net_benefit",36) for k in (key,key+"_recal")]
    x=np.arange(5,41)/100
    ax.plot(x,(new-old)*1000,lw=1.6,c=c,marker=mark,ms=4,markevery=5,label=label,
            mec="white",mew=.6,ls="-" if key=="fusion" else "--")
ax.legend(ncol=2,loc="lower right",bbox_to_anchor=(1.01,1.01),borderaxespad=0,
          fontsize=9,columnspacing=1,handlelength=1.8)
ax.set(xlim=(.048,.402),xticks=np.arange(5,41,5)/100,xlabel="Referral threshold",
       ylabel="Change per 1,000")
ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
ax.grid(axis="y",color="#e1e7ea",lw=.55)
ax.set_axisbelow(True)
fig.savefig(base/"calibration-decision.pdf",metadata={"CreationDate":None})
fig.savefig("runs/review/figure6.png",dpi=119)
