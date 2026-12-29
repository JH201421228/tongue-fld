"""Rebuild Figure 5 from the two paired trees and archived paired intervals."""
import argparse
import csv
import io
from pathlib import Path
from zipfile import ZipFile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p=argparse.ArgumentParser()
p.add_argument("supplement",type=Path)
p.add_argument("target",type=Path)
args=p.parse_args()
with ZipFile(args.supplement) as z:
    baseline=list(csv.DictReader(io.StringIO(z.read("inference-subgroup-gains.csv").decode("utf-8-sig"))))
with Path("reports/review/subgroup-auroc.csv").open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==len(baseline)==7
for row,old in zip(rows,baseline):
    assert row["group"]=={"Source sex 1":"Male","Source sex 2":"Female"}.get(old["group"],old["group"])
    assert all(row[k]==old[k] for k in ("n","positive"))
    assert abs(float(row["gain"])-float(old["gain"]))<1e-12
    row.update(lower=old["lower"],upper=old["upper"])
args.target.mkdir(exist_ok=True,parents=True)
with (args.target/"inference-subgroup-gains.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
navy,teal,blue,grey="#173957","#00766f","#416dae","#53697a"
plt.rcParams.update({"pdf.fonttype":42,"font.size":9.5,"font.family":"DejaVu Sans","text.color":navy})
fig=plt.figure(figsize=(7.6,3.05))
ax=fig.add_axes([.002,.02,.996,.97])
ax.set(xlim=(0,1),ylim=(-1.35,7.55))
ax.axis("off")
def text(x,y,s,align="center",bold=False,col=navy):
    ax.text(x,y,s,ha=align,va="center",fontsize=9.2 if bold else 9.5,
            color=col,weight="bold" if bold else "normal")
for x,s in [(.004,"Subgroup"),(.229,"Positive / total"),(.366,"Clinical"),(.48,"Combined"),(.647,"AUROC gain"),(.877,"Gain [95% interval]")]:
    text(x,7.04,s,"left" if x<.01 else "center",True)
for y in [6.56,3.5,1.5]:
    ax.hlines(y,0,1,color="#c6cdd3",lw=.75)
def xcoord(v): return .551+v*1.08
ax.vlines(xcoord(0),-.48,6.53,color=grey,ls=":",lw=.85)
for i,row in enumerate(rows):
    y=6-i
    col=teal if i<3 else blue if i<5 else grey
    text(.004,y,["BMI <23","23 ≤ BMI <25","BMI ≥25","Age <55","Age ≥55","Male","Female"][i],"left")
    text(.229,y,f"{int(row['positive']):,} / {int(row['n']):,}")
    for x,k in ((.366,"clinical"),(.48,"combined")):
        text(x,y,f"{float(row[k]):.3f}")
    g,l,h=[float(row[k]) for k in ("gain","lower","upper")]
    ax.plot([xcoord(l),xcoord(h)],[y,y],color=col,lw=1.8)
    ax.scatter(xcoord(g),y,s=21,color=col,zorder=4)
    text(.877,y,f"{g:.3f} [{l:.3f}, {h:.3f}]",col=col)
ax.hlines(-.53,xcoord(0),xcoord(.18),color=grey,lw=.75)
for v in [0,.05,.10,.15]:
    ax.vlines(xcoord(v),-.66,-.53,color=grey,lw=.75)
    text(xcoord(v),-1.02,f"{v:.2f}" if v else "0")
fig.savefig(args.target/"subgroups.pdf",metadata={"CreationDate":None})
plt.close(fig)
