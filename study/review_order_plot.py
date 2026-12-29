"""Descriptive diagnostic only. Equal-count bins follow release order."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path("reports/review")
with (root/"order-bins.csv").open() as f:
    data = list(csv.DictReader(f))
fig, ax = plt.subplots(2,1,figsize=(7,4.5),sharex=True,layout="constrained")
x = np.arange(1,len(data)+1)
for a,field,title,scale,color in zip(ax,["prevalence","hue_deg"],
        ["A   Ultrasound-positive participants (%)","B   Mean tongue hue (degrees)"],
        [100,1],["#165F73","#AA5126"]):
    v=np.array([float(row[field]) for row in data])*scale
    a.plot(x,v,"o-",color=color,lw=1.4,ms=4)
    if field=="prevalence":
        a.axhline(100*2027/5717,color="#5C646A",ls="--",lw=1)
    a.set_title(title,loc="left",fontsize=10,fontweight="medium")
    a.grid(axis="y",alpha=.2)
    a.spines[["top","right"]].set_visible(False)
    a.set_xticks(x)
    a.tick_params(labelsize=8)
    a.margins(x=.025,y=.18)
ax[1].set_xlabel("Consecutive release ID groups (285–286 participants per group)",fontsize=9)
fig.savefig(root/"order-diagnostic.pdf",metadata={"CreationDate":None})
fig.savefig("runs/review/order-preview.png",dpi=112)
