"""Generate the review plot from the public aggregate CSV tables."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
TABLES=HERE.parents[1]/"results/serving"
with (TABLES/"final_pressure_9rps.csv").open() as f:
    pressure=list(csv.DictReader(f))
with (TABLES/"final_hardware_samples.csv").open() as f:
    hardware=list(csv.DictReader(f))
fig, (left,right)=plt.subplots(1,2,figsize=(10.8,4.2))
x=range(3)
arms=("B2","B4","B5")
bars=left.bar(arms,[float(next(r["window_goodput"] for r in pressure if r["arm"]==arm)) for arm in arms],
               color=["#126b78","#b5652b","#785497"])
left.bar_label(bars,fmt="%.3f",padding=4)
left.set_ylim(0,5.3)
left.set_title("Current, 9 offered req/s · mean of two rounds")
left.set_ylabel("Window goodput (req/s)")
for mode,c,marker,label in (("current","#136d83","o","Current"),("unlocked_historical","#a04d26","s","Unlocked historical snapshot")):
    for i,arm in enumerate(arms):
        rows=[r for r in hardware if (r["batch"],r["arm"])==(mode,arm)]
        points=[float(r["sm_median_mhz"]) for r in rows]
        right.scatter([i-.06 if mode=="current" else i+.06]*len(points),points,c=c,marker=marker,s=52,label=label if i==0 else None)
right.set_xticks(list(x),arms)
right.set_title("Fixed concurrency · per-round SM medians")
right.set_ylabel("SM clock (MHz)")
right.set_ylim(1040,1350)
right.legend(loc="upper center",fontsize=8)
for ax in (left,right):
    ax.set_axisbelow(True)
    ax.grid(axis="y",alpha=.22)
fig.text(.08,.04,"Sources: Final Auto v1 and the archived 11/24 unlocked snapshot. No unlocked pressure data in this snapshot.",fontsize=9)
fig.tight_layout(rect=(0,.08,1,1))
fig.savefig(HERE/"final_review.png",dpi=150)
