"""Show graph-paired demand contrasts over the full interval and at fixed failure rates."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from demand_decoupling import DEST, OVERLAPS

areas = pd.read_csv(DEST / "paired_areas.csv")
points = pd.read_csv(DEST / "paired_points.csv")
fig, (a, b) = plt.subplots(1, 2, figsize=(11.4, 4.8))
fig.subplots_adjust(left=.08, right=.98, top=.76, bottom=.22, wspace=.27)
fig.text(.08, .92, "Functional differences on identical surviving components",
         fontsize=19, weight="bold", color="#16364a")
fig.text(.08, .85, "30 physical networks   /   10 shared failure sequences per network   /   4,950 weighted node pairs",
         fontsize=10, color="#4b6472")
a.set_title("Paired differences in functional robustness", loc="left", fontweight="bold")
for i, (contrast, color, label) in enumerate([("near-uniform", "#23796d", "Near − uniform"),
                                              ("far-uniform", "#9b4d33", "Far − uniform"),
                                              ("near-far", "#305e91", "Near − far")]):
    group = areas[areas.contrast == contrast]
    a.errorbar(np.arange(3)+(i-1)*.13, 100*group.F, yerr=100*(group.F_hi-group.F),
               fmt="o", ms=5.5, capsize=3, color=color, label=label)
a.set_xticks(range(3), ["0%", "20%", "40%"])
a.set_xlim(-.4, 2.4)
a.set_xlabel("Interlayer edge overlap")
a.set_ylabel("Difference in normalized area (pp)")
a.axhline(0, color="#777", lw=.9)
a.legend(frameon=False, fontsize=8, loc="best")
b.set_title("Near minus far at each failure rate", loc="left", fontweight="bold")
for i, (omega, color) in enumerate(zip(OVERLAPS, ["#58869a","#96753d","#326e58"])):
    group = points[(points.overlap == omega) & (points.contrast == "near-far")]
    b.errorbar(group.q + (i-1)*.004, 100*group.F, yerr=100*(group.F_hi-group.F),
               fmt="o-", color=color, capsize=3, lw=1.5, label=f"{omega:.0%} overlap")
b.set_xticks([.1,.2,.3])
b.set_xlim(.08,.32)
b.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
b.set_xlabel("Externally failed nodes")
b.set_ylabel("Difference in F (pp)")
b.legend(frameon=False, fontsize=8)
for ax in (a,b):
    ax.grid(axis="y", alpha=.2)
    ax.spines[["top","right"]].set_visible(False)
fig.text(.08, .056, "pp = percentage points. Bars give 95% paired intervals across networks. Areas cover 0–40% external failure.",
         fontsize=9, color="#4b6472")
fig.savefig(DEST / "paired_demand.png", dpi=180)
