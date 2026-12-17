"""Figures for the paired edge-overlap experiment."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from overlap import DEST

areas = pd.read_csv(DEST / "area_summary.csv")
curves = pd.read_csv(DEST / "curves.csv")
x = areas.overlap.to_numpy()
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelcolor": "#314854", "text.color": "#173747",
                     "font.size": 10, "axes.titlelocation": "left"})

fig, (a, b) = plt.subplots(1, 2, figsize=(11.2, 4.8))
fig.subplots_adjust(left=.074, right=.98, bottom=.21, top=.74, wspace=.25)
fig.text(.075, .91, "Shared edges and robustness to random failures", fontsize=21, weight="bold")
fig.text(.075, .84, "30 paired physical networks   /   100 nodes   /   Identical node degrees in both layers", color="#506575")
for ax in (a, b):
    ax.set_xlabel("Interlayer edge overlap")
    ax.set_xticks(x)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", alpha=.22)
    ax.set_axisbelow(True)
a.set_title("Connectivity and functional robustness", fontweight="bold")
for key, name, color in [("R_C", "Connectivity", "#236da1"), ("R_F", "Function", "#a34f35")]:
    a.errorbar(x, areas[key], yerr=areas[key+"_hi"]-areas[key], fmt="o-", lw=2.2,
               markersize=5, capsize=3, color=color, label=name)
a.set_ylabel("Normalized area")
a.legend(frameon=False, loc="upper left")
b.set_title("Decomposition of the mean gap", fontweight="bold")
b.bar(x, areas.mean_C_minus_S, width=.12, color="#7799ac", label="Node share minus demand share (C − S)")
b.bar(x, areas.mean_L_H, width=.12, bottom=areas.mean_C_minus_S, color="#e7a13e",
      label="Path elongation (S − F)")
b.set_ylim(0, areas.D.max()*1.5)
b.set_ylabel("Normalized area of C − F")
b.legend(frameon=False, fontsize=9, loc="upper right")
fig.text(.075, .046, "Areas cover 0–40% external failure. Error bars show 95% confidence intervals across the 30 networks.",
         fontsize=9, color="#506575")
fig.savefig(DEST / "mechanism.png", dpi=180)
plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(9, 6.8), sharex=True, sharey=True)
fig.subplots_adjust(left=.08, right=.97, top=.78, bottom=.09, hspace=.35, wspace=.13)
fig.text(.08, .935, "Random-failure curves by edge overlap", fontsize=21, weight="bold")
palette = plt.cm.viridis(np.linspace(.06, .88, len(x)))
for ax, metric, title in zip(axes.flat, ["C","F","S","H"],
                             ["C   Connected node share", "F   Retained function",
                              "S   Retained demand", "H   Relative path efficiency"]):
    for (omega, g), color in zip(curves.groupby("overlap"), palette):
        ax.plot(g.q, g[metric], lw=2, color=color, label=f"{omega:.0%}")
    ax.set_title(title, fontweight="bold")
    ax.set_ylim(-.025, 1.04)
    ax.set_xticks(np.arange(5)/10)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(alpha=.18)
for ax in axes[-1]:
    ax.set_xlabel("Externally failed nodes, q")
handles, labels = axes[0,0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.075,.91), ncol=6,
           title="Interlayer edge overlap", frameon=False)
fig.savefig(DEST / "curves.png", dpi=170)
plt.close(fig)
