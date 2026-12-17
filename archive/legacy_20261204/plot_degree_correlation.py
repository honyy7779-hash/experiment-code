"""Plot robustness and its paired differences under interlayer degree matching."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from degree_correlation import DEST

areas = pd.read_csv(DEST / "area_summary.csv")
paired = pd.read_csv(DEST / "paired.csv").set_index(["low", "high"]).loc[(-.6, .6)]
curves = pd.read_csv(DEST / "curves.csv")
colors = ["#9b5040", "#596d7a", "#167674"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                     "axes.labelcolor": "#344958", "text.color": "#18374a", "font.size": 10})
fig, (a, b) = plt.subplots(1, 2, figsize=(10.6, 4.9))
fig.subplots_adjust(left=.075, right=.97, bottom=.22, top=.76, wspace=.42)
fig.text(.075, .92, "Degree matching across the two layers", weight="bold", fontsize=21)
fig.text(.075, .85, "30 paired networks   /   100 nodes   /   12 of 250 demand edges shared in every alignment", color="#4b6472")
a.set_title("Mean robustness by matching group", fontweight="bold")
for metric, offset, label, color in [("R_C", -.05, "Connectivity", "#236da1"), ("R_F", .05, "Function", "#a54e35")]:
    a.errorbar(np.arange(3)+offset, areas[metric], yerr=areas[metric+"_hi"]-areas[metric],
               fmt="o", lw=2, ms=7, capsize=4, label=label, color=color)
a.set_xticks(range(3), ["Negative", "Near zero", "Positive"])
a.set_xlim(-.45, 2.45)
a.set_ylabel("Normalized area")
a.set_xlabel("Interlayer degree correlation")
a.grid(axis="y", alpha=.2)
a.legend(frameon=False, loc="lower right")

metrics = [("R_C", "Connectivity"), ("R_F", "Function"), ("D", "Gap (C − F)"),
           ("R_S", "Demand retained"), ("mean_L_H", "Path loss")]
b.set_title("Positive minus negative matching", fontweight="bold")
b.axvline(0, ls="--", lw=1, color="#80939c")
for i, (key, label) in enumerate(metrics):
    value = paired[key]
    b.errorbar(value, i, xerr=[[value-paired[key+"_lo"]], [paired[key+"_hi"]-value]],
               color="#116f70", fmt="o", capsize=4, lw=2, ms=6)
b.set_yticks(range(len(metrics)), [item[1] for item in metrics])
b.set_ylim(len(metrics)-.5, -.5)
b.set_xlabel("Paired difference in normalized area")
b.grid(axis="x", alpha=.2)
fig.text(.075, .06, "Areas cover 0–40% external failure. Error bars show 95% confidence intervals across networks.",
         color="#4b6472", fontsize=9)
fig.savefig(DEST / "mechanism.png", dpi=180)
plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(8.8, 6.4), sharex=True, sharey=True)
fig.subplots_adjust(left=.085, right=.965, bottom=.095, top=.80, hspace=.32)
fig.text(.085, .94, "Random-failure curves by degree matching", fontsize=20, weight="bold")
for ax, key, title in zip(axes.flat, ["C", "F", "S", "H"], ["C   Connected node share", "F   Retained function",
                                                            "S   Retained demand", "H   Relative path efficiency"]):
    for (target, group), color, style in zip(curves.groupby("target"), colors, ["--", ":", "-"]):
        ax.plot(group.q, group[key], style, lw=2.2, color=color, label=f"Target ρ = {target:g}")
    ax.set_title(title, fontweight="bold")
    ax.grid(alpha=.18)
    ax.set_xticks(np.arange(5)/10)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_ylim(-.02, 1.03)
for ax in axes[-1]:
    ax.set_xlabel("Externally failed nodes, q")
handles, labels = axes[0,0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.075,.91), ncol=3, frameon=False)
fig.savefig(DEST / "curves.png", dpi=170)
plt.close(fig)
