"""Plot the measured curves and mean per-trajectory loss decomposition."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from pilot import OUT

data = pd.read_csv(OUT / "curves.csv")
q = data.q.to_numpy()
fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.2))
fig.subplots_adjust(left=.075, right=.982, bottom=.20, top=.75, wspace=.28)
fig.text(.074, .925, "Random failures in a two-layer network", fontsize=23, weight="bold", color="#17364A")
fig.text(.075, .858, "100 nodes  /  Mean degree 5 in each layer  /  30 networks × 10 failure sequences", color="#476174", fontsize=11)
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9CAFB6")
    ax.set_xlim(0, .4)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(np.arange(5)/10)
    ax.set_yticks(np.arange(6)/5)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.tick_params(colors="#476174", length=3)
    ax.set_xlabel("Externally failed nodes, q", labelpad=8)
    ax.grid(axis="y", color="#D9E1E4", lw=.6)
    ax.set_axisbelow(True)

ax, loss = axes
ax.set_title("Connectivity and function", loc="left", fontweight="bold", pad=10)
colors = {"C":"#12639A", "F":"#A83C34", "S":"#BB741A", "H":"#317C72"}
for key, label, style in [("C","C   LMCC","-"), ("F","F   Function","-"),
                           ("S","S   Demand retained","--"), ("H","H   Path efficiency",":")]:
    if key in ("C", "F"):
        ax.fill_between(q, data[key+"_lo"].to_numpy(), data[key+"_hi"].to_numpy(),
                        color=colors[key], alpha=.13, linewidth=0)
    ax.plot(q, data[key], style, lw=2.4, color=colors[key], label=label)
ax.legend(loc="lower left", frameon=True, framealpha=.95, fontsize=9)
loss.set_title("Where initial function goes", loc="left", fontweight="bold", pad=10)
loss.stackplot(q, data.F, data.L_H, data.L_S, colors=["#367B75","#E8AB46","#DFE7EC"],
               labels=["Retained function, F", "Path elongation, S(1−H)", "Lost demand, 1−S"])
loss.legend(loc="center right", framealpha=.95, fontsize=9)
fig.text(.075, .045, "Lines show network means. Shading around C and F gives pointwise 95% confidence intervals across networks.", fontsize=9, color="#476174")
fig.savefig(OUT / "random_failures.png", dpi=170, facecolor="white")
