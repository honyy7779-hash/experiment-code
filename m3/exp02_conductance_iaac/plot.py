"""Plot relative changes in episodic prediction MSE for the two fitting budgets."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("root", type=Path, nargs="?", default=Path("runs"))
root = p.parse_args().root
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1), sharey=True, constrained_layout=True)
for ax, cost in zip(axes, ("degree", "unit")):
    for folder, offset, color, label in [(root, -.15, "#18605e", "60 epochs"),
                                          (root/"long", .15, "#d98531", "180 epochs")]:
        with (folder / "prediction.csv").open() as file:
            rows = [r for r in csv.DictReader(file) if r["cost"]==cost]
        gain = [float(r["reduction_pct"]) for r in rows]
        bars = ax.barh(np.arange(5)+offset,gain,.27,color=color,label=label)
        ax.bar_label(bars,labels=[f"{g:.2f}" + ("*" if float(r["holm_p"]) < .05 else "")
                                  for g,r in zip(gain,rows)],fontsize=8,padding=3)
    ax.set_yticks(range(5),["F vs baseline", "F + control", "F + data", "F + mismatch", "F + pairs"])
    ax.set(xlim=(-1,22),ylim=(4.55,-.55),title=cost.capitalize()+" cost",xlabel="Reduction in episode MSE (%)")
    ax.spines[["top","right","left"]].set_visible(False)
    ax.axvline(0,color="#444",linewidth=.65)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False,loc="lower right",fontsize=9)
fig.suptitle("Frozen-policy value prediction   /   Added features compared with F alone   /   * Holm p < 0.05",fontsize=11)
fig.savefig(root / "prediction.png", dpi=155)
