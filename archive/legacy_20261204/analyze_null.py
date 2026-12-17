"""Size-matched demand baseline and across-network robustness correlations."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, t

from pilot import N, OUT


def summarize():
    raw = pd.read_csv(OUT / "trajectories.csv.gz")
    m = raw.lmcc_size
    raw["S_null"] = m * (m - 1) / (N * (N - 1))
    raw["excess"] = raw.S - raw.S_null
    raw["abs_gap"] = (raw.C - raw.F).abs()
    metrics = ["S", "S_null", "excess", "abs_gap"]
    per_graph = raw.groupby(["sample", "q"])[metrics].mean()
    groups = per_graph.groupby("q")
    means = groups.mean()
    widths = groups.sem().mul(t.ppf(.975, groups.size() - 1), axis=0)
    curves = means.join((means-widths).add_suffix("_lo")).join((means+widths).add_suffix("_hi"))
    curves.to_csv(OUT / "null_curves.csv")

    areas = pd.read_csv(OUT / "areas.csv").set_index("sample")
    for sample, group in per_graph.groupby(level="sample"):
        q = group.index.get_level_values("q")
        areas.loc[sample, ["mean_excess", "D_abs"]] = np.trapz(
            group[["excess", "abs_gap"]], x=q, axis=0) / (q.max() - q.min())
    areas.to_csv(OUT / "null_networks.csv")
    return curves, areas


def plot(curves, areas):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.7))
    fig.subplots_adjust(left=.065, right=.985, top=.76, bottom=.20, wspace=.32)
    fig.text(.065, .91, "Demand retention at matched component size", fontsize=21, weight="bold", color="#19394a")
    fig.text(.065, .836, "100 nodes   /   30 networks   /   10 random failure sequences per network", color="#4b6472")
    a, b, c = axes
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.19)
        ax.set_axisbelow(True)
    for ax in (a, b):
        ax.set_xlim(0, .4)
        ax.set_xticks(np.arange(5) / 10)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlabel("Externally failed nodes, q")
    q = curves.index.to_numpy()
    a.set_title("Retained original demand", loc="left", fontweight="bold")
    a.plot(q, curves.S, color="#117477", lw=2.7, label="Observed LMCC")
    a.plot(q, curves.S_null, "--", color="#9c572b", lw=2, label="Uniform subset")
    a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    a.legend(frameon=False)
    b.set_title("Observed minus uniform", loc="left", fontweight="bold")
    b.fill_between(q, 100*curves.excess_lo.to_numpy(), 100*curves.excess_hi.to_numpy(),
                   color="#147a7a", alpha=.2, linewidth=0)
    b.plot(q, 100*curves.excess, color="#117477", lw=2.5)
    b.set_ylabel("Percentage points")
    c.set_title("Paired robustness areas", loc="left", fontweight="bold")
    bounds = [min(areas.R_C.min(), areas.R_F.min())-.025,
              max(areas.R_C.max(), areas.R_F.max())+.025]
    c.plot(bounds, bounds, "--", color="#909da5", lw=1, label="Equal areas")
    c.scatter(areas.R_C, areas.R_F, s=28, color="#245f87", alpha=.85)
    c.set(xlim=bounds, ylim=bounds, xlabel="Connectivity area, $R_C$", ylabel="Functional area, $R_F$")
    c.set_aspect("equal", adjustable="box")
    c.legend(frameon=False, loc="upper left")
    fig.text(.065, .047, "Band: pointwise 95% CI over networks. Each scatter point represents one network over q = 0–40%.", color="#4b6472", fontsize=10)
    fig.savefig(OUT / "null_comparison.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    curves, areas = summarize()
    plot(curves, areas)
    print("Pearson", pearsonr(areas.R_C, areas.R_F).statistic)
    print("Spearman", spearmanr(areas.R_C, areas.R_F).statistic)
    width = t.ppf(.975, len(areas)-1) * areas.mean_excess.sem()
    print("Integrated excess and 95% CI half-width", areas.mean_excess.mean(), width)
