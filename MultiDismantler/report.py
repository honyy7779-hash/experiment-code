"""Summarize independent benchmarks. All reductions over trajectories run on CUDA."""
import argparse
import csv
import json
from pathlib import Path

import torch
import numpy as np

from md.datasets import FAMILIES, SIZES, REAL
from md.env import measures

COSTS = {"unit": "单位成本", "degree": "度成本"}
METHODS = {"compact": "精简版", "reference": "作者权重", "hda": "HDA"}
COLUMNS = ("audc", "cstar", "paper_edge_audc", "paper_edge_cstar")


def read_scores(dirs):
    stats, timings, paths = {}, {}, {}
    for folder in dirs:
        with (folder / "summary.csv").open() as f:
            for row in csv.DictReader(f):
                name, cost, method, n = row["dataset"], row["cost"], row["policy"], int(row["nodes"])
                key = (cost, method, name, n)
                if key in stats:
                    raise ValueError(f"duplicate {key}")
                paths[key] = folder / f"{name}_{n}_{cost}_{method}.npz"
                with np.load(paths[key], allow_pickle=False) as z:
                    ranks, costs, edge = [torch.as_tensor(z[k], device="cuda")
                                          for k in ("ranks", "costs", "edge_costs")]
                # Recompute metrics from saved raw traces, cross-check the CSV.
                data = torch.cat([measures(ranks, costs), measures(ranks, edge)], -1)
                expected = torch.tensor([float(row[k]) for k in COLUMNS], device="cuda")
                torch.testing.assert_close(data.mean(0), expected, rtol=1e-5, atol=1e-7)
                stats[key] = data
                timings[key] = float(row["seconds"])
    return stats, timings, paths


def compare(values, other):
    """Stratified paired bootstrap, each of the 18 groups has 20 samples."""
    gen = torch.Generator(device="cuda").manual_seed(704)
    groups, count, _ = values.shape
    draw = torch.randint(count, (4000, groups, count), device="cuda", generator=gen)
    idx = torch.arange(groups, device="cuda")[None, :, None]
    a = values[idx, draw, 0].mean((1, 2))
    b = other[idx, draw, 0].mean((1, 2))
    interval = torch.quantile(100*(a/b-1), torch.tensor([.025, .975], device="cuda"))
    return [100*(values[..., 0].mean()/other[..., 0].mean()-1).item(), *interval.tolist()]


def plots(folder, training, paths, methods):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"compact": "#047859", "reference": "#315389", "hda": "#b75c19"}
    titles = {"compact": "Compact (32)", "reference": "Original weights (64)", "hda": "HDA"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.7), layout="constrained")
    for col, cost in enumerate(COSTS):
        ax = axes[0, col]
        log = training[cost]
        ax.plot([x["update"] for x in log], [x["val_audc"] for x in log],
                color=colors["compact"], lw=2)
        best = min(log, key=lambda v: v["val_audc"])
        ax.scatter(best["update"], best["val_audc"], color="#202c41", s=35, zorder=3)
        ax.set(xlabel="DQN updates", ylabel="Validation AUDC",
               title=cost.capitalize() + " cost  /  Validation")
        ax = axes[1, col]
        for method in methods:
            with np.load(paths[cost, method, "Celegans", 279], allow_pickle=False) as z:
                r = torch.as_tensor(z["ranks"][:, 0], device="cuda")
                c = torch.as_tensor(z["costs"][:, 0], device="cuda")
            x = torch.cat((c.new_zeros(1), c.cumsum(0)))
            ax.step(x.cpu().numpy(), (r/r[0]).cpu().numpy(), where="pre", label=titles[method],
                    color=colors[method], lw=1.8)
        ax.set(xlabel="Fraction of removal cost", ylabel="LMCC / initial LMCC",
               title=cost.capitalize() + " cost  /  C. elegans")
        ax.legend(frameon=False, fontsize=9)
    for ax in axes.flat:
        ax.grid(axis="y", color="#d9e0e6", lw=.6)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(folder / "curves.png", dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/main"))
    parser.add_argument("--evaluation", type=Path, nargs="+")
    args = parser.parse_args()
    folder = args.run
    default_dirs = [folder / "evaluation"]
    if not default_dirs[0].exists() and (folder / "evaluation_unit").exists():
        default_dirs = [folder / d for d in ("evaluation_unit", "evaluation_degree",
                                             "baselines", "large_baselines")]
    data, timings, paths = read_scores(args.evaluation or default_dirs)
    methods = [key for key in METHODS if any(k[1] == key for k in data)]
    training = {cost: [json.loads(x) for x in (folder / cost / "train.jsonl").read_text().splitlines()]
                for cost in COSTS}
    config = json.loads((folder / "unit" / "config.json").read_text())
    elapsed = training["degree"][-1]["seconds"]
    params = config["parameters"]
    text = ["# MultiDismantler 精简版实测", "",
            f"使用 {config['gpu']}。单个决策模型有 **{params:,}** 个可训练参数，"
            f"相对 64 维原版的 31,205 个减少 **{100*(1-params/31205):.2f}%**。"
            f"两种成本合计训练 **{elapsed/60:.2f} 分钟**。", ""]
    gpu = folder / "gpu.csv"
    if gpu.exists():
        with gpu.open() as f:
            rows = list(csv.reader(f))[1:]
        samples = torch.tensor([[float(x) for x in r[1:]] for r in rows], device="cuda")
        util = samples[:, 0]
        text += [f"训练进程存续期间每 3 秒记录一次整卡状态。共 {len(rows)} 次采样，"
                 f"GPU 利用率均值 {util.mean().item():.1f}%，中位数 {util.median().item():.0f}%，"
                 f"整卡峰值显存 {samples[:, 2].max().item():.0f} MiB。"
                 "采样包含启动和同时运行的核验任务，利用率表示采样窗口内 GPU 忙碌时间占比。", ""]
    text += ["|成本|实际更新|训练回合|入池转移|选中步数|验证 AUDC|训练峰值显存 MiB|",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for cost, title in COSTS.items():
        last = training[cost][-1]
        best = min(training[cost], key=lambda x: x["val_audc"])
        text += [f"|{title}|{last['update']:,}|{last['episodes']:,}|{last['transitions']:,}|"
                 f"{best['update']:,}|{best['val_audc']:.6f}|{last['peak_MiB']}|"]
    text += ["", f"每种成本各用固定的 {config['validation']} 张验证图按平均 AUDC 最小选模。"
             "测试使用作者发布的合成网络和真实网络。测试图未用于梯度更新或选模。"
             "表中 AUDC 和 C* 均越低越好。", "", "## 合成网络", "",
             "每个配置各 20 张图，共 3 类 × 6 个规模 × 20 张图。各图等权。"
             "度成本主列按作者代码的初始度计价。最后两列用论文的去重边成本重新评价同一移除顺序。", "",
             "|成本|方法|AUDC|C*|去重边 AUDC|去重边 C*|", "|---|---|---:|---:|---:|---:|"]
    comparisons = []
    with (folder / "comparison.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "nodes", "cost", "policy", "graphs", *COLUMNS, "inference_seconds"])
        for cost, title in COSTS.items():
            summaries = {}
            for method in methods:
                groups = []
                for name, n in [(family, n) for family in FAMILIES for n in SIZES] + [
                        (name, params[1]) for name, params in REAL.items()]:
                    k = (cost, method, name, n)
                    writer.writerow([name, n, cost, method, len(data[k]), *data[k].mean(0).tolist(), timings[k]])
                    if name in FAMILIES:
                        groups.append(data[k])
                summaries[method] = torch.stack(groups)
                avg = summaries[method].mean((0, 1)).tolist()
                text += [f"|{title}|{METHODS[method]}|" + "|".join(f"{x:.5f}" for x in avg) + "|"]
            for alt in methods[1:]:
                delta, low, high = compare(summaries["compact"], summaries[alt])
                comparisons.append(f"- {title}相对{METHODS[alt]}的 AUDC 变化为 {delta:+.2f}%，"
                                   f"95% 区间 [{low:+.2f}%, {high:+.2f}%]。")
    text += ["", *comparisons, "", "负值代表精简版 AUDC 较低。区间在各配置内对图做 4,000 次配对自助抽样，"
             "只反映这些测试图的抽样变化。每种成本只训练了一个随机种子，未估计重新训练的波动。"]
    if "reference" in methods:
        a, r = [torch.stack([data["degree", method, g, n] for g in FAMILIES for n in SIZES])
                for method in ("compact", "reference")]
        delta, low, high = compare(a[..., 1:2], r[..., 1:2])
        fao = [data["unit", m, "FAO", 214][0, 0].item() for m in ("compact", "reference")]
        text += ["", "## 精简模型的局限", "",
                 f"合成网络上，度成本 C* 相对作者权重变化 {delta:+.2f}%，"
                 f"配对 95% 区间 [{low:+.2f}%, {high:+.2f}%]。"
                 "C* 衡量首次达到拆解阈值的成本，和训练直接优化的面积指标有区别。",
                 "", f"真实网络中，单位成本下 FAO 的精简版 AUDC 为 {fao[0]:.5f}，"
                 f"作者权重为 {fao[1]:.5f}。精简模型在部分网络上存在明显性能损失。"
                 "输入特征、回放采样和训练批量也有调整，无法将全部差异归因于参数量。"]
    for cost, title in COSTS.items():
        text += ["", f"## 真实网络 · {title}", "", "每格依次为 AUDC / C*。", "",
                 "|网络|节点数|" + "|".join(METHODS[m] for m in methods) + "|",
                 "|---|---:|" + "---:|"*len(methods)]
        for name, (_, n, _) in REAL.items():
            vals = [data[cost, method, name, n][0].tolist() for method in methods]
            text += [f"|{name}|{n:,}|" + "|".join(f"{a:.5f} / {b:.5f}" for a,b,_,_ in vals) + "|"]
    text += ["", "## 训练和拆解曲线", "", "![验证 AUDC 与真实网络 LMCC 曲线](curves.png)", "",
             "逐组均值和推理耗时见 [comparison.csv](comparison.csv)。"
             "各评估目录下的 NPZ 文件保留逐图动作、LMCC、两种计价轨迹与最终指标。"]
    plots(folder, training, paths, methods)
    (folder / "REPORT.md").write_text("\n".join(text)+"\n")
    print("\n".join(comparisons))


if __name__ == "__main__":
    main()
