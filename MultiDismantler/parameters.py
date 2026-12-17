"""Count parameters by inspecting modules and strictly loading actual trained weights."""
import argparse
from pathlib import Path
import torch
from md.model import MultiDismantler

GROUPS = [
    ("节点特征投影", ["initial"]),
    ("层内图卷积（3 轮共享）", ["neighbor", "local", "combine"]),
    ("层间投影与节点注意力", ["project", "relation"]),
    ("状态与动作外积投影", ["cross"]),
    ("Q 值解码 MLP", ["hidden", "readout"]),
    ("层级注意力", ["layer"]),
]


def counts(model):
    rows = []
    for _, names in GROUPS:
        rows.append(sum(p.numel() for name in names
                        for p in getattr(model, name).parameters() if p.requires_grad))
    assert sum(rows) == sum(p.numel() for p in model.parameters() if p.requires_grad)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", nargs="+", type=Path)
    parser.add_argument("--reference", type=Path, help="path to original author checkpoint")
    args = parser.parse_args()
    full = MultiDismantler(64)
    a = counts(full)
    if args.reference:
        upstream = torch.load(args.reference, weights_only=True, map_location="cpu")
        # The upstream state_dict has two names for the same final weight.
        assert upstream["last_w"].data_ptr() == upstream["h2_weight"].data_ptr()
        assert sum({x.data_ptr(): x.numel() for x in upstream.values()}.values()) == sum(a)
    lines = []
    for file in args.weights:
        state = torch.load(file, weights_only=True, map_location="cpu")
        dim = state["config"]["dim"]
        net = MultiDismantler(dim)
        net.load_state_dict(state["model"], strict=True)
        b = counts(net)
        assert sum(b) == state["config"]["parameters"]
        lines.append(f'- `{file}` 在第 {state["metrics"]["update"]:,} 步保存，'
                     f'实际权重共 {sum(b):,} 个参数，FP32 占 {sum(b)*4:,} 字节。')
    print("# MultiDismantler 参数量核验\n")
    print(f"单个决策网络由 **{sum(a):,}** 个可训练参数减至 **{sum(b):,}** 个，"
          f"减少 **{sum(a)-sum(b):,}** 个（**{100*(1-sum(b)/sum(a)):.2f}%**）。\n")
    print(f"嵌入维度由 64 降至 {dim}，Q 值 MLP 隐藏层由 32 降至 {dim//2}，"
          f"层级注意力隐藏层由 128 降至 {2*dim}。\n")
    print("|模块|原版|精简版|减少量|\n|---|---:|---:|---:|")
    for (label, _), x, y in zip(GROUPS, a, b):
        print(f"|{label}|{x:,}|{y:,}|{x-y:,}|")
    print(f"|合计|{sum(a):,}|{sum(b):,}|{sum(a)-sum(b):,}|\n")
    print("\n".join(lines))
    print("\n按可训练张量的元素总数统计。两种成本各训练一个独立模型。"
          "目标网络仅在训练时复制在线网络，不参与梯度更新。"
          "原版的 last_w 和 h2_weight 指向同一块权重，只计一次。")
    if args.reference:
        print("\n已对照作者第 100,000 步检查点，按共享存储去重后核对了原版参数总数。")


if __name__ == "__main__":
    main()
