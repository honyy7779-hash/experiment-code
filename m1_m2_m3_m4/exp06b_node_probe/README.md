# 第一阶段补测｜节点级交互的方向与强度

[报告](REPORT.md) · [验证干预](probe.py) · [开发图复核](dev.py) · [实验 06](../exp06_node_attention/README.md)

仅加载实验 06 的 best 检查点。所有干预均保留虚拟节点、两层图、动作评分与原环境，关闭 TF32。先在已有 512 张验证图上逐组检查，后对方向系数 (0.25, 0.75) 在已有开发图复核。两档预算取自相同的三个种子。调用原实验环境，在本目录复现到新目录。

```bash
set -eo pipefail
out="runs/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out"
python -B probe.py "$out" | tee "$out/summary.log"
python -B dev.py "$out" | tee "$out/development.log"
python -B analyze.py "$out" | tee "$out/analysis.log"
```

验证脚本对每个原始检查点比较原实现和干预类中未改变门值的完整轨迹，RCF 容差为 1e-8。开发图依据实验 06 的逐图编号匹配基线。验证集的 N3、N4 仅修改第一、二轮的真实节点跨层项系数，末轮保留学习值。N0 的固定系数按接收方依次为控制层、数据层。冻结干预不能代替训练对照。
