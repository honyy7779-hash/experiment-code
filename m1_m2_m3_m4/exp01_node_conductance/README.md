# 联合实验 01 · 节点电导 Actor 与 E 组非对称 PPO

[实验结果](REPORT.md) · [编码器设计](../../m2/exp01_node_conductance/README.md) · [训练曲线](runs/main/comparison.png) · [配对比较](runs/main/paired.csv) · [输入敏感性](runs/main/sensitivity.csv) · [数值核验](runs/main/verify.log)

## 实验设计

本轮将[上一轮 E 组](../../m1_m3_m4/exp03_critic_def/REPORT.md)作为对照。原版 MultiDismantler、原 E 组权重及图库均保留。训练前为原节点特征增加独立的电导列，训练后用原 E 组同一套图库与指标比较。

- 模块一保持加权 RGG 控制层、ER 或 BA 数据层及设备级联规则。每一步移除之后同步剥离在任一层孤立的设备，直到稳定。
- 模块二保留原有归一化度数和存活标记，追加每层每节点的有效电导行和，按本图本层当前最大行和归一化。计算只依赖动作前的有效电导，不做候选动作试删。消息传递仍使用二值邻接。PPO 采样时缓存两层的节点输入，所有更新轮次复用同一份缓存。
- 模块三沿用 E 组的非对称 PPO。Critic 仍接收 32 维全局表示、四项公开状态和动作前的 $F_t,D_t,P_t$，共 39 维。价值头保留 1,313 个参数。Actor 不直接读入三个全局特权量。两者共享编码器，故新增节点输入也会间接影响 Critic 的全局表示。对照固定的是价值头结构与训练设置，权重随训练更新。
- 模块四保持[纯总电导方案](../../m1_m3_m4/exp02_total_conductance_ppo/README.md)。单位成本，奖励 $r_t=-F_{t+1}/N_0$，直至 $F=0$。$N_0$ 是初始稳定设备数，负累计回报为 RCF，越低越好。没有结构奖励、结构选模或结构终止阈值。

## 训练和验证

[训练脚本](train_node.py)对种子 2026、2027、2028 各从头训练 2,500 次更新，共用原 20,000 张训练图和 512 张验证图。沿用 E 组同种子的全部原参数初始值和 PPO 超参数。按更新次数匹配，回合长度可能导致采样数略有差异。在第 250、500、1,000、1,500、2,000、2,500 步验证，保存验证集平均 RCF 最低的 best 与最后一步 last。

[评估脚本](benchmark_node.py)核对旧档哈希后复用 E 组逐图分数，新模型贪心测试相同的 1,600 张图。ER、BA 各 800 张，每族 30、40、50 节点各 200 张，100、200 节点各 100 张。冻结新模型后额外在完整测试轨迹上把电导列置零（disabled），真实边权和奖励保持不变。另在验证集只改 Actor 输入，比较正常值、全零值和按控制层单位边权重算的节点电导对首步的影响。置零结果反映已训练模型的输入依赖程度，判断训练收益应使用独立训练的 E 组对照。

[统计脚本](analyze_node.py)先在同图上平均三个种子的成绩，再按图等权计算均值。降幅等于 $100(1-\mathrm{RCF}_{新}/\mathrm{RCF}_{对照})$，正数为改善。按图族和规模在 10 层内做 4,000 次配对重抽，区间只衡量测试图波动。

## 复现

在本目录及原 CUDA 环境执行。完整复现使用新目录保存结果。

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1
out="runs/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out"
python -B test_node.py | tee "$out/smoke.log"
python -B train_node.py --out "$out" | tee "$out/train.log"
python -B benchmark_node.py "$out" | tee "$out/benchmark.log"
python -B analyze_node.py "$out" | tee "$out/summary.log"
python -B verify_node.py "$out" | tee "$out/verify.log"
python -B infer_node.py "$out/node/2026/best.pt"
```

单独运行 `python -B infer_node.py` 可在前 8 张验证图上使用已归档的 2026 模型。运行 `OPENBLAS_NUM_THREADS=1 python -B verify_node.py` 可重查[哈希](runs/main/sha256.json)、输入、回放和验证分数。样例采用 2026 仅为演示加载方法，实验结论使用全部种子。
