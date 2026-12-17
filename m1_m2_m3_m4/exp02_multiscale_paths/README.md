# 标准 PPO 下的多尺度加权路径编码

[模块二公式与参考文献](../../m2/exp02_multiscale_paths/README.md) · [实验报告](REPORT.md) · [验证与选模](runs/main/training.csv) · [逐图测试](runs/main/scores.csv) · [配对区间](runs/main/paired.csv) · [数值核验](runs/main/verify.log)

## 控制变量

仅替换模块二。沿用[模块一通信图库](../../m1_m4/exp01_factorial/prepare.py)的加权 RGG 控制层、单位权 ER 或 BA 数据层与双层孤立节点同步剥离规则。沿用[模块四纯总电导](../../m1_m3_m4/exp02_total_conductance_ppo/README.md)，各层用初始正电导均值固定归一化，再用调和平均融合对应节点对。动作后级联稳定的总电导保持率为 $F_{t+1}$，初始稳定设备数为 $N_0$。按 $r_t=-F_{t+1}/N_0$ 训练，$F=0$ 终止，最小化 $\mathrm{RCF}=\sum_t F_{t+1}/N_0$。没有混合奖励或结构选模。

[策略封装](path_policy.py)继承[标准 PPO 的 ActorCritic](../../m3/exp01_ppo/ppo.py)，直接调用原 PPO 和 GAE。共享图表示经虚拟节点池化得到 32 维状态，与移除比例、两层主动覆盖边比例、原始规模倒数平方拼接，Critic 输入固定为 36 维，价值头共 1,217 个参数。无额外功能信号输入。完整模型从各层公开加权图提取路径特征，训练环境为节省计算量，复用奖励求解器的动作前逐层电导矩阵。

| 组别 | 启用的新增输入 | 来源 |
|---|---|---|
| standard | 无，原始二值邻居聚合 | [已归档标准 PPO](../../m1_m3_m4/exp02_total_conductance_ppo/runs/main/standard/) |
| direct | 直接边电导 $W$ | [本轮训练](runs/main/direct/) |
| local | $W$、二跳增量 $T$、中继份额 $q$ | [本轮训练](runs/main/local/) |
| full | local 的全部输入、全局增量 $G$ 和可达范围 $p$ | [本轮训练](runs/main/full/) |

原 Actor 为 7,925 个参数。新模型统一容纳 11,061 个参数，各组将未启用的输入块置零，这些列不产生梯度。各组初始公共权重相同。**可用参数量也随分支变化**，实验能比较整组方案，无法把收益完全分解到单个特征或排除容量影响。

## 训练与统计

- [训练脚本](train_paths.py)使用种子 2026、2027、2028，每个种子从头更新 2,500 次。复用 20,000 张训练图和 512 张验证图，节点数 30 至 50。每次采 500 个完整回合，每批 768 条转移，最多 4 轮。相同更新预算下实际回合数可不同。
- 学习率 0.0003，折扣 1，GAE 系数 0.95，PPO 裁剪 0.2，价值损失权重 0.5，策略熵系数 0.01，梯度范数上限 0.5。保留系数 0.001 的二值图重构损失，只参与训练。[配置样例](runs/main/full/2026/config.json)
- 在更新 250、500、1,000、1,500、2,000、2,500 次时验证，保存平均 RCF 最低的 best 和最后一步 last。[贪心测试](benchmark_paths.py)先核验原归档的 62 项哈希，仅读取 standard 的逐图分数。各组共用 1,600 张测试图，ER 和 BA 在 30、40、50 节点各 200 张，在 100、200 节点各 100 张。
- [统计脚本](analyze_paths.py)按测试图 ID 配对，先对同图的三个种子平均，再对图等权平均。降幅定义为 $100(1-\mathrm{RCF}_{新}/\mathrm{RCF}_{对照})$，正值有利。按图族与规模分成十层，在层内配对重采样 4,000 次。区间仅覆盖给定模型下的测试图波动，种子结果单列。
- [结构诊断](diagnose_paths.py)检查初始状态的电导分解及同度节点差异。[输入干预](runs/main/sensitivity.csv)仅在验证图首步对冻结 full 模型置零对应输入或按控制层单位边权重算嵌入，拓扑不变。独立重训和冻结干预分别衡量方案表现和模型依赖程度。

## 复现

在本目录使用原项目的 PyTorch CUDA 环境。默认运行目录包含归档结果。下列命令为复现创建新目录，避免覆盖。

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1
out="runs/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out"
python -B test_paths.py | tee "$out/test.log"
python -B diagnose_paths.py "$out" | tee "$out/structure.log"
python -B train_paths.py --out "$out" --groups full | tee "$out/train_full.log"
python -B train_paths.py --out "$out" --groups local direct | tee "$out/train_ablation.log"
python -B benchmark_paths.py "$out" | tee "$out/benchmark.log"
python -B analyze_paths.py "$out" | tee "$out/summary.log"
python -B verify_paths.py "$out" | tee "$out/verify.log"
python -B infer_paths.py "$out/full/2026/best.pt"
```

使用已有权重可运行 `python -B infer_paths.py`。若只做数值回放，运行 `OPENBLAS_NUM_THREADS=1 python -B verify_paths.py --replay-only`。完整验证另检查公共初始参数、18 份检查点、验证 RCF、启用通道和[归档清单](runs/main/sha256.json)。训练与归档核验需要 CUDA。独立推理示例默认在 CPU 运行。
