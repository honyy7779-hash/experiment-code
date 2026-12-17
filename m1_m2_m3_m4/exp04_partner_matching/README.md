# 联合实验 04 · 共同通信对象与双层功能匹配

[模块二设计与公式](../../m2/exp04_partner_matching/README.md) · [架构原图](runs/mermaid-diagram%20%283%29.png) · [报告](REPORT.md) · [训练记录](runs/main/training.csv) · [逐图结果](runs/main/scores.csv) · [配对结果](runs/main/paired.csv) · [核验日志](runs/main/verify.log)

## 固定的训练条件

仅修改模块二。模块一使用加权 RGG 控制层、单位权 ER 或 BA 数据层和双层同步剥离失效规则。[策略](partner_policy.py)复用[标准 PPO](../../m3/exp01_ppo/ppo.py)与[纯总电导环境](../../m1_m3_m4/exp02_total_conductance_ppo/functional.py)。Critic 输入仍是原 32 维虚拟节点均值与 4 维公开状态，共 1,217 个参数，没有额外的电导或失配输入。按各层初始稳定图的正电导均值固定归一化后，逐对取调和平均再汇总。每步奖励为动作后总功能保持率的负值除以初始稳定节点数，保持率为零时终止。RCF 等于累计奖励的相反数，越低越好。

| 组别 | 模块二输入 | 启用的 Actor 参数 |
|---|---|---:|
| local | 直接边、二跳增量、中继份额 | 10,005 |
| full | Local 加全局残差和单层可达范围 | 11,061 |
| reach | Local 加三种共同可达比例 | 10,101 |
| structure | reach 加四种一二跳重叠率 | 10,229 |
| sample | structure 加最多 8 个对齐的共同对象 | 10,689 |
| shuffle | 同 sample，仅在关系分支错配数据层对象 | 10,689 |
| all | 同 sample，使用全部共同对象 | 10,689 |

前两组读取[实验 02 的已归档记录](../exp02_multiscale_paths/runs/main/)，保留对应历史检查点和分数。其余五组独立训练。除 full 外，沿用的路径矩阵中有 1,056 个未启用的权重，配置文件记录包含它们的总参数量。采样、错配、全量三组参数一一对应。

- [训练](train_partner.py)使用相同的 20,000 张训练图、512 张验证图和种子 2026、2027、2028，每次采 500 个完整回合。每批 768 条转移，最多 4 轮，每次训练更新 2,500 步。学习率 0.0003，折扣 1，GAE 系数 0.95，裁剪 0.2，价值损失系数 0.5，熵系数 0.01，梯度上限 0.5。沿用 0.001 的二值图重构损失。没有增加辅助标签。
- 在更新 250、500、1,000、1,500、2,000、2,500 步时验证，按验证 RCF 最低选 best，同时保存 last。训练和训练内验证开启 TF32。[贪心测试](benchmark_partner.py)关闭 TF32，固定每批采样种子 17041。ER 和 BA 各含 30、40、50 节点图各 200 张，100、200 节点图各 100 张，共 1,600 张。训练种子相同不代表各组动作轨迹相同。
- [统计](analyze_partner.py)先对同图三个训练种子的 RCF 取均值，再按图等权汇总。降幅为 100 × (1 − 新组均值 / 对照均值)，正值有利。分图族和规模共十层，在层内按图 ID 配对重采样 4,000 次，取 2.5% 和 97.5% 分位点。区间只包含给定模型与评价采样下的图波动，不能代替多次训练。多组对照仅作探索，未做多重比较校正。
- [固定权重干预](probe_partner.py)对三种关系模型各自的 best 做交叉推理，在验证集上分别使用对齐采样、错配采样和全量。另用 17042、17043 检查采样波动。训练和推理方式不同的组合只用于解释，未重新选模。
- [数学诊断](diagnose_partner.py)使用 512 张验证图，初态和随机同时移除初始稳定节点数的四分之一（向下取整）后分别统计，失效后先级联到稳定。每图一个失效样本，随机种子 38091。对当前存活的其他节点或仅共同可达对象组成的集合 S，随机置换数据层对象的功能期望精确等于所有 j、k 属于 S 的 H(x_j,y_k) 之和除以 |S|。空集取零。偏差统计只用 B 大于零的节点，按节点等权取 |期望/B − 1| 的中位数和第 90 百分位数。诊断允许随机置换保留原配对，与训练错配的无固定点循环不同。
- [计时](cost_partner.py)单线程 CPU、单图、关闭梯度，每个规模取 ER 和 BA 各前 10 张图的初态。固定结构，随机初始化模型，预热一次后每图计时五次，先取图内中位数，再取 20 图中位数。排除载入、初始尺度与支路索引的一次性开销，独立推理包括当步电导求解。计时仅代表本机测量。

## 复现与核验

在本目录使用已有 PyTorch CUDA 环境。为防止覆盖，复现时写入新目录。

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
out="runs/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out"
python -m pytest -p no:cacheprovider -qs test_partner.py | tee "$out/tests.log"
python diagnose_partner.py "$out"
python train_partner.py --out "$out" --groups reach structure | tee "$out/structural.log"
python train_partner.py --out "$out" --groups sample all shuffle | tee "$out/relations.log"
python benchmark_partner.py "$out" | tee "$out/benchmark.log"
python analyze_partner.py "$out" | tee "$out/analysis.log"
python probe_partner.py "$out" | tee "$out/probe.log"
python ring_partner.py "$out"
python cost_partner.py "$out"
python verify_partner.py "$out" | tee "$out/verify.log"
python infer_partner.py "$out/sample/2026/best.pt"
```

[独立推理](infer_partner.py)可在 CPU 上运行。一个 Predictor 实例对应一批完整回合，从初始稳定图和控制层权重构造，之后逐步输入当前稳定图和四个公开字段，先由外部环境判断是否终止。批内没有合法动作的图返回 −1。调用示例为 `python -B infer_partner.py`。采样对批次、设备和调用次序敏感，部署时应固定这些条件。

[测试](test_partner.py)检查反例、重编号、掩码、采样覆盖和错配、初始权重、策略概率回放、GAE 与独立电路奖励。[核验](verify_partner.py)复算新检查点的验证结果，核查共享参数、独立推理、历史归档、逐图匹配和统计，生成或比对 [SHA-256 清单](runs/main/sha256.json)。
