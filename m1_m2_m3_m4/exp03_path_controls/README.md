# 联合实验 03 · 分离二跳消息、中继份额、模型容量和真实边权

[报告](REPORT.md) · [分组与参数计算](../../m2/exp03_path_controls/README.md) · [逐图结果](runs/main/scores.csv) · [组间配对](runs/main/paired.csv) · [二因素分析](runs/main/factorial.csv) · [运行核验](runs/main/verify.log)

本轮按另一个终端的前两项建议进行四组新训练，保留原模块和原始实验。延长训练未纳入本轮。字母只表示本轮编码方案。所有组均为[标准 PPO](../../m3/exp01_ppo/ppo.py)，使用[纯总电导目标](../../m1_m3_m4/exp02_total_conductance_ppo/README.md)。

| 问题 | 要比较的组 | 变量 |
|---|---|---|
| 二跳传播的贡献 | C 对 B，E 对 D | 无、有中继输入时分别加入 T |
| 中继份额的贡献 | D 对 B，E 对 C | 无、有二跳传播时分别加入 q |
| 单纯增加容量能否达到 Local 水平 | G 对 A，E 对 G | 给原拓扑聚合加可学习映射，与 Local 的启用参数精确配平 |
| 真实边权对 Local 的贡献 | E 对 H | 同一架构，H 从单位权图重算 W、T、q |
| 显式无权路径结构的贡献 | H 对 G | 输入都来自二值拓扑，使用不同的表示方式，启用参数相同 |

## 数据与训练

- A、B、E、F 分别复用 [Standard、Direct、Local、Full](../exp02_multiscale_paths/REPORT.md)。核验两份历史清单后导入原逐图得分。A 来自早期 RTX 3080 Ti 运行，其余七组使用 RTX 3090。所有组均使用相同的[通信图库](../../m1_m4/exp01_factorial/prepare.py)，没有重新抽取测试集。
- C、D、G、H 从头独立训练。种子 2026、2027、2028，训练图 20,000 张，验证图 512 张，节点数 30 至 50。每种子 2,500 次更新，500 个完整回合一批采样，每个小批 768 条有效转移，最多 4 轮。训练预算按更新次数匹配，实际回合数与转移数见[训练表](runs/main/training.csv)。
- 训练超参数与前轮相同。学习率 0.0003，折扣 1，GAE 系数 0.95，PPO clip 0.2，价值损失权重 0.5，熵系数 0.01，梯度范数上限 0.5，原图重构系数 0.001。价值头的输入为共享图表示 32 维及公开状态 4 维，没有额外功能信号。
- 在更新 250、500、1,000、1,500、2,000、2,500 次时验证。best 取验证集平均 RCF 最低的模型，last 固定取第 2,500 步。原始物理边权用于每步级联稳定后的总电导保持率，奖励为其负值除以初始稳定节点数，直到保持率归零。H 的单位权只用于动作前编码。
- 1,600 张测试图采用贪心动作。每个数据层图族 ER、BA 在 30、40、50 节点各 200 张，100、200 节点各 100 张。全体按图等权，图内先对三个训练种子平均。best 与 last 若为同一更新，则只算一次并在两种口径下分别记录。

## 统计定义

[配对表](runs/main/paired.csv)中的降幅为 100 × (1 − 新组平均 RCF / 参照组平均 RCF)，正值代表改善。以相同的图 ID 和种子对齐，固定训练模型，在 10 个图族与规模组合内对图配对重抽 4,000 次。报告 2.5% 和 97.5% 分位数。种子列另列各次训练的变化。区间不包含重训练波动，分组和多项比较未做多重校正。

[二因素表](runs/main/factorial.csv)使用原始 RCF 差以保持可加性。设 B、C、D、E 分别为对应模型的平均 RCF。

| 项 | 计算 | 含义 |
|---|---|---|
| T_average | [(B−C)+(D−E)] / 2 | 两种加入顺序下 T 的平均边际降幅 |
| q_average | [(B−D)+(C−E)] / 2 | 两种加入顺序下 q 的平均边际降幅 |
| interaction | (D−E)−(B−C) | 有 q 时 T 的收益减去无 q 时 T 的收益 |
| total | B−E | 两项平均边际降幅之和 |

交互项为正表示两者联用的降幅超过两项单独降幅之和。平均边际降幅是对这组固定实验结果的对称拆分，无法单独证明网络内部的因果机制。

## 复现

在本目录使用已归档的图库、历史权重和原 CUDA 环境。脚本默认同时运行四个新增组。以下命令使用独立输出目录。

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1
out="runs/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out"
python -B test_controls.py | tee "$out/test.log"
python -B check_inputs.py "$out" | tee "$out/inputs.log"
python -B train_controls.py --out "$out" | tee "$out/train.log"
python -B benchmark_controls.py "$out" | tee "$out/benchmark.log"
python -B analyze_controls.py "$out" | tee "$out/summary.log"
python -B verify_controls.py "$out" | tee "$out/verify.log"
```

[单元测试和独立回放](test_controls.py)检查编码掩码、同拓扑异权奖励、参数块梯度、初始策略与对数概率。[单位权诊断](check_inputs.py)使用 512 张验证初态。[归档核验](verify_controls.py)检查训练配置、所有新增检查点的权重和验证得分、历史均值、总体配对差异及[哈希](runs/main/sha256.json)。原目录可重复执行核验，无需重复训练。
