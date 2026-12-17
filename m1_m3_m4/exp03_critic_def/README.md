# 模块三 Critic 功能特征消融 · D、E、F 组

[结论与对照](REPORT.md) · [策略图表](runs/main/comparison.png) · [各组 RCF](runs/main/means.csv) · [配对差异](runs/main/paired.csv) · [固定策略预测](runs/main/probe/prediction.csv) · [核验日志](runs/main/verify.log)

本轮在[纯总电导 PPO](../exp02_total_conductance_ppo/README.md)上验证 D、E、F。两项实验分别衡量贪心策略的拆解效果和固定策略下的价值预测误差。主比较为 D、E、F 各自相对 B 的测试 RCF 降幅。另列相对于标准 PPO 的差异和逐项增加输入的结果。

## 组别

| 组 | Critic 额外输入 | 总输入维数 | Critic 参数 | 策略模型来源 |
|---|---|---:|---:|---|
| A | 无 | 36 | 1,217 | 上轮标准 PPO |
| B | $F_t$ | 37 | 1,249 | 上轮非对称 PPO |
| D | $F_t,D_t$ | 38 | 1,281 | 本轮从头训练 |
| E | $F_t,D_t,P_t$ | 39 | 1,313 | 本轮从头训练 |
| F | $F_t,D_t,P_t,\overline C_t^C,\overline C_t^D$ | 41 | 1,377 | 本轮从头训练 |

所有组共享原版 7,925 参数 Actor 架构。Critic 以两个虚拟节点的平均表示和原四项状态为基础输入。新增列初始权重为零，同一种子的初始策略和初始价值一致。新增量只送入训练时的价值头，价值损失可以通过共享编码器影响策略。部署和测试均只加载 Actor。F 为实验组名，$F_t$ 为一个状态量。未训练 C 组，因此 E 对 D 只衡量已有失配信息时增加 $P_t$ 的作用。

## 功能特征与奖励

[特征实现](features.py)复用[通信环境](../exp02_total_conductance_ppo/functional.py)对动作前两层有效电导的求解。控制层为加权 RGG，数据层为 ER 或 BA。每次移除后同时剥离在任一层中孤立的节点直至稳定。分层求解电导，允许两层的中继和连通分量不同。

下式对原始 $N$ 个设备的无序节点对求和。$M=N(N-1)/2$，$N$ 不含填充位置。失效或不可达的节点对在对应层电导为零。$x,y$ 为两层的节点对电导分别除以该层初始正电导均值，分母为零的项按零处理。

$$
G_t=\sum_{i<j}\frac{2x_{ij}y_{ij}}{x_{ij}+y_{ij}},\qquad
F_t=G_t/G_0,\qquad
D_t=\frac{\sum_{i<j}|x_{ij}-y_{ij}|}{\sum_{i<j}(x_{ij}+y_{ij})}.
$$

$$
P_t=\frac{1}{M}\sum_{i<j}\mathbf 1\{x_{ij}>0,\ y_{ij}>0\},\qquad
\overline C_t^\ell=\frac{1}{M}\sum_{i<j}C^\ell_{ij}(t),\quad \ell\in\{C,D\}.
$$

层平均电导使用原始有效电导。$N_0$ 为初始级联稳定后的设备数。奖励、终止与选模继承模块四的纯总电导方案。每次主动移除一个设备，单位成本，折扣为 1。

$$
r_t=-F_{t+1}/N_0,\qquad T=\min\{t:F_t=0\},\qquad
\mathrm{RCF}=\sum_{t=0}^{T-1} F_{t+1}/N_0.
$$

RCF 越低越好。$D_t$、$P_t$ 和两层平均电导均不进入奖励。无结构评分项。保留两组基线原有的图重构辅助损失。

## PPO 比较

- [训练脚本](train_def.py)复用原编码器、PPO、GAE 和超参数。种子 2026、2027、2028。训练池 20,000 张，验证 512 张，30 至 50 个节点。每批 500 回合，批大小 768，最多 4 轮，每次运行 2,500 次更新。按更新次数匹配预算，回合长度不同会导致实际采样数略有差异。详见[配置](runs/main/F/2026/config.json)与[训练汇总](runs/main/training.csv)。
- 在 250、500、1,000、1,500、2,000、2,500 步验证，每个模型独立选验证 RCF 最低的检查点（best），并保留第 2,500 步（last）。[评估脚本](score_def.py)校验上一轮哈希后读取 A、B 的归档逐图结果，D、E、F 调用同一个评估函数重新测试。best 和 last 对应同一步时复用结果。
- [逐图分数](runs/main/scores.csv)覆盖同一批 1,600 张图，ER、BA 各 800 张。每种图族 30、40、50 节点各 200 张，100、200 节点各 100 张。共 5 组 × 3 种子 × 2 种选模记录。
- [统计脚本](analyze_def.py)计算降幅 $100(1-\bar R_{\rm test}/\bar R_{\rm control})$，正数为改善。先对每图的三种子求均值，再按图等权汇总。在 10 个图族与规模组合内进行 4,000 次配对自助抽样，给出逐项 95% 区间。区间反映固定模型下的测试图波动，不能替代重新训练的波动，也未对多个策略比较做联合校正。另报告逐种子变化、改善种子数和每次去掉一个种子后的降幅范围。

## 固定策略价值预测

[预测脚本](probe_def.py)冻结三份 A 组最佳策略和编码器，按策略概率采样完整轨迹，目标为从当前动作起的真实剩余奖励和。独立生成 4,096 张训练图、1,024 张验证图和 2,048 张测试图，ER、BA 各半，节点数 30 至 50。[样本清单](runs/main/probe/graphs.jsonl)记录图和权重哈希，已排除与 PPO 图库重复的样本。

对同一策略和轨迹，五个单隐层 32 单元 Tanh 价值头从相同输出开始训练，共用批次顺序。输入和目标按训练集标准化。Adam 学习率 0.003，批大小 1,024。在同一段拟合过程的前 60 轮和全部 180 轮中分别选验证误差最低的模型。各回合先对有效步求平均平方误差，同图再平均三个策略的误差。每个拟合预算对六项单侧配对 t 检验作 Holm 校正。两种预算是训练时长敏感性检查，共用轨迹。

## 复现

在本目录及原 CUDA 环境运行。为保留已有结果，复现时使用新目录。

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1
out="runs/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out"
python -B smoke_def.py | tee "$out/smoke.log"
python -B train_def.py --out "$out" | tee "$out/train.log"
python -B probe_def.py "$out/probe" | tee "$out/probe.log"
python -B score_def.py "$out" | tee "$out/benchmark.log"
python -B analyze_def.py "$out" | tee "$out/summary.log"
python -B verify_def.py "$out" | tee "$out/verify.log"
```

单独复核已有结果可执行 `OPENBLAS_NUM_THREADS=1 python -B verify_def.py`。加 `--replay-only` 可仅检查特征、策略隔离和奖励。运行记录中的部分训练与固定策略预测共用 GPU，耗时不宜直接比较。[哈希清单](runs/main/sha256.json)涵盖本轮脚本、模型、图库清单、预测与策略结果，并关联上一轮归档。
