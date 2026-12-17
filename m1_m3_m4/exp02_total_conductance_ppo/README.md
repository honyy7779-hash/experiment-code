# 模块一、三、四联合实验 02 · 纯总电导目标下的功能电导引导非对称 PPO

[实验报告](REPORT.md) · [逐图 RCF](runs/main/scores.csv) · [配对比较](runs/main/paired.csv) · [训练曲线](runs/main/comparison.png) · [核验日志](runs/main/verify.log)

## 模块四如何计算总电导

[环境实现](functional.py)调用[逐层有效电导求解器](../../m1_m4/exp01_factorial/electric.py)。对每层，用初始状态下所有正有效电导的均值作固定尺度，得到控制层和数据层的归一化节点对电导 $x_{ij}(t),y_{ij}(t)$。将两层按调和平均融合，对无序节点对求和，最后用初始总量归一化。

$$
G_t=\sum_{i<j}\frac{2x_{ij}(t)y_{ij}(t)}{x_{ij}(t)+y_{ij}(t)},\qquad F_t=G_t/G_0.
$$

端点失效或任一层不可达时，该对贡献为零。初始电导较大的节点对占比更高。两层可经不同的中继节点通信。

每次主动移除一个设备，待级联稳定后计算奖励。$N_0$ 是初始级联稳定后的设备数，全程保持不变。折扣为 1，训练回报取负即为测试指标 RCF，越低越好。

$$
r_t=-\frac{F_{t+1}}{N_0},\qquad
\mathrm{RCF}=\frac{1}{N_0}\sum_{t=0}^{T-1}F_{t+1},\qquad
T=\min\{t:F_t=0\}.
$$

训练、验证、测试都只使用这一功能目标。验证集平均 RCF 最低的检查点为 best，同时保留最后一步 last。运行时没有最大互连分量（LMCC）、结构面积、AUDC 或联合分数。上一轮的[混合奖励实验](../exp01_conductance_ppo/REPORT.md)仅作历史对照。

## 其余模块与对照

- 模块一复用[固定通信图库](../../m1_m4/exp01_factorial/prepare.py)。控制层为平均度约 6 的 RGG，边电导为 $e^{-d^2/R^2}$。数据层为 ER 或 BA，边电导为 1。每轮同步剥离在任一层中孤立的设备，重复直到稳定。保留原图顺序与样本筛选结果。
- 模块二保留 [MultiDismantler 编码器](../../MultiDismantler/md/model.py)和动作掩码。Actor 使用二值邻接及原有四维状态，保持 7,925 个参数。两组都沿用编码器的辅助重构损失，系数为 0.001，单独参与梯度更新，不计入奖励或选模分数。
- 模块三比较[标准 PPO](../../m3/exp01_ppo/ppo.py)与[非对称 PPO](../../m3/exp02_conductance_iaac/asymmetric.py)。两组 Critic 都接收 32 维全局表示和四维状态，非对称组额外接收动作前的 $F_t$，输入维数从 36 增至 37。Actor 不直接读取 $F_t$，推理时只加载 Actor。
- [训练脚本](train.py)按种子 2026、2027、2028 配对初始化。每组每种子训练 2,500 次更新，训练池 20,000 张，验证集 512 张，规模均为 30 至 50。每批采集 500 个完整回合，按 768 条转移分批更新，最多 4 轮。验证步数为 250、500、1,000、1,500、2,000、2,500。详见[配置](runs/main/asymmetric/2026/config.json)。
- [测试脚本](benchmark.py)在同一批 1,600 张图上按最大动作分数决策。ER 和 BA 各 800 张，每类的 30、40、50 节点各 200 张，100、200 节点各 100 张。另加载旧混合奖励非对称 PPO（mixed）、模块三单独训练的非对称 PPO（transfer）及原版 DQN（original），全部重新计算 RCF。历史模型沿用其各自的检查点。
- [统计脚本](summary.py)先对同一图的训练种子求均值，再按图等权汇总。按图族和规模在 10 个分层内做 4,000 次配对自助抽样。区间反映固定模型下的测试图波动。

## 复现

在本目录使用原 CUDA 环境与归档图库。以下命令使用新输出目录。

```bash
set -eo pipefail
out="runs/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out"
python -B train.py --out "$out" | tee "$out/train.log"
python -B benchmark.py "$out" | tee "$out/benchmark.log"
OPENBLAS_NUM_THREADS=1 python -B summary.py "$out" | tee "$out/summary.log"
OPENBLAS_NUM_THREADS=1 python -B verify.py "$out" | tee "$out/verify.log"
```

仅复核归档结果可运行 `OPENBLAS_NUM_THREADS=1 python -B verify.py`。加 `--replay-only` 可单独核对手算样例、CPU 逐步回放、Actor 输入隔离和 GAE。[哈希清单](runs/main/sha256.json)记录源码、图集、权重和逐图结果。
