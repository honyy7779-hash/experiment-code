# 模块一、三、四联合实验 01 · 通信图上的功能电导引导非对称 PPO

> 本轮采用结构和功能各占 50% 的混合目标，仅作历史对照。当前主实验见[纯总电导非对称 PPO](../exp02_total_conductance_ppo/REPORT.md)。

[结果报告](REPORT.md) · [训练曲线和配对结果](runs/main/comparison.png) · [各组均值](runs/main/means.csv) · [配对差异](runs/main/paired.csv) · [数值核验](runs/main/verify.log)

## 集成范围

- **模块一**复用[通信图归档](../../m1_m4/exp01_factorial/prepare.py)和[设备级联](../../m1/md/devices.cu)。控制层为 RGG，每张图按坐标确定半径，使控制层平均度约 6。边电导为 $e^{-d^2/R^2}$。数据层为 ER 或 BA，边电导为 1。初态和动作后同步剥离任意一层没有邻居的设备，直到稳定。只删除失效端点关联的边，LMCC 分区只作统计。
- **模块二**保留 [MultiDismantler 原始编码器](../../MultiDismantler/md/model.py)，32 维、3 轮聚合、二值邻接。控制层静态权重参与电导计算，未引入模块四探索过的节点电导特征。Actor 仍用原输入和动作掩码。
- **模块三**直接调用[功能电导引导的非对称 PPO](../../m3/exp02_conductance_iaac/asymmetric.py)。Critic 接收原有两个虚拟节点的均值、原四维状态和动作前 $F_t$，共 37 维。主对照使用[标准 PPO](../../m3/exp01_ppo/ppo.py)，Critic 去掉最后一项。两个模型从同一 Actor 和相同初始价值输出开始。训练使用 GAE 和裁剪目标，共享编码器可接受价值梯度。部署时只需载入 Actor。完整实验的奖励、停止条件和指标仍需计算功能。
- **模块四**复用[总电导联合奖励](../../m4/exp03_joint_conductance/run.py)的 Signals、reward 和 evaluate，使用[逐层独立连通分量求解器](../../m1_m4/exp01_factorial/electric.py)。通信图两层的连通分量可能不同，所以不沿用原 GMM 图共享分区的快捷计算。每层的节点对有效电导除以该层初始正电导均值，两层归一化电导按调和平均融合，断连或退出的端点贡献为零。将融合电导总和除以初始总和得到 $F_t$，没有逐对归一化。

## 奖励和评价

采用模块四原有单位成本口径。$N_0$ 为初始级联稳定后的设备数，$L_t$ 为动作前最大互连分量大小。

$$
S_{t+1}=\mathbf 1_{L_t>1}\frac{L_{t+1}}{\max(L_0,1)},\qquad
r_t=-\frac{0.5S_{t+1}+0.5F_{t+1}}{N_0}.
$$

结构项包含首次跨过阈值的动作，之后为零。训练和评价均延续至通信功能归零。Critic 读取动作前状态，奖励用动作和级联结束后的状态。结构面积为 $\sum S_{t+1}/N_0$，功能面积 RCF 为 $\sum F_{t+1}/N_0$，主指标 joint 为两者的算术平均，等于累计奖励取负。旧口径 AUDC 按初始设备总数 $N$ 归一化。四项指标均越低越好。

## 对照与数据

| 组别 | 训练来源 | 比较目的 |
|---|---|---|
| asymmetric | 通信图、联合奖励、Critic 加 $F_t$ | 本次联合方案 |
| standard | 同图、同奖励、标准 PPO | 估计给 Critic 增加 $F_t$ 的收益 |
| transfer | 模块三实验 02 的单位成本非对称 PPO 最佳权重 | 衡量原方案直接迁移到通信图的表现 |
| original | 原始 MultiDismantler 单位成本最佳权重 | 原 DQN 模型的直接迁移参考 |

两个新训练组从头独立训练，使用相同的固定图库和顺序、种子 2026–2028、每次 2,500 次更新。两组使用原 PPO 超参数，详见[配置样例](runs/main/asymmetric/2026/config.json)。训练图 20,000 张循环取用，验证图 512 张，设备数 30 至 50。每批采集 500 个完整回合，打乱后按 768 条一批训练，最多重复 4 轮，每轮略去随机尾批。第 250、500、1,000、1,500、2,000、2,500 步以验证联合面积最低选模，另保存最后一步。

所有模型在同一通信环境、合法动作及停止条件下贪心测试。ER、BA 各 800 张，每类的 30、40、50 节点各 200 张，100、200 节点各 100 张。总体结果按图等权。仅比较标准与非对称 PPO 时控制了环境、目标、训练和选模预算。历史迁移模型沿用原有选模记录。图配对区间在 10 个图族与节点规模组合内分别重抽，重抽前对相同图的各策略种子取平均，共 4,000 次。区间不包含重新训练的不确定性。

## 复现

在本目录使用原 CUDA 环境和归档的固定图库执行。使用新目录保留已有结果。

```bash
set -eo pipefail
out="runs/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out"
python -B joint.py --out "$out" | tee "$out/train.log"
python -B benchmark.py "$out" | tee "$out/benchmark.log"
OPENBLAS_NUM_THREADS=1 python -B verify.py "$out" | tee "$out/verify.log"
OPENBLAS_NUM_THREADS=1 python -B summary.py "$out"
```

仅复核已归档结果可使用 `OPENBLAS_NUM_THREADS=1 python -B verify.py`。仅检查联合回合逻辑可追加 `--replay-only`。训练和评估脚本不会覆盖已有同名组和逐图分数表。检查点单独保存 model 和 critic，model 可直接严格加载至原版 MultiDismantler(32)。[哈希清单](runs/main/sha256.json)记录本次使用的源文件、权重、图库和样本清单。
