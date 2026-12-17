# 通信功能退化曲线与非对称 PPO

[报告](REPORT.md) · [方法推导](../../m3/exp03_curve_value/README.md) · [策略对照](runs/main/paired.csv) · [预测误差](runs/main/forecast_summary.csv) · [核验日志](runs/main/verify.log)

本实验固定模块一的加权 RGG 控制层与 ER/BA 数据层、原 MultiDismantler 模块二、模块四的纯总电导目标。只在模块三改变 Critic 价值输出方式及其监督。未加载节点电导 Actor 的代码或权重。保留共享编码器的原有梯度路径，编码器权重会随 PPO 训练更新。

| 组别 | 输入与价值计算 | Critic 参数 | 来源 |
|---|---|---:|---|
| E | 当前 39 维输入预测标量 | 1,313 | [上一轮归档](../exp03_critic_def/runs/main/E/) |
| direct | 同一输入预测各步保持率，再积分 | 2,897 | 本轮从头训练 |
| monotone | 同一输入预测功能损失时间分布，逆向累加后积分 | 2,897 | 本轮从头训练 |

Critic 输入由 32 维全局表示、4 项公开状态和当前功能保持率、双层失配、共同可达比例构成。另由当前存活数限制可行时间范围，用初始稳定设备数做奖励归一化。两个曲线头在同一初始化曲线上起步，原 E 组标量头初值不同。同一种子的三组 Actor 初始化哈希一致，均为 7,925 个参数。

## 实现与实验条件

- [曲线头与轨迹工具](../../m3/exp03_curve_value/curve.py)给出有限支持集、曲线解码、可见标签掩码和截断 GAE。[PPO 接口](curve_policy.py)沿用[原 E 组](../exp03_critic_def/features.py)的信号和策略。真实未来只在采样后用于监督和评估。
- [训练](train_curve.py)使用 20,000 张训练图、512 张验证图，节点规模 30 至 50。种子 2026、2027、2028。每次采样 500 个完整回合，每批 768 条转移，最多 4 轮。各组均训练 2,500 次更新，实际回合数和转移数见[训练记录](runs/main/training.csv)。
- [配置](runs/main/monotone/2026/config.json)采用学习率 0.0003，PPO clip 0.2，折扣 1，GAE 系数 0.95，梯度范数上限 0.5。最小化策略损失 + 0.5 × 价值 MSE + 0.1 × 可见曲线 MSE − 0.01 × 策略熵 + 0.001 × 原图重构损失。曲线系数为本次初选值。曲线积分直接用于优势估计和价值损失。
- [测试](score_curve.py)校验前序归档哈希，复用 E 的逐图分数。在 250、500、1,000、1,500、2,000、2,500 步中，按最低验证 RCF 选 best，另保留 last。各组对同一批 1,600 张图做贪心拆解。每个数据层图族在 30、40、50 节点各 200 张，在 100、200 节点各 100 张。大图只运行 Actor。
- [统计](analyze_curve.py)按图配对、按图族和节点数分层，重采样 4,000 次。[诊断](forecast.py)另生成 512 张新图并查重，冻结各模型的 best 策略，按动作概率每图采样 8 条完整轨迹。用其均值评估初始态预测。[汇总](summarize.py)生成曲线图、预测表和 SHA-256 清单。

## 复现

在本目录使用原 CUDA 与 Python 环境，保留原实验的数据、脚本和 E 组归档。新建输出路径可避免覆盖本轮模型。以下命令按顺序执行。

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1
out="runs/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out"
python -B test_curve.py | tee "$out/test.log"
python -B train_curve.py --out "$out" | tee "$out/train.log"
python -B score_curve.py "$out" | tee "$out/benchmark.log"
python -B analyze_curve.py "$out" | tee "$out/summary.log"
python -B forecast.py "$out" | tee "$out/verify.log"
python -B summarize.py "$out"
```

仅核查边界条件可运行 `python -B test_curve.py`。本轮产物在 [runs/main](runs/main/)，包括[逐图分数](runs/main/scores.csv)、[均值](runs/main/means.csv)、[预测分种子明细](runs/main/forecast.csv)、[图清单](runs/main/forecast_graphs.jsonl)及[哈希清单](runs/main/sha256.json)。
