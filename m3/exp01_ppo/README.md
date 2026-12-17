# 模块三实验 01 · 标准 PPO 对照 5 步 DQN

[实验报告](REPORT.md) · [验证曲线](runs/validation.png) · [汇总](runs/summary.csv) · [分种子结果](runs/per_seed.csv) · [逐图结果](runs/scores.csv) · [训练开销](runs/budgets.csv)

直接导入 [MultiDismantler](../../MultiDismantler/README.md)。原始 DQN 训练调用其 [train.py](../../MultiDismantler/train.py)，PPO 训练入口为 [train_ppo.py](train_ppo.py)。两个算法都从头训练。实验目录外的模型、环境、图采样、奖励、重构损失、合法动作、推理和评价代码保持原样。[哈希清单](baseline.sha256)记录本次基线及数据版本。

## 复现

在本目录及原基线的 CUDA 环境执行，输出目录使用新路径。单次实验的两个算法分别训练单位成本、度成本各三个种子。

```bash
(cd ../../MultiDismantler && sha256sum -c ../m3/exp01_ppo/baseline.sha256)
python -B -m pytest -q -p no:cacheprovider test_ppo.py
out="runs_$(date +%Y%m%d_%H%M%S)"
./train.sh dqn "$out"
./train.sh ppo "$out"
python -B benchmark.py "$out"
python -B summarize.py "$out"
python -B audit.py "$out"
```

只复查本轮汇总可运行 `python -B summarize.py runs`。只训练一个 PPO 模型可运行 `python -B train_ppo.py --cost unit --out runs_single`，保存的 `best.pt` 和 `last.pt` 可直接用原基线的 `evaluate.py --run` 指定父目录评估，单成本时另加 `--costs unit`。训练记录按 `runs/算法/种子/成本/` 归档。

## 实现与控制变量

- [ppo.py](ppo.py) 直接把原 7,925 参数网络的节点分数用作分类策略 logits。训练按掩码采样，推理与 DQN 均用合法节点上的 argmax。通过只读钩子取得原有两个虚拟节点表示，取均值后拼接原有四维状态信息，接 32 单元 Tanh 和标量价值头，训练时多 1,217 个参数。共享编码器接受策略、价值和原有图重构损失的梯度。
- 每批生成 500 个完整回合，只保留有效转移。固定采样时的动作对数概率、价值和 GAE，终止处的后续价值为零。每批最多打乱重用 4 轮，每轮随机舍去不足 768 条的尾批，达到更新预算即止。无回放池、目标网络或 ε 贪心。
- PPO 使用裁剪代理目标，裁剪范围 0.2，γ = 1，λ = 0.95，批内优势标准化，价值均方误差权重 0.5，熵系数 0.01，梯度范数上限 0.5，Adam 学习率 0.0003。DQN 保留原学习率 0.0001、探索和目标网络更新计划。两者图重构系数均为 0.001。未做超参数搜索。
- 训练图沿用 30–50 节点 GMM，两成本分支与基线一致。种子 2026、2027、2028，同种子策略初始化一致。采样及动作消耗随机数的方式不同，训练图来自同一分布，未按图一一配对。验证和测试图严格共用。
- 每次 2,500 次梯度更新，批量 768。按第 250、500、1,000、1,500、2,000、2,500 次更新的 512 张验证图（种子 882103）平均 AUDC 最低选模。报告区分选模结果 `best`、训练终点 `last`、两边均采集 11,000 回合后的终点 `equal_episodes`。最后一项用 DQN 的 `last.pt` 和 PPO 的 `episodes11000.pt`，不参与选模。
- [benchmark.py](benchmark.py) 使用原版稀疏推理与轨迹检查，同规模的三个合成图族拼成一批。真实图只测节点数低于 1,000 的三个网络。两指标越低越好，度成本沿用初始度计价。[summarize.py](summarize.py) 在同一图上先平均三个种子，再在 18 个图族与规模组合内分别配对重抽 20 张图，共 4,000 次，给出相对变化的 95% 分位区间。区间只反映图样本波动，种子差异另列。
