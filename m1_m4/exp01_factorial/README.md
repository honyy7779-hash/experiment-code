# MultiDismantler 双因素控制实验

[实验结果与结论](evaluation/REPORT.md) · [图表](evaluation/results.png) · [奖励回放审计](audit/reward_replay.json)

本轮使用相邻 MultiDismantler 仓库中 runs/main/unit 的真实配置，独立保留原 best 和 last 的复测结果。四组均为单位成本和种子 2026，目标是比较单次完整训练后的效果。每组训练、验证和两次统一测试共用一个独立 30 分钟限额。统一准备图、复测旧权重及跨组统计另行计时。

| 组别 | 训练环境 | 奖励所用的动作后状态 | 验证选模 |
|---|---|---|---|
| original | 指定目录已有权重 | 基线 | 使用原检查点 |
| E00 | 固定 GMM 图库 | LMCC / 初始 LMCC | AUDC |
| E10 | 通信图库 | LMCC / 初始 LMCC | AUDC |
| E01 | 固定 GMM 图库 | 节点对等权保持率 | 原定义 RCF |
| E11 | 通信图库 | 节点对等权保持率 | 原定义 RCF |

四组从相同初始权重独立训练。MGNN 与 5 步 DQN 直接导入原目录。在线参数量 7,925，维度 32，3 轮聚合，batch 768，500 并行环境，每 125 步收集，回放容量 100,000，每 1,000 步同步目标网络，每 2,500 步及第 250 步验证。Adam 学习率 0.0001，重构系数 0.001，折扣 1。每组 100,000 次更新，401,000 个采样回合。相同更新数下不同策略的轨迹长度和转移数量会有差异。

## 节点对等权奖励

每层用初始正电导均值固定尺度，按节点对做两层调和平均，得到 Hᵢⱼ(t)。初始 Hᵢⱼ(0)>0 的无序对组成固定集合 P。失联和节点退出后的 H 计零，不从分母移除。按初始正值做除法，无效对不参与平均。

- 原定义 F(t) = Σ Hᵢⱼ(t) / Σ Hᵢⱼ(0)，保留初始电导的相对权重。
- 等权 F_pair(t) = Σ [Hᵢⱼ(t)/Hᵢⱼ(0)] / |P|，每对初始贡献相同。
- E01、E11 的奖励为 −F_pair(t+1)/N。E00、E10 为 −LMCC(t+1)/(N × LMCC(0))。所有组训练在 LMCC ≤ 1 时终止。
- RCF 和 RCF_pair 分别对动作后 F 和 F_pair 求和除以 N₀，功能归零后补零。以原 RCF 统一评价、选择功能组检查点，等权结果作为另一项对照。训练奖励和选模指标的区别是有意保留的。
- 测试继续到两个指标同时归零。AUDC 和 C* 仅累计结构终止前及达到终止的动作。GMM 使用原剪边与原设备数 N，通信图使用孤立级联，功能指标按初始稳定数 N₀ 归一化，结构成本仍为 1/N。

## 复现与核验

在 m1_m4 下建立新实验子目录后运行，保留项目根目录下的 `m1/md` 入口和 `MultiDismantler` 基线。已有 data 时跳过 prepare.py，运行组目录已存在时脚本会拒绝覆盖。

```bash
python prepare.py
OPENBLAS_NUM_THREADS=1 python check.py
OPENBLAS_NUM_THREADS=1 python pair_check.py
python smoke.py
for g in original E10 E00 E01 E11; do ./group.sh "$g"; done
python audit.py
python reward_check.py
python trace.py
python report.py
python finalize.py
```

[运行审计](audit/runs.json) · [模型签名](audit/model_signature.json) · [清单哈希](audit/data.json) · [逐图指标](evaluation/per_graph_metrics.csv) · [分组统计](evaluation/summary_by_family_size.csv) · [配对差异](evaluation/statistical_tests.csv) · [调整记录](deviations.md)

每个 results/组名 下保留训练日志、每 5,000 步检查点、best 与 last、原始奖励与 5 步回报。各图族和规模的 npz 按列保存 F、F_pair、LMCC、存活数、动作及成本。*_actions.jsonl 包含通信图初始剥离和每个外部动作后的分轮退出清单。可据此从初始设备集合还原逐步存活集合。原权重等权复测保存在 supplement/original 并核对全部原始动作一致。

统计按测试图族与规模分层配对重采样 10,000 次。差值为前组减后组，负数表示下降。每种指标、检查点和测试子集内，对五个预定比较用 Holm 修正双侧 Wilcoxon 检验，直接对原检查点的四个比较另行修正。非零差按 12 位小数取整后计算秩二列相关。交互收益为 E10 + E01 − E00 − E11，正值表示合并降幅超过两项单独降幅之和。区间只反映图样本不确定性。
