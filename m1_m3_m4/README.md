# 模块一、三、四 · 联合实验

| 实验 | 内容 | 结果 |
|---|---|---|
| [退化曲线价值重构](exp04_curve_value/README.md) | 固定原 Actor 和纯总电导奖励，比较 E 标量、直接曲线与单调损失时间分布 | [报告](exp04_curve_value/REPORT.md) · [策略对照](exp04_curve_value/runs/main/paired.csv) · [曲线诊断](exp04_curve_value/runs/main/forecast_summary.csv) |
| [exp03_critic_def](exp03_critic_def/README.md) | 纯总电导奖励下的 D、E、F 组 Critic 功能特征消融 | [报告](exp03_critic_def/REPORT.md) · [策略对照](exp03_critic_def/runs/main/paired.csv) · [固定策略预测](exp03_critic_def/runs/main/probe/prediction.csv) |
| [exp02_total_conductance_ppo](exp02_total_conductance_ppo/README.md) | 加权控制层与 ER/BA 数据层、功能电导引导的非对称 PPO、纯总电导奖励与选模 | [报告](exp02_total_conductance_ppo/REPORT.md) · [各组均值](exp02_total_conductance_ppo/runs/main/means.csv) · [配对差异](exp02_total_conductance_ppo/runs/main/paired.csv) |
| [exp01_conductance_ppo](exp01_conductance_ppo/README.md) | 历史对照，功能电导引导的非对称 PPO、结构与总电导联合奖励 | [报告](exp01_conductance_ppo/REPORT.md) · [各组均值](exp01_conductance_ppo/runs/main/means.csv) · [配对差异](exp01_conductance_ppo/runs/main/paired.csv) |
