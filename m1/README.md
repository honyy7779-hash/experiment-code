# 模块一 · 双层网络建模与级联失效

| 实验 | 内容 | 结果 |
|---|---|---|
| [实验 08 · 二跳邻域覆盖与中继依赖](../m1_m2_m3_m4/exp08_coverage_relay/README.md) | 拆分二跳均值与倍率、层别贡献和中继互补性 | [报告](../m1_m2_m3_m4/exp08_coverage_relay/REPORT.md) · [配对表](../m1_m2_m3_m4/exp08_coverage_relay/runs/main/paired.csv) |
| [实验 07 · 关系消息与结构感知层间注意力](../m1_m2_m3_m4/exp07_relation_attention/README.md) | 标准 PPO，比较逐对交互、同类错配、二跳范围与结构评分 | [报告](../m1_m2_m3_m4/exp07_relation_attention/REPORT.md) · [覆盖率](../m1_m2_m3_m4/exp07_relation_attention/runs/main/coverage_summary.csv) · [二跳干预补测](../m1_m2_m3_m4/exp07_relation_attention/probes/EXTENT.md) |
| [节点级双向消息强度干预](../m1_m2_m3_m4/exp06b_node_probe/README.md) | 冻结原模型，检验两个方向的系数及分图族差异 | [报告](../m1_m2_m3_m4/exp06b_node_probe/REPORT.md) · [逐图复核](../m1_m2_m3_m4/exp06b_node_probe/runs/main/development.csv) |
| [原始 MGNN 节点级层间注意力](../m1_m2_m3_m4/exp06_node_attention/README.md) | 固定通信环境、标准 PPO 和总电导奖励，比较门值范围、粒度、交互轮次和同容量对照 | [报告](../m1_m2_m3_m4/exp06_node_attention/REPORT.md) · [配对表](../m1_m2_m3_m4/exp06_node_attention/runs/main/paired.csv) |
| [共同通信对象与双层功能匹配](../m1_m2_m3_m4/exp04_partner_matching/README.md) | 标准 PPO 与纯总电导奖励，比较共同可达、重叠、采样、全量和错配 | [报告](../m1_m2_m3_m4/exp04_partner_matching/REPORT.md) · [配对表](../m1_m2_m3_m4/exp04_partner_matching/runs/main/paired.csv) |
| [路径编码细粒度消融与对照](../m1_m2_m3_m4/exp03_path_controls/README.md) | 标准 PPO，独立检验二跳消息与中继份额，比较等容量拓扑和单位权 Local | [报告](../m1_m2_m3_m4/exp03_path_controls/REPORT.md) · [配对表](../m1_m2_m3_m4/exp03_path_controls/runs/main/paired.csv) |
| [多尺度加权路径编码](../m1_m2_m3_m4/exp02_multiscale_paths/README.md) | 标准 PPO 与纯总电导目标下比较原编码器、一跳、二跳和三尺度模型 | [报告](../m1_m2_m3_m4/exp02_multiscale_paths/REPORT.md) · [配对结果](../m1_m2_m3_m4/exp02_multiscale_paths/runs/main/paired.csv) |
| [退化曲线价值重构](../m1_m3_m4/exp04_curve_value/README.md) | 固定原 Actor 和纯总电导奖励，比较 E 标量、直接曲线与单调损失时间分布 | [报告](../m1_m3_m4/exp04_curve_value/REPORT.md) · [策略对照](../m1_m3_m4/exp04_curve_value/runs/main/paired.csv) · [曲线诊断](../m1_m3_m4/exp04_curve_value/runs/main/forecast_summary.csv) |
| [exp01_weighted_rgg](exp01_weighted_rgg/README.md) | 加权 RGG 控制层与 ER、BA 数据层 | [实验报告](exp01_weighted_rgg/runs/main/REPORT.md) · [对照表](exp01_weighted_rgg/runs/main/comparison.csv) |
| [联合对照](../m1_m4/exp01_factorial/README.md) | 固定奖励，比较 E10 与 E00、E11 与 E01 | [四组报告](../m1_m4/exp01_factorial/evaluation/REPORT.md) |
| [模块一、三、四主实验](../m1_m3_m4/exp02_total_conductance_ppo/README.md) | 通信图上的功能电导引导非对称 PPO，训练、选模与测试仅用总电导保持率 | [实验报告](../m1_m3_m4/exp02_total_conductance_ppo/REPORT.md) · [配对结果](../m1_m3_m4/exp02_total_conductance_ppo/runs/main/paired.csv) |
| [D、E、F 特征消融](../m1_m3_m4/exp03_critic_def/README.md) | 纯总电导奖励下比较 Critic 多种功能输入，配套固定策略价值预测 | [实验报告](../m1_m3_m4/exp03_critic_def/REPORT.md) · [策略对照](../m1_m3_m4/exp03_critic_def/runs/main/paired.csv) · [预测对照](../m1_m3_m4/exp03_critic_def/runs/main/probe/prediction.csv) |
| [四模块联合实验](../m1_m2_m3_m4/exp01_node_conductance/README.md) | E 组非对称 PPO 下为 Actor 增加节点有效电导 | [报告](../m1_m2_m3_m4/exp01_node_conductance/REPORT.md) · [输入诊断](../m1_m2_m3_m4/exp01_node_conductance/runs/main/sensitivity.csv) |
| [历史混合奖励对照](../m1_m3_m4/exp01_conductance_ppo/README.md) | 通信图上的功能电导引导非对称 PPO，结构与总电导联合奖励 | [实验报告](../m1_m3_m4/exp01_conductance_ppo/REPORT.md) · [配对结果](../m1_m3_m4/exp01_conductance_ppo/runs/main/paired.csv) |

`md` 为指向 `exp01_weighted_rgg/md` 的相对符号链接，供联合实验导入模块一的图生成和环境代码。后续版本各建独立子目录。
