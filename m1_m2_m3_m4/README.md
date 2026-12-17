# 模块一至四联合实验

| 实验 | 内容 | 结果 |
|---|---|---|
| [实验 08 · 二跳邻域覆盖与中继依赖](exp08_coverage_relay/README.md) | 拆分二跳均值与倍率、层别贡献和中继互补性 | [报告](exp08_coverage_relay/REPORT.md) · [配对表](exp08_coverage_relay/runs/main/paired.csv) |
| [实验 07 · 关系消息与结构感知层间注意力](exp07_relation_attention/README.md) | 标准 PPO，比较逐对交互、同类错配、二跳范围与结构评分 | [报告](exp07_relation_attention/REPORT.md) · [覆盖率](exp07_relation_attention/runs/main/coverage_summary.csv) · [二跳干预补测](exp07_relation_attention/probes/EXTENT.md) |
| [节点级双向消息强度干预](exp06b_node_probe/README.md) | 冻结原模型，检验两个方向的系数及分图族差异 | [报告](exp06b_node_probe/REPORT.md) · [逐图复核](exp06b_node_probe/runs/main/development.csv) |
| [原始 MGNN 节点级层间注意力](exp06_node_attention/README.md) | 固定通信环境、标准 PPO 和总电导奖励，比较门值范围、粒度、交互轮次和同容量对照 | [报告](exp06_node_attention/REPORT.md) · [配对表](exp06_node_attention/runs/main/paired.csv) |
| [共同通信对象与双层功能匹配](exp04_partner_matching/README.md) | 标准 PPO 与纯总电导奖励，比较共同可达、重叠、采样、全量和错配 | [报告](exp04_partner_matching/REPORT.md) · [配对表](exp04_partner_matching/runs/main/paired.csv) |
| [路径编码细粒度消融与对照](exp03_path_controls/README.md) | 标准 PPO，独立检验二跳消息与中继份额，比较等容量拓扑和单位权 Local | [报告](exp03_path_controls/REPORT.md) · [配对表](exp03_path_controls/runs/main/paired.csv) |
| [多尺度加权路径编码](exp02_multiscale_paths/README.md) | 标准 PPO 与纯总电导目标下比较原编码器、一跳、二跳和三尺度模型 | [报告](exp02_multiscale_paths/REPORT.md) · [配对结果](exp02_multiscale_paths/runs/main/paired.csv) |
| [exp01_node_conductance](exp01_node_conductance/README.md) | 节点电导输入、E 组非对称 PPO 与纯总电导奖励 | [报告](exp01_node_conductance/REPORT.md) · [配对结果](exp01_node_conductance/runs/main/paired.csv) |
