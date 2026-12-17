# ADualindex · 双层通信网络拆解实验

研究控制层与数据层的通信功能如何随节点失效而退化，以及图编码和强化学习如何影响拆解顺序。仓库保留原始基线、四个模块的实现、联合对照、训练记录和复核材料。

[实验 08 报告](m1_m2_m3_m4/exp08_coverage_relay/REPORT.md) · [实验对比图](m1_m2_m3_m4/exp08_coverage_relay/runs/main/comparison.png) · [全部报告](docs/REPORTS.md) · [数据还原与校验](artifacts/README.md)

## 快速定位

| 目录 | 研究内容 | 直接入口 |
|---|---|---|
| [MultiDismantler](MultiDismantler/README.md) | 原始基线 | [复现实验](MultiDismantler/runs/main/REPORT.md) |
| [m1](m1/README.md) | 通信网络建模与级联失效 | [加权 RGG 与 ER、BA 数据层](m1/exp01_weighted_rgg/README.md) |
| [m2](m2/README.md) | MGNN、局部路径和层间信息融合 | [研究计划](m2/PLAN.md) |
| [m3](m3/README.md) | 强化学习与策略优化 | [标准 PPO](m3/exp01_ppo/ppo.py) |
| [m4](m4/README.md) | 功能评价与奖励设计 | [总电导评价](m4/exp03_joint_conductance/REPORT.md) |
| [m1_m4](m1_m4/README.md) | 网络模型与奖励的双因素对照 | [共享图库与实验说明](m1_m4/exp01_factorial/README.md) |
| [m1_m3_m4](m1_m3_m4/README.md) | 通信环境、PPO 与价值估计 | [纯总电导环境](m1_m3_m4/exp02_total_conductance_ppo/functional.py) |
| [m1_m2_m3_m4](m1_m2_m3_m4/README.md) | 四模块联合训练、评估与消融 | [实验 08 复现协议](m1_m2_m3_m4/exp08_coverage_relay/README.md) |
| [archive](archive/README.md) | 早期空间网络研究快照 | [历史目录](archive/legacy_20261204/) |

## 模块二实验路线

编号按模块独立维护。模块二目录存放编码器和方法说明，联合实验目录存放训练、评估与结果。实验 05 为单独的结构诊断，06b 为冻结模型的补充实验。

| 编号 | 研究问题 | 实现 | 结果 |
|---|---|---|---|
| 01 | 节点电导输入能否改善策略 | [节点表示](m2/exp01_node_conductance/node_actor.py) | [报告](m1_m2_m3_m4/exp01_node_conductance/REPORT.md) |
| 02 | 多尺度加权路径如何编码 | [路径编码](m2/exp02_multiscale_paths/path_actor.py) | [报告](m1_m2_m3_m4/exp02_multiscale_paths/REPORT.md) |
| 03 | 参数量、拓扑与中继各自贡献多少 | [消融对照](m2/exp03_path_controls/controls.py) | [报告](m1_m2_m3_m4/exp03_path_controls/REPORT.md) |
| 04 | 两层能否匹配相同通信对象 | [功能匹配](m2/exp04_partner_matching/matching.py) | [报告](m1_m2_m3_m4/exp04_partner_matching/REPORT.md) |
| 05 | 六节点双环能否区分节点 | [结构诊断](m2/exp05_cycle_probe/probe.py) | [报告](m2/exp05_cycle_probe/REPORT.md) |
| 06 | 节点级层间注意力如何影响拆解 | [注意力](m2/exp06_node_attention/attention.py) | [报告](m1_m2_m3_m4/exp06_node_attention/REPORT.md) |
| 06b | 两个方向的消息强度如何影响动作 | [干预脚本](m1_m2_m3_m4/exp06b_node_probe/probe.py) | [报告](m1_m2_m3_m4/exp06b_node_probe/REPORT.md) |
| 07 | 关系消息与结构感知注意力有何作用 | [关系编码](m2/exp07_relation_attention/relation.py) | [报告](m1_m2_m3_m4/exp07_relation_attention/REPORT.md) · [补测](m1_m2_m3_m4/exp07_relation_attention/probes/EXTENT.md) |
| 08 | 二跳覆盖与中继依赖能否互补 | [覆盖与中继](m2/exp08_coverage_relay/coverage_actor.py) | [报告](m1_m2_m3_m4/exp08_coverage_relay/REPORT.md) · [配对统计](m1_m2_m3_m4/exp08_coverage_relay/runs/main/paired.csv) |

## 从克隆到复核

查看报告和表格可直接点击上方链接。运行实验推荐使用支持符号链接的 Linux 环境。先在仓库根目录用 Python 3.8 或更高版本还原共享数据，仅需标准库。

```bash
python tools/artifacts.py restore
python tools/artifacts.py check
```

实验 08 归档环境使用 Python 3.8、PyTorch 2.3.1 CUDA 和 RTX 3090。参考[基线依赖](MultiDismantler/requirements.txt)及各实验说明准备环境。在已还原的归档上执行下列命令会运行单元测试和核验。全量重训请按[实验 08 复现说明](m1_m2_m3_m4/exp08_coverage_relay/README.md)使用独立输出目录。

```bash
cd m1_m2_m3_m4/exp08_coverage_relay
bash run.sh
```

## 归档约定

- 各实验的 `README.md` 说明协议，`REPORT.md` 记录结果。不同实验的奖励、评估图和训练预算可能不同，比较前请核对各自协议。
- `runs/`、`results/` 和 `evaluation/` 保留模型、配置、日志及评价表，`data/` 保存图库。六个较大文件从 [artifacts](artifacts/README.md) 无损还原，其余文件可直接访问。
- [原首页文本](docs/original-index.txt)保留历史记录。原文引用的 research_content_01 至 03 目录未出现在本次源目录中，现有实验请以本页和[报告目录](docs/REPORTS.md)为准。
