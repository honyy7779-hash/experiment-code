# 四模块联合实验 06 · 节点级层间注意力

[结构和分组](../../m2/exp06_node_attention/README.md) · [报告](REPORT.md) · [训练预算](runs/main/training.csv) · [逐图 RCF](runs/main/scores.csv) · [分组结果](runs/main/means.csv) · [配对区间](runs/main/paired.csv) · [诊断汇总](runs/main/summary.csv) · [核验](runs/main/verify.log)

## 固定条件与两批实验

[模块一](../../m1_m4/exp01_factorial/prepare.py)保持原通信图库，控制层为加权 RGG，数据层为单位权 ER 或 BA。两层中的设备一一对应，任一层孤立的设备同步剥离直至稳定。[模块四](../../m1_m3_m4/exp02_total_conductance_ppo/functional.py)沿用初始层均值固定归一化后的逐对调和平均总电导。动作后功能保持率为 $F_{t+1}$，初态稳定节点数为 $N_0$。训练奖励 $r_t=-F_{t+1}/N_0$，功能归零时终止，完整轨迹 RCF 为累计奖励的相反数，越低越好。

[模块三](../../m3/exp01_ppo/ppo.py)固定为标准 PPO，直接复用 ActorCritic、GAE 和优化器。Critic 保持 32 维虚拟节点均值加 4 项公开状态，包含移除比例、两层主动覆盖边比例及原始节点数倒数平方，共 1,217 个参数。编码器每次只看到二值图与公开状态，没有真实边权或 Critic 专属信息。[封装](policy.py)保持公共权重和策略采样初始随机流一致，训练轨迹可随策略分化。

首批 N0–N3，各 3 个种子。随后执行预定组合 N4 与同容量对照 M2、M4。每组从头训练。使用 20,000 张训练图、512 张验证图，节点数 30 至 50。训练种子 2026、2027、2028。每次采 500 个完整回合，批大小 768，每批数据最多 4 轮。学习率 0.0003，折扣 1，GAE 系数 0.95，裁剪 0.2，价值损失权重 0.5，熵系数 0.01，梯度范数上限 0.5，二值图重构损失系数 0.001。

[初筛训练](train_attention.py)在更新 250、500、1,000、1,500、2,000、2,500 次时验证。每个种子保留验证 RCF 最低的 best 和末次 last。训练和内置验证开启 TF32，开发图评估关闭 TF32。训练实际用时与显存为每次训练日志中的末项，显存为 PyTorch 峰值已分配量。

[延长规则](extend.py)将 N1 至 N4 中三个种子最佳验证 RCF 均值最低的方案与 N0 配对。如果任一组第 2,500 步的平均验证 RCF 比第 2,000 步低，两组都以相同种子从头运行 5,000 步，每隔 500 步继续验证。该规则在查看开发图分数前确定，具体取舍见[选择记录](runs/main/selection.json)。延长组重复前三个种子，与初筛不独立。长期训练比较在两个模型之间进行，不代表所有模型在 5,000 步后的排序。

## 独立开发图与配对统计

[图库生成](development.py)使用独立种子 606100 至 606109，复用原加权控制层生成和稳定图筛选条件。每个图族 30、40、50 节点各 200 张，100、200 节点各 100 张。共 1,600 张。逐图删除填充后计算有序双层二值拓扑 SHA-256，检查与训练、验证、旧测试和本轮其他图无重复。该方法不查任意重编号后的同构。文件位于 [runs/dev](runs/dev/graphs.jsonl)。历史测试集未用于本轮选模或报告性能。这批图属于阶段开发集，留待架构确定后的独立确认仍需要全新图与更多训练种子。

[评估](benchmark.py)在相同图上进行贪心完整拆解。同一步的 best 与 last 共用一次计算。[分析](analyze.py)按图 ID 配对，先平均三个训练种子，再对图等权汇总。相对降幅为 $100(1-\overline{RCF}_{新}/\overline{RCF}_{对照})$，正值有利。按图族、规模分十层，层内配对重采样 4,000 次，种子 60641，取 2.5% 与 97.5% 分位点。区间只反映这些已训练模型的图间波动。训练种子结果单列，探索性对照未作多重校正。

## 独立诊断

- [门值](diagnostics.py)在相同 512 张验证图的初态、随机移除 5 和 10 次后采集，失效后完成级联，忽略已终止图。共同随机流种子 651。排除虚拟与失效节点，按方向和通道记录门分布。同图标准差先按图、方向和通道沿节点维计算，再取均值。计时采用 CPU 单线程、单图、每个规模每个图族前 10 张开发图，预热后五次中位数再取图中位数。包含二值图特征处理、网络和贪心动作，不含环境求解和图载入。
- [冻结门干预](gates_probe.py)在验证集上为同一组权重分别执行原学习门和固定 0.5 的门。记录原轨迹首步、全部有效决策的动作差异，另走完整干预轨迹比较 RCF。两种模式使用相同张量布局以减少数值差异。
- [精确最优动作](oracle.py)在 6、7、8 节点各构造 32 对加权 RGG 和 ER 小图，控制层取距离最近的约 1.5N 条边，数据层期望度 3。仅重排数据层，保留最优动作集合确实变化的案例。共 192 张有意筛选的图。另复核实验 05 的四个双环。枚举每个合法首步，记忆化搜索剩余存活集合，用分量接地拉普拉斯求解电导。记固定首步后最小可达 RCF 为 $Q^*(G,a)$，遗憾等于 $Q^*(G,a)-\min_i Q^*(G,i)$。模型分数距最高分不超过 $10^{-6}$ 时均匀平分，最优解容差 $10^{-10}$。小图与双环单列。
- [有限步对照](runs/main/limited.csv)在 ER 和 BA 的 30、50、100、200 节点各 12 张开发图上逐个强制合法首步，后续两步统一用 N0 的 2026 最佳模型。报告三步累计 RCF 相对该规则下最优首步的差距。近似比较不等同于全程最优遗憾。
- [冻结表示读出](frozen.py)在上述 192 张小图上做四折诊断，原图和重排图固定同折。拼接两层末次融合的 64 维节点表示，减去图内均值，用训练折标准差缩放，通过岭回归预测图内中心化的负首步代价，正则系数 1。只评估折外首步，标签不进入 PPO。此读出衡量表示中可线性提取的信息。

## 复现

在本目录沿用原工程 PyTorch CUDA 环境。首次在空目录复现时运行 `python -B development.py` 生成开发图。若已存在则直接使用同一份图库。以下命令将复现实验保存到新目录。

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
out="runs/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out"
OMP_NUM_THREADS=1 python -m pytest -p no:cacheprovider -qs test_attention.py | tee "$out/tests.log"
python -u train_attention.py --out "$out" | tee "$out/first.log"
python -u train_attention.py --groups N4 M2 M4 --out "$out" | tee "$out/follow.log"
python -u extend.py "$out" | tee "$out/extended.log"
python -u benchmark.py "$out" | tee "$out/benchmark.log"
python diagnostics.py "$out"
python gates_probe.py "$out"
python oracle.py "$out"
python frozen.py "$out"
python analyze.py "$out" | tee "$out/analysis.log"
python summarize.py "$out"
python -u verify.py "$out" | tee "$out/verify.log"
```

[自动测试](test_attention.py)覆盖原始模型输出一致性、真实门公式、虚拟节点、重编号等变、公开输入、权重与随机流、策略概率、GAE 和独立电路奖励。[核验脚本](verify.py)检查历史依赖、图重复、检查点选择与复算、逐图分数、配对结果和归档哈希。使用已有归档运行 `python -B verify.py` 可核对文件。

[单独推理](infer.py)示例为 `python -B infer.py --group N1 --seed 2026`。示例从八张开发图读取初态二值图，不构造 Critic 或求解电导。实际运行时由环境判断功能终止，无合法动作时返回 −1。
