# MultiDismantler 精简版

复现 Gu 等发表于 *Nature Machine Intelligence* 7, 1266–1277 (2025) 的 [Deep-learning-aided dismantling of interdependent networks](https://doi.org/10.1038/s42256-025-01070-2)。面向两层一一相依、无向、无自环网络。训练和测试均要求 CUDA。

**单模型由 31,205 个可训练参数减至 7,925 个，减少 74.60%。** 嵌入维度从 64 降至 32，动作 MLP 隐藏层从 32 降至 16，层级注意力隐藏层从 128 降至 64。保留 3 轮层内聚合、虚拟节点、两级注意力、5 步 DQN 和图重构损失。见[参数核验表](PARAMETERS.md)、[实验报告](runs/main/REPORT.md)和[各组指标](runs/main/comparison.csv)。

## 直接使用

本机验证环境为 RTX 3080 Ti 12 GB、Python 3.8.10、PyTorch 2.3.1+cu121 和 nvcc 11.6。首次运行会用 nvcc 编译 CUDA 内核，缓存在用户主目录的 `.cache/multidismantler` 下。需有支持本机 GPU 架构的 CUDA Toolkit、C++ 编译器和支持协作式内核启动的 NVIDIA GPU。依赖版本见 [requirements.txt](requirements.txt)。新环境需要安装支持 CUDA 的 PyTorch。

在本目录运行以下命令即可从头训练两个独立模型、测试、生成图表和统计表。默认输出写入新目录，已有结果会保留。

```bash
./run.sh
```

训练预算默认共 40 分钟，每个模型最多 100,000 次更新，每 250 次更新检查时间。先训练单位成本，剩余时间分配给度成本。模型达到更新上限会提前结束，评估、编译和写盘可能增加总用时。运行时间和硬件及负载有关。可用环境变量改变预算、宽度和批量。

```bash
MINUTES=35 DIM=32 BATCH=768 SEED=2026 ./run.sh runs/new
```

已训练的两个小模型分别在 [unit/best.pt](runs/main/unit/best.pt) 和 [degree/best.pt](runs/main/degree/best.pt)。只评估现有模型或复查参数可执行下列命令。评估目录须为新路径。

```bash
python evaluate.py --run runs/main --out runs/recheck
python parameters.py runs/main/{unit,degree}/{best,last}.pt
python -m pytest -q
```

若只训练单位成本模型，使用 `python train.py --cost unit --out runs/unit_only --minutes 35`。随后用 `python evaluate.py --run runs/unit_only --costs unit` 评估。训练脚本支持 `--eager` 关闭 CUDA Graph 捕获以供调试，图计算仍在 CUDA 上进行。

## 自有网络

`.edges` 文件每行依次为层编号、起点编号、终点编号，以空白分隔。额外列会忽略。默认节点编号从 1 开始，两层共享同一套编号。总节点数包括孤立节点。示例使用第 1、2 层和 100 个节点。

```bash
python evaluate.py --run runs/main --edges my.edges --layers 1 2 --nodes 100 \
    --base 1 --policies compact hda --out runs/my_network
```

导入时会将边无向化、去重、剔除自环。输出的 NPZ 中动作按 **0 起始**编号，需要时将有效编号加回输入基数。每列对应一张图，`actions[t]` 是第 t 步移除节点，`-1` 表示该图已结束。`ranks[0]` 为初始 LMCC，`ranks[t+1]` 为移除后的 LMCC，`costs[t]` 为增量成本。`scores` 每行依次为 AUDC、C*，`edge_costs` 和 `edge_scores` 则按去重边成本重算。原始数据读取、写盘和画图在 CPU 上进行。

## 方法与训练

- [md/graphs.py](md/graphs.py) 按作者的 GMM 生成 30–50 节点双层图。度相关参数 0.2、角相关参数 0.5、幂律指数 2.5、温度 0.4。条件分布在对数域求解，避免 Lambert W 参数溢出。按官方两条训练分支，单位成本的两层期望平均度独立采自 U(2,10)，度成本固定为 6。
- [md/cascade.cu](md/cascade.cu) 在每次移除后交替细分两层连通分量，直到分区一致。保留所有互连分量内的边，孤立节点不可选。小图按批次用共享内存并查集，大图用协作式 CUDA 内核与 CSR 聚合。[md/sparse.py](md/sparse.py) 定期压缩大图中的有效节点，保留原始编号、价格和成本分母。
- [md/model.py](md/model.py) 对两层共享图卷积参数，虚拟节点只接收真实节点消息。先计算节点级跨层注意力，再用虚拟节点和动作节点的外积投影做逐层 Q 值解码。通过矩阵结合律消除显式外积张量，最后按状态注意力加权。单位成本的输入为当前归一化度和常数 1，度成本为原始归一化度和常数 1。作者单位成本代码把度复制两次，本版保留常数通道，使初始 L2 归一化后仍可区分不同度数。导入作者权重时会合并输入矩阵的两列以恢复其原始输入效果。
- [md/learner.py](md/learner.py) 使用显存中的均匀回放池（100,000 条），每批 768 条，每 125 次梯度更新并行收集 500 个新回合。5 步回报，折扣为 1，终止状态不引导。目标网络每 1,000 步更新，Adam 学习率 0.0001，重构损失权重 0.001。探索率随前 10,000 次更新从 1 降至 0.05。与官方单环境、批量 64 和周期性更新图池的安排有差异。
- 训练使用 FP32、允许 TF32 矩阵乘法、融合 Adam 和 CUDA Graph。GMM 采样、邻接矩阵、度、级联、动作、经验采样、损失、指标和配对统计均在 GPU 上计算。CPU 调度训练、定期检查终止和预算、处理文件以及汇报数据。稠密训练路径每 8 步检查批次终止，稀疏推理每 16 步检查。已终止样本的填充动作不会计费或入池。

## 指标口径

令初始最大互连分量大小为 L₀，移除第 t 个节点后为 Lₜ，归一化移除成本增量为 Δcₜ。每轮先同步删除两层中的同名节点，再执行级联直至收敛。按作者测试实现，在所有剩余分量均为单点时结束。初始就没有有效边的图两项指标均为 0。

- 单位成本为 1/N。度成本按官方 `graph.py` 和 `mvc_env.py`，取节点在每层的初始度占该层总度的比例，再对两层求平均。
- 奖励为 −(Lₜ/L₀)Δcₜ，智能体最大化累计回报。AUDC 为 ∑(Lₜ/L₀)Δcₜ，使用移除后数值，不给终止后的孤立节点补尾面积。
- C* 为第一次达到 Lₜ² ≤ L₀ 时的累计成本，按论文公式 (2)、(4) 实现。官方 `GetSol` 输出的终止总成本与这一指标有区别。
- 论文的度成本按移除所覆盖的原始边数计价。同层一条边即使两端都被移除也只计一次，跨层分别计数。报告中另外列出采用此口径重算的同一序列指标。该列没有独立重训模型。

## 参考实现与数据

参考 [Villafly/MultiDismantler](https://github.com/Villafly/MultiDismantler/tree/f554947e9762cdc18668e31bf8f8beb4e3fde3bf)，版本 `f554947e9762cdc18668e31bf8f8beb4e3fde3bf`。项目内 [data](data) 保留作者提供的 [CC0 声明](data/LICENSE)，含重新打包的 360 个双层合成样本和 8 个真实双层网络。合成图覆盖 g、γ、k 三组，节点数 32、64、128、256、512、1024。真实数据的节点数及选层见 [md/datasets.py](md/datasets.py)。仓库没有找到论文所用的 84 节点 USAir 原始网络，因此未纳入。没有复现论文其余消融、随机定价和全部基线。

直接运行和复测精简版无需网络。若要额外复测原作者的 64 维模型，第二个参数填作者仓库本地路径。导入前按 SHA-256 校验两个第 100,000 步的检查点。作者权重只用于推理对照。

```bash
git clone https://github.com/Villafly/MultiDismantler.git /tmp/md-upstream
git -C /tmp/md-upstream checkout f554947e9762cdc18668e31bf8f8beb4e3fde3bf
./run.sh runs/comparison /tmp/md-upstream
```

也可用 `python prepare_data.py /tmp/md-upstream` 从同一版本重新打包数据。单独重建本次报告可运行下列命令。

```bash
python report.py --run runs/main --evaluation runs/main/evaluation_unit runs/main/evaluation_degree runs/main/baselines runs/main/large_baselines
```
