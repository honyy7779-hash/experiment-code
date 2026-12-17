# 模块二实验 01 · 节点有效电导输入

[编码器实现](node_actor.py) · [四模块实验](../../m1_m2_m3_m4/exp01_node_conductance/README.md) · [测试结果](../../m1_m2_m3_m4/exp01_node_conductance/REPORT.md)

给每一层的每个节点增加一个标量。记 $C_{ij,t}^{\ell}$ 为当前层 $\ell$ 上两点之间的有效电导，不可达、已退出节点对及对角项取零。下式先对一行求和，再在每张图、每层、每个决策时刻独立归一化。

$$
s_{i,t}^{\ell}=\sum_{j\ne i} C_{ij,t}^{\ell},\qquad
u_{i,t}^{\ell}=\frac{s_{i,t}^{\ell}}{\max_k s_{k,t}^{\ell}}.
$$

全层为零时令 $u=0$。行和反映节点与全网其他节点之间的通信能力，包含多跳路径的贡献。它不能直接给出移除该节点后的功能损失。按当前最大值缩放后，整层共同缩放不会改变 $u$。Actor 获取层内相对强度，Critic 继续显式获取全局功能量。

$$
X_{i,t}^{\ell}=
\left[\frac{d_{i,t}^{\ell}}{\max(1,\max_k d_{k,t}^{\ell})},
\mathbf 1\{d_{i,t}^{\ell}>0\},u_{i,t}^{\ell}\right].
$$

新增一列可学习权重，初始值为零。首层由 2 → 32 变成 3 → 32，所有层共享投影，Actor 参数从 7,925 增到 7,957。虚拟节点固定为 [1, 1, 0]。消息传递、层间融合、动作掩码与辅助重构沿用基线。与此前混合度数和电导的做法不同，度数与电导各有独立的输入权重。

## 使用接口

从 ADualindex 根目录可导入模块。环境需提供动作前、级联稳定后的逐层有效电导矩阵，形状为 [B, 2, N, N]。第三个参数沿用原接口名 weight，本实验传入节点电导张量 [B, 2, N]。全局状态只包含原四项公开信息。

```python
from m2.exp01_node_conductance.node_actor import NodeActor, node_conductance

actor = NodeActor(dim=32).to(edges.device)
actor.load_state_dict(checkpoint["model"])
actor.eval()
signal = node_conductance(effective)
logits = actor(edges, public_info, signal)
```

可运行的完整例子见 [infer_node.py](../../m1_m2_m3_m4/exp01_node_conductance/infer_node.py)。新模型需配套 NodeActor。训练和评估从模块四复用当步电导矩阵，独立部署时也需要能获取或计算该矩阵。

在 ADualindex 根目录运行 `OPENBLAS_NUM_THREADS=1 python -B m2/exp01_node_conductance/diagnose.py`，可复查初始图上节点度与节点电导的[秩相关](degree_correlation.csv)。
