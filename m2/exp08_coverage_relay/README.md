# 实验 08 · 二跳邻域覆盖与中继依赖机制验证

[编码器](coverage_actor.py) · [联合实验与复现](../../m1_m2_m3_m4/exp08_coverage_relay/README.md) · [结果](../../m1_m2_m3_m4/exp08_coverage_relay/REPORT.md) · [实验 07 冻结干预](../../m1_m2_m3_m4/exp07_relation_attention/probes/EXTENT.md)

## 覆盖规模与消息内容

每步级联稳定后，在各层的二值邻接 A 上计算严格二跳集合。排除直接邻居和自身，同一端点只计一次。

$$
S_{ij}=\mathbf{1}[(A^2)_{ij}>0]\mathbf{1}[A_{ij}=0]\mathbf{1}[i\ne j],
\quad d_i=\sum_j A_{ij},\quad k_i=\sum_j S_{ij},\quad P=A+0.5S.
$$

第三轮在原邻居和上加一个零初始化输出的残差。设 X 为第二轮隐藏表示经共享 8 维投影和 tanh 得到的发送向量。均值使用的矩阵 W 独立于倍率 m，分母只由 W 决定。

$$
u_i^\ell=\frac{\sum_j W_{ij}^\ell X_j^\ell}{\max(1,\sum_j W_{ij}^\ell)},\quad
\Delta_i^\ell=O\left[g_i^\ell\odot m_i^\ell\,\phi(u_i^\ell,u_i^{\bar\ell},\mathbf1[d_i^{\bar\ell}>0])\right].
$$

g 读取两层同一接收端的表示，φ 融合按层汇总的均值，均沿用实验 07 的 R0。两层方向共享参数。本轮不改变原始节点级层间注意力、虚拟节点与动作评分。下表的扩展倍率均指本层的 d+0.5k。

| 组 | 均值矩阵 | 控制层倍率 | 数据层倍率 | 启用 Actor 参数 |
|---|---|---|---|---:|
| A | 原始 MGNN | 原始 | 原始 | 7,925 |
| B | A | d | d | 9,109 |
| C | A | 扩展 | 扩展 | 9,109 |
| D | P | d | d | 9,109 |
| E | P | 扩展 | 扩展 | 9,109 |
| F | A | 扩展 | d | 9,109 |
| G | A | d | 扩展 | 9,109 |

只有第三轮新增分支受此表影响。D 用 P 做加权均值，分母仍是 d+0.5k。所谓仅一跳均值并不排除前两轮原始传播已传递的多跳信息。

## 中继份额与组合

对单位权图，中继 v 为邻居 i、j 提供的一条二跳支路电导为 1/2。与直接边和所有共同邻居的支路并联后，它的份额为

$$
q_v=\sum_{i<j\,;\ i,j\in\mathcal N(v)}
\frac{1}{2A_{ij}+(A^2)_{ij}}.
$$

令 $H_{ij}=\mathbf1[i\ne j]/\max(1,2A_{ij}+(A^2)_{ij})$。利用邻接对称性，计算 $q_v=\frac12\sum_j A_{vj}(AH)_{vj}$，避免展开三维路径张量。每图每层按历史 Local 规则缩放为 $\widehat q_v=q_v\max(1,\max d)/\max(1,\max q)$。无有效邻居对时为零。q 从中继视角计量对直接或并行替代路径的依赖，k 从端点视角计量严格二跳可达对象数。二者均未使用全局有效电导或动作后的信息。

| 组 | 注入位置及输入 | 启用 Actor 参数 |
|---|---|---:|
| Q | 在 A 的第三轮邻居和加零初始化线性投影 L(q̂) | 7,957 |
| BQ | B 的残差另加 L(q̂) | 9,141 |
| CQ | C 的残差另加 L(q̂) | 9,141 |
| UnitLocal | 历史 Local 架构，三轮加入单位权 W、T、q | 10,005 |
| Local | 历史 Local 架构，三轮加入真实权 W、T、q | 10,005 |

Q、BQ、CQ 的投影仅增加 32 个参数。BQ 使 B、C、BQ、CQ 组成两因素对照，可在同一融合架构下比较有无覆盖和中继份额。Local 两组均复用[原始路径编码器](../exp02_multiscale_paths/path_actor.py)，总参数 11,061，未启用的全局通道共 1,056 个参数。只有 Local 的编码器读真实边权，全部环境均使用真实边权。比较 Local 与 UnitLocal 可估计这一架构下真实边权的增量。比较 Local 与 Q 还同时改变了注入轮次和 W、T 通道。
