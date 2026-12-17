# 共享数据与奖励记录

主实验保留原始相对路径。下列六个较大文件在 Git 中按 gzip 格式压缩并切分，每卷最多 32 MiB。[清单](manifest.json)包含完整文件的原始大小、SHA-256 和各分卷的校验值。其他模型检查点、验证集、开发集和结果表随代码直接保存。

| 位置（相对于 m1_m4/exp01_factorial） | 内容 | 卷数 |
|---|---|---:|
| `data/train_gmm.pt` | 原始 GMM 训练图库 | 1 |
| `data/train_uv.pt` | 通信网络训练图库 | 1 |
| `results/E00/rewards.npyseq` | GMM 与结构奖励 | 1 |
| `results/E01/rewards.npyseq` | GMM 与电导奖励 | 1 |
| `results/E10/rewards.npyseq` | 通信图与结构奖励 | 2 |
| `results/E11/rewards.npyseq` | 通信图与电导奖励 | 3 |

在仓库根目录执行以下命令。还原约需 1.04 GB 可用空间。脚本先校验分卷和还原结果，再写入原路径。已有相同文件会跳过写入，已有不同内容会中止并保留原件。

```bash
python tools/artifacts.py restore
python tools/artifacts.py check
```

[还原脚本](../tools/artifacts.py)仅依赖 Python 标准库。六个原路径已单独加入 Git 忽略规则。若重新生成了这些文件，需另外归档新版本，普通的 git add 不会更新已有分卷。

[返回首页](../README.md) · [双因素实验协议](../m1_m4/exp01_factorial/README.md)
