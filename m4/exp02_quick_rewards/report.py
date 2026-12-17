"""Matched comparisons. No test scores used to select checkpoints."""
import csv, json
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent
names={'audc':'结构 LMCC','pooled':'原电导总量','pair':'节点对等权','layer':'逐层归一化'}
metrics=['pooled','pair','layer','audc']
labels=['原 RCF','等权 RCF','逐层 RCF','结构 AUDC']
def dump(name,header,rows):
    with (R/name).open('w',encoding='utf-8-sig') as f:
        w=csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
def extract(mode,criterion):
    folder=R/mode
    step=json.loads((folder/'selection.json').read_text())[criterion]
    val=json.loads((folder/'val.json').read_text())
    assert len(val)==10 and step==(5000 if criterion=='last' else min(val,key=lambda r:r[criterion])['step'])
    rows=list(csv.DictReader((folder/f'test_{step}.csv').open()))
    assert len(rows)==1600 and len({r['id'] for r in rows})==1600
    values=np.array([[float(r[m]) for m in metrics] for r in rows])
    assert np.isfinite(values).all() and (values>=0).all() and (values<=1).all()
    return step,values,[(r['id'],r['family'],int(r['N'])) for r in rows]
def interval(delta,groups):
    rng=np.random.default_rng(2026)
    total=np.zeros((5000,delta.shape[1]))
    for group in groups:
        z=delta[group]
        for start in range(0,5000,500):
            idx=rng.integers(0,len(z),(500,len(z)))
            total[start:start+500]+=z[idx].sum(1)
    return np.quantile(total/len(delta),[.025,.975],axis=0)
def main():
    cfgs=[json.loads((R/m/'config.json').read_text()) for m in names]
    assert len({json.dumps({k:v for k,v in c.items() if k!='reward'},sort_keys=True) for c in cfgs})==1
    assert all(c['parameters']==2045 for c in cfgs)
    timing=dict(line.split() for line in (R/'timing.txt').read_text().splitlines())
    gpu=np.genfromtxt(R/'gpu.csv',delimiter=',',skip_header=1,usecols=1)
    table={}
    summary=[]
    ids=None
    for mode in names:
        for key in dict.fromkeys(['pair',mode,'pooled' if mode=='pair' else mode,'last']):
            step,values,idx=extract(mode,key)
            if ids is None: ids=idx
            assert idx==ids
            table[mode,key]=(step,values)
            for fam in ['all','er','ba']:
                split=[i for i,(_,f,n) in enumerate(ids) if fam in ('all',f)]
                summary.append([mode,key,step,fam,len(split),*values[split].mean(0)])
    assert len(ids)==1600
    group=[[i for i,(_,f,n) in enumerate(ids) if fam==f and size==n] for fam in ['er','ba'] for size in [30,40,50,100,200]]
    assert [len(x) for x in group]==[200,200,200,100,100]*2
    dump('summary.csv',['reward','validation','step','family','graphs',*metrics],summary)
    report=['# 模块四轻量验证','', '同一批合成通信图上，所有指标均越低越好。每组按验证集等权 RCF 最低选择模型，另保留按原规则选模的对照。没有用测试集挑选训练步数。','',
        '| 训练奖励 | 选中步数 | 原 RCF | 等权 RCF | 逐层 RCF | 结构 AUDC | 总秒数 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for mode,label in names.items():
        step,values=table[mode,'pair']
        report.append(f'| {label} | {step} | '+' | '.join(f'{x:.6f}' for x in values.mean(0))+f' | {timing[mode]} |')
    report+=['','## 单因素比较','','下表主指标为等权 RCF。变化率按两组均值之比计算，负数代表降低。区间为逐图绝对差的分层配对重采样区间。','',
             '| 改动 | 对照步数 → 改动步数 | 全部 | ER | BA | 均值差 95% 区间 |','|---|---:|---:|---:|---:|---:|']
    tests=[('等权奖励改按等权选模',('pair','pooled'),('pair','pair')),
           ('原电导总量 → 节点对等权',('pooled','pair'),('pair','pair')),
           ('节点对等权 → 逐层归一化',('pair','pair'),('layer','pair')),
           ('结构 → 节点对等权',('audc','pair'),('pair','pair')),
           ('结构 → 逐层归一化',('audc','pair'),('layer','pair')),
           ('结构 → 原电导总量',('audc','pair'),('pooled','pair')),
           ('按旧方案比较结构与等权奖励',('audc','audc'),('pair','pooled'))]
    contrasts=[]
    for desc,ref,alt in tests:
        i,a=table[ref]
        j,b=table[alt]
        lo,hi=interval(b-a,group)
        byfam=[(b[sel].mean(0)/a[sel].mean(0)-1)*100 for sel in [slice(None),slice(0,800),slice(800,None)]]
        report.append(f'| {desc} | {i} → {j} | '+' | '.join(f'{xx[1]:+.2f}%' for xx in byfam)+f' | [{lo[1]:+.6f}, {hi[1]:+.6f}] |')
        for k,metric in enumerate(metrics):
            contrasts.append([desc,*ref,*alt,metric,a[:,k].mean(),b[:,k].mean(),(b-a)[:,k].mean(),lo[k],hi[k],*[z[k] for z in byfam]])
    report+=['','## 固定第 5,000 步复核','','所有组都使用最后一步，排除验证集选择不同步数带来的差异。','',
             '| 训练奖励 | 原 RCF | 等权 RCF | 逐层 RCF | 结构 AUDC |','|---|---:|---:|---:|---:|']
    for mode,label in names.items():
        step,values=table[mode,'last']
        report.append(f'| {label} | '+' | '.join(f'{x:.6f}' for x in values.mean(0))+' |')
    for desc,ref,alt in tests[1:6]:
        i,a=table[ref[0],'last']
        j,b=table[alt[0],'last']
        lo,hi=interval(b-a,group)
        byfam=[(b[sel].mean(0)/a[sel].mean(0)-1)*100 for sel in [slice(None),slice(0,800),slice(800,None)]]
        for k,metric in enumerate(metrics):
            contrasts.append(['末步 '+desc,ref[0],'last',alt[0],'last',metric,a[:,k].mean(),b[:,k].mean(),(b-a)[:,k].mean(),lo[k],hi[k],*[z[k] for z in byfam]])
    dump('differences.csv',['comparison','ref','ref_selection','new','new_selection','metric','ref_mean','new_mean','diff','lower','upper','pct_all','pct_er','pct_ba'],contrasts)
    report+=['','## 设置与局限','',
       f'- 原模型为 7,925 个参数，轻量模型把宽度从 32 改成 16，共 2,045 个参数。各组相同初始化与种子 2026，训练 5,000 步，每 500 步验证。探索率从 1 线性下降到 0.05 的时间缩短为 2,000 步。原模型训练 100,000 步。两种规模不能直接用来归因。',
       '- 复用原 MGNN 和五步 DQN，学习率 0.0001，batch 为 768，500 个并行环境。保留单位成本、结构终止规则和二值输入。训练使用固定合成通信图库，验证集 512 张，测试集 ER 和 BA 各 800 张。',
       '- 三种电导奖励均为动作后保持率乘以 −1/N。原电导总量按初始融合电导加权。节点对等权先融合再除以初始融合值。逐层归一化先计算各层电导保持率 a、b，再计算 2ab/(a+b)。任一层失联记零，初始有效对集合固定。',
       '- 更正上次公式。设初始两层经固定尺度处理后的电导为 x、y，两层保持率为 a、b，则先融合再归一化的结果为 ab(x+y)/(ax+by)。分母为零时记零。旧实现与该式一致。',
       '- 区间按图族和规模分层，配对重采样 5,000 次。仅反映固定模型的测试图差异，未校正多重比较，不能推断跨训练种子的稳定性。原实验已经使用过这批测试图。没有真实业务权重数据，本轮未引入业务加权。',
       f'- 计时含启动、训练、验证和所需测试，共 {sum(map(int,timing.values()))} 秒，整卡 GPU 利用率两秒采样均值 {gpu.mean():.1f}%。数值核验与部分第一组训练重叠。额外的末步复核与原电导总量组有 GPU 时间重叠，单独耗时见 fixed.log。各组按验证标准选中的不同检查点数会影响测试用时。']
    (R/'REPORT.md').write_text('\n'.join(report)+'\n')
    print('\n'.join(report))
if __name__=='__main__':main()
