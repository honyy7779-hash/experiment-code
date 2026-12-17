"""Build the Chinese report and paired, stratified comparisons from saved trajectories."""
import argparse
import base64
import csv
import json
from pathlib import Path
from itertools import product

import markdown
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from diagnostic import diagnostics
from benchmark import COSTS, FAMILIES, POLICIES, DEGREES, SIZES, REPLICATES, original

LABEL = {'unit':'单位', 'degree':'度', 'native':'原流程基线', 'frozen':'原权重迁移',
         'm1':'M1', 'audc':'AUDC', 'cstar':'C*', 'baseline':'原基线'}
METRICS = ('audc','cstar')
COLORS = {'native':'#19364b','frozen':'#c07a18','m1':'#008674'}


def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def bootstrap(a,b):
    """a,b: [stratum,20,metric]. Share indices for both policies and both metrics."""
    rng = np.random.default_rng(41291)
    samples = np.zeros((4000,2),dtype=float)
    den = np.zeros_like(samples)
    for x,y in zip(a,b):
        idx = rng.integers(0,REPLICATES,(4000,REPLICATES))
        samples += x[idx].sum(1)
        den += y[idx].sum(1)
    return np.quantile(100*(samples/den-1),[.025,.975],axis=0)


def compare(a,b,kind,cost,ref,suite):
    lo,hi = bootstrap(a,b)
    x,y = a.mean((0,1)),b.mean((0,1))
    for i,m in enumerate(METRICS):
        diff = a[...,i]-b[...,i]
        yield dict(suite=suite,family=kind,cost=cost,reference=ref,metric=m,graphs=diff.size,
                   baseline=y[i],m1=x[i],change_pct=100*(x[i]/y[i]-1),low95=lo[i],high95=hi[i],
                   wins=int((diff < -1e-7).sum()),ties=int((abs(diff)<=1e-7).sum()),
                   losses=int((diff>1e-7).sum()))


def read_scores(path,digest):
    with np.load(path,allow_pickle=False) as z:
        assert z['checkpoint'] == digest
        r,c,a = z['ranks'].astype(float),z['costs'].astype(float),z['actions']
        initial = r[0].clip(min=1)
        scores = np.stack([(c*r[1:]).sum(0)/initial,(c*(r[:-1]**2>initial)).sum(0)],axis=1)
        np.testing.assert_allclose(z['scores'],scores,rtol=2e-6,atol=1e-7)
        assert scores.shape == (REPLICATES,2)
        if 'live' in z:
            live = z['live']
            steps = (a>=0).sum(0)
            return scores,dict(initial_lmcc=r[0].mean(),initial_live=live[0].mean(),
                               actions=steps.mean(),cascaded=(live[0]-live[-1]-steps).mean(),
                               final_live=live[-1].mean())
        return scores,{}


def aggregate(run,audit):
    hashes = {(d['kind'],d['cost']):d['sha256'] for d in audit['checkpoints'] if d['label']=='best'}
    groups,comparisons,comm,transfer = [],[],{},{}
    for kind,cost in product(FAMILIES,COSTS):
        for p in POLICIES:
            data = []
            for n,k in product(SIZES,DEGREES):
                path = run/'communication'/f'{kind}_{n}_{k}_{cost}_{p}.npz'
                scores,more = read_scores(path,hashes[kind if p=='m1' else 'baseline',cost])
                data.append(scores)
                groups.append(dict(family=kind,cost=cost,policy=p,n=n,k=k,graphs=len(scores),
                                   audc=scores[:,0].mean(),cstar=scores[:,1].mean(),**more))
            comm[kind,cost,p] = np.stack(data)
        for ref in ['native','frozen']:
            comparisons.extend(compare(comm[kind,cost,'m1'],comm[kind,cost,ref],
                                       kind,cost,ref,'communication'))
    for cost in COSTS:
        for name in ['baseline',*FAMILIES]:
            transfer[cost,name] = np.stack([
                read_scores(run/'transfer'/f'{f}_{n}_{cost}_{name}.npz',hashes[name,cost])[0]
                for f,n in product(original.FAMILIES,SIZES)])
        for kind in FAMILIES:
            comparisons.extend(compare(transfer[cost,kind],transfer[cost,'baseline'],
                                       kind,cost,'baseline','original'))
    write_csv(run/'comparison.csv',comparisons)
    write_csv(run/'groups.csv',groups)
    return comm,transfer,comparisons


def chart(run,comm,logs):
    plt.rcParams.update({'font.size':10,'text.color':'#183749','axes.labelcolor':'#183749',
                         'axes.spines.top':False,'axes.spines.right':False,
                         'axes.spines.left':False,'axes.edgecolor':'#bbccd4',
                         'xtick.color':'#475e6b','ytick.color':'#475e6b'})
    fig,axes = plt.subplots(2,2,figsize=(11,6.6),sharex=True,sharey=True)
    for ax,(kind,cost) in zip(axes.flat,product(FAMILIES,COSTS)):
        ax.set_title(f'RGG–{kind.upper()}   /   {cost} cost',loc='left',weight='bold',fontsize=12)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e3eaee')
        for p,name,marker in [('native','Original baseline','o'),('frozen','Transferred weights','^'),
                              ('m1','M1 retrained','s')]:
            y = comm[kind,cost,p].reshape(6,3,20,2)[...,0].mean((1,2))
            ax.plot(range(6),y,label=name,color=COLORS[p],marker=marker,ms=5,lw=2,
                    linestyle='--' if p=='frozen' else '-')
        ax.set_xticks(range(6),labels=SIZES)
        ax.tick_params(length=0,pad=6)
    axes[0,0].set_ylim(0,1.10*max(a.reshape(6,3,20,2)[...,0].mean((1,2)).max() for a in comm.values()))
    fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=3,loc='upper center',frameon=False)
    fig.supylabel('Mean AUDC   ·   lower is better',fontsize=11,x=.016)
    fig.supxlabel('Devices per graph',fontsize=11,y=.02)
    fig.tight_layout(rect=(.035,.045,1,.94),h_pad=2)
    fig.savefig(run/'by_size.png',dpi=170)
    plt.close(fig)
    fig,axes = plt.subplots(1,2,figsize=(11,3.7))
    for ax,cost in zip(axes,COSTS):
        ax.set_title(cost.capitalize()+' cost',loc='left',weight='bold')
        for kind,color in zip(FAMILIES,['#027f73','#674bad']):
            rows = logs[kind,cost]
            x = [d['update']/1000 for d in rows]
            y = [d['val_audc'] for d in rows]
            i = int(np.argmin(y))
            ax.plot(x,y,color=color,label='RGG–'+kind.upper(),lw=1.8)
            ax.scatter([x[i]],[y[i]],s=44,color=color,zorder=3,edgecolor='white')
        ax.set_xlabel('Updates (thousands)')
        ax.grid(axis='y',color='#e3eaee')
        ax.legend(frameon=False)
    axes[0].set_ylabel('Validation AUDC')
    fig.tight_layout()
    fig.savefig(run/'training.png',dpi=170)
    plt.close(fig)


def report(run):
    audit = json.loads((run/'audit.json').read_text())
    assert audit['trajectories'] == 4320
    comm,transfer,comparisons = aggregate(run,audit)
    logs = {(kind,cost):[json.loads(s) for s in (run/kind/cost/'train.jsonl').read_text().splitlines()]
            for kind,cost in product(FAMILIES,COSTS)}
    chart(run,comm,logs)
    total = sum(logs[k,'degree'][-1]['seconds'] for k in FAMILIES)
    updates = [rows[-1]['update'] for rows in logs.values()]
    budget_text = (f'每个模型完成 {updates[0]:,} 次更新。' if len(set(updates))==1 else
                   '各模型因时间预算完成的更新次数不同，详见训练表。')
    if updates != [100000]*4:
        budget_text += '原基线每个模型训练了 100,000 步，本轮受总时限约束，训练量与原基线不同。'
    gpu = np.loadtxt(run/'gpu.csv',delimiter=',',skiprows=1,usecols=[1,3],ndmin=2)
    lines = ['# 控制—数据双层通信网络的拆解实验','',
             '四个模型均从头训练，每个模型有 **7,925 个可训练参数**，与本地 MultiDismantler 精简基线一致。'
             + budget_text + '训练进程合计用时 %.1f 分钟。'%(total/60),'',
             f'训练期间每 5 秒采样整卡状态，共 {len(gpu):,} 次，平均 GPU 利用率 {gpu[:,0].mean():.1f}%，'
             f'中位数 {np.median(gpu[:,0]):.0f}%，峰值占用 {int(gpu[:,1].max()):,} MiB。'
             '整卡采样含同时进行的评估。','',
             '## 同一批通信网络上的结果','',
             '每种数据层各 360 张新图，两种成本共用测试图。下表按图等权平均。'
             'AUDC 衡量整个拆解过程，C* 衡量首次达到阈值的累计成本，均越低越好。'
             '变化率按 M1 均值除以对照均值后减 1 计算，负数表示 M1 更好。','']
    def changes(ref):
        return [d['change_pct'] for d in comparisons if d['reference']==ref and d['metric']=='audc']
    native, frozen = changes('native'), changes('frozen')
    if min(native)>0 and max(frozen)<0:
        lines += [f'**主要结果**　与原流程相比，M1 的平均 AUDC 高 {min(native):.2f}% 至 {max(native):.2f}%。'
                  f'在同一套新环境中，重训使 AUDC 比直接使用原权重低 {-max(frozen):.2f}% 至 {-min(frozen):.2f}%。'
                  '两组比较回答的问题不同，分别反映完整流程差异和更换环境后重训的效果。','']
    gaps = [(comm[k,c,'m1']-comm[k,c,'native'])[:,:,0].reshape(6,3,20).mean((0,2))
            for k,c in product(FAMILIES,COSTS)]
    if all(g[0]>0 and g[0]>max(g[1:]) for g in gaps):
        lines += ['**差距集中在稀疏图。** 四组中，目标平均度为 4 时的 AUDC 绝对差距都最大。'
                  '原流程在决策前利用互连分量筛选候选节点，M1 保留所有在两层均有邻居的设备。'
                  '在稀疏图上，许多存活设备处于最大互连分量之外。详见下文的单步统计。'
                  '本轮同时改变了图分布、权重和失效机制，无法将差距单独归因于某一个改动。','']
    for ref in ['native','frozen']:
        title = '1. 与原流程基线比较' if ref=='native' else '2. 在新环境中与直接迁移的原权重比较'
        details = ('原流程基线使用原检查点、二值拓扑和互连分量剪边决策。将其序列放入通信环境逐步回放，'
                   '与 M1 采用相同的计费和终止规则。此项衡量整体替换模块一后的表现。' if ref=='native' else
                   '把原检查点直接接入 M1 环境。两者使用相同的加权观测和候选规则，'
                   '此项衡量更换环境后重新训练带来的增益或损失。')
        lines += ['### '+title,'',details,'',
                  '|数据层|成本|指标|'+LABEL[ref]+'|M1|相对变化|配对 95% 区间|M1 胜 / 平 / 负|',
                  '|---|---|---|---:|---:|---:|---:|---:|']
        for row in comparisons:
            if row['reference'] != ref:
                continue
            d = row
            lines.append(f"|{d['family'].upper()}|{LABEL[d['cost']]}|{LABEL[d['metric']]}|"
                         f"{d['baseline']:.5f}|{d['m1']:.5f}|{d['change_pct']:+.2f}%|"
                         f"[{d['low95']:+.2f}%, {d['high95']:+.2f}%]|"
                         f"{d['wins']} / {d['ties']} / {d['losses']}|")
        lines.append('')
    lines += ['![各规模 AUDC](by_size.png)','',
              '每个点为同一规模 3 个目标度各 20 张图的平均值。原流程基线为深蓝线，'
              '原权重迁移为橙色虚线，M1 为绿色线。','',
              '### 按目标平均度拆分','',
              '每格给出 AUDC，每行包含 6 个规模共 120 张图。BA 的 m 分别为 2、3、4，'
              '有限规模下实际平均度为 2m(N−m)/N。','',
              '|数据层|成本|目标度|原流程基线|原权重迁移|M1|相对原流程|',
              '|---|---|---:|---:|---:|---:|---:|']
    for kind,cost in product(FAMILIES,COSTS):
        for i,k in enumerate(DEGREES):
            b,f,m = [comm[kind,cost,p][i::3,:,0].mean() for p in ['native','frozen','m1']]
            lines.append(f'|{kind.upper()}|{LABEL[cost]}|{k}|{b:.5f}|{f:.5f}|{m:.5f}|{100*(m/b-1):+.2f}%|')
    diag = diagnostics(run)
    write_csv(run/'plateaus.csv',diag)
    lines += ['','### 哪些操作没有立即缩小 LMCC','',
              '按图统计主动操作后 LMCC 不变的比例，再对有操作的图等权取平均。'
              '首列比例为初始 LMCC 大小与存活设备数之比。'
              '多次操作可能共同促成后续拆解，因此单步 LMCC 不变不足以判断操作无效。','',
              '|数据层|成本|目标度|初始 LMCC 占比|原流程不变率|迁移不变率|M1 不变率|',
              '|---|---|---:|---:|---:|---:|---:|']
    for kind,cost,k in product(FAMILIES,COSTS,DEGREES):
        subset = {d['policy']:d for d in diag if (d['family'],d['cost'],d['k'])==(kind,cost,k)}
        shares = [row['initial_lmcc_over_live'] for row in subset.values()]
        assert max(shares) == min(shares)
        line = '|'.join(f"{subset[p]['mean_flat_fraction']:.1%}" for p in ['native','frozen','m1'])
        lines.append(f'|{kind.upper()}|{LABEL[cost]}|{k}|{shares[0]:.1%}|{line}|')
    lines += ['','## 原基线测试集回测','',
              '回到原始二值图和原有级联规则，将 M1 的权重分别代入原推理代码。'
              '360 张原始合成图逐图复测，基线结果与原存档在容差内一致。'
              '这组数据检验跨环境迁移能力，单独统计。','',
              '|成本|指标|原基线|ER 训练|变化|BA 训练|变化|','|---|---|---:|---:|---:|---:|---:|']
    for cost in COSTS:
        for i,metric in enumerate(METRICS):
            b,e,a = [transfer[cost,name][...,i].mean() for name in ['baseline',*FAMILIES]]
            lines.append(f'|{LABEL[cost]}|{LABEL[metric]}|{b:.5f}|{e:.5f}|{100*(e/b-1):+.2f}%|'
                         f'{a:.5f}|{100*(a/b-1):+.2f}%|')
    real_rows = []
    hashes = {(d['kind'],d['cost']):d['sha256'] for d in audit['checkpoints'] if d['label']=='best'}
    lines += ['', '### 原基线收录的 8 张真实图', '',
              '每格依次为 AUDC / C*，每张图只有一个样本。沿用原环境与选层，单独展示跨任务迁移。']
    for cost in COSTS:
        lines += ['', '#### '+LABEL[cost]+'成本','',
                  '|网络|节点数|原基线|ER 训练|BA 训练|','|---|---:|---:|---:|---:|']
        for dataset,(_,n,_) in original.REAL.items():
            cells = []
            for name in ['baseline',*FAMILIES]:
                path = run/'real'/f'{dataset}_{n}_{cost}_{name}.npz'
                with np.load(path,allow_pickle=False) as z:
                    assert z['checkpoint'] == hashes[name,cost]
                    a,c = z['scores'][0]
                    steps = int((z['actions']>=0).sum())
                    assert np.isfinite(a+c) and z['ranks'][-1,0] <= 1
                cells.append(f'{a:.5f} / {c:.5f}')
                real_rows.append(dict(dataset=dataset,n=n,cost=cost,training=name,
                                      audc=a,cstar=c,actions=steps))
            lines.append(f'|{dataset}|{n:,}|'+ '|'.join(cells)+'|')
    write_csv(run/'real.csv',real_rows)
    lines += ['','## 训练与选模','',
              '|数据层|成本|更新次数|回合数|入池转移|最佳步数|验证 AUDC|峰值显存 MiB|',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    for (kind,cost),rows in logs.items():
        best = min(rows,key=lambda d:d['val_audc'])
        last = rows[-1]
        lines.append(f"|{kind.upper()}|{LABEL[cost]}|{last['update']:,}|{last['episodes']:,}|"
                     f"{last['transitions']:,}|{best['update']:,}|{best['val_audc']:.5f}|"
                     f"{max(d['peak_MiB'] for d in rows):,}|")
    lines += ['','![验证集 AUDC 曲线](training.png)','',
              '圆点为各自 512 张固定验证图上的最低平均 AUDC。验证图与测试图分开生成。'
              '每次训练仅用一个种子 2026。嵌入维度 32，层内聚合 3 轮，MLP 隐藏层 16，层级注意力隐藏层 64。'
              '每批 768 条，回放容量 100,000，目标网络每 1,000 步同步。'
              '采用与基线相同的 5 步 DQN、Adam 学习率 0.0001 和图重构系数 0.001。','',
              '## 建模与核验','',
              '- 控制层在单位正方形内均匀采样坐标，按 N 和目标度校准半径 R。'
              '对 d ≤ R 的不同设备赋权 1 / (1 + (d/R)²)。数据层为 ER 或 BA 逻辑连接。'
              '初始孤立设备免费清理，每次主动移除后两层同步删除所有任一层度为零的设备至稳定。'
              'LMCC 只用于评估与终止。原图 N 和两层原始拓扑度用于计费。','',
              '- 测试规模为 32、64、128、256、512、1024。每个规模和目标度组合有 20 张图。'
              '按该组合分层做 4,000 次配对自助抽样，报告 95% 百分位区间。'
              '单图指标绝对差不超过 10⁻⁷ 计平局。区间只反映测试图的抽样波动，未覆盖重新训练的种子波动。','',
              f"- 独立 CPU 程序逐步核查了 {audit['trajectories']:,} 条通信轨迹、{audit['actions']:,} 次主动操作。"
              f"重算两项指标的最大绝对误差为 {audit['max_absolute_error']:.2e}。"
              '模型源码与基线逐字节相同，12 份最佳和末步检查点全部通过严格加载与参数检查。','',
              '详细建模假设及复现方法见 [README](../../README.md)。'
              '可下载 [比较表](comparison.csv)、[各组合明细](groups.csv) 和 [核验记录](audit.json)。']
    source = '\n'.join(lines)+'\n'
    (run/'REPORT.md').write_text(source)
    body = markdown.markdown(source,extensions=['tables'])
    for img in ['by_size.png','training.png']:
        data = base64.b64encode((run/img).read_bytes()).decode()
        body = body.replace(f'src="{img}"',f'src="data:image/png;base64,{data}"')
    html = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>控制—数据双层网络实验</title><style>
body{max-width:1040px;margin:4vw auto;padding:0 20px 50px;color:#19394d;font:16px/1.75 system-ui,sans-serif}
h1,h2,h3{line-height:1.35}h2{border-top:2px solid #b3d5d0;margin-top:38px;padding-top:22px}
h3,a{color:#067769}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
td,th{padding:7px 9px;border-bottom:1px solid #e0e9ed;white-space:nowrap}
th{background:#e9f5f2}tr:nth-child(even){background:#f6f9fb}img{max-width:100%}
@media(max-width:800px){table{display:block;overflow:auto;font-size:14px}}
@media print{body{font-size:12px}table,img{break-inside:avoid}h2,h3{break-after:avoid}}
</style><body>'''+body+'</body></html>'
    (run/'REPORT.html').write_text(html)
    print(run/'REPORT.md')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=Path('runs/main'))
    report(parser.parse_args().run)
