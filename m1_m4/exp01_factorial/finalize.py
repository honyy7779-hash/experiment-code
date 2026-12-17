from pathlib import Path
import pandas as pd, json, numpy as np
import matplotlib.pyplot as plt
import torch

root=Path(__file__).resolve().parent
ev=root/'evaluation'
res=root/'results'
summary=pd.read_csv(ev/'summary_by_family_size.csv')
stats=pd.read_csv(ev/'statistical_tests.csv')
def row(g,l,f,scope='all'):
    return summary[(summary.exp_id==g)&(summary.checkpoint==l)&(summary.family==f)&(summary.scope.astype(str)==str(scope))].iloc[0]
def stat(a,b,m,f='uv',scope='all'):
    t=stats[(stats.checkpoint=='best')&(stats.family==f)&(stats.scope.astype(str)==str(scope))&(stats.metric==m)&(stats.comparison==f'{a}-{b}')]
    return None if not len(t) else t.iloc[0]
lines=['# 控制变量实验结果','', '同一测试清单按图逐一配对。负差表示前组指标更低。单训练种子 2026 的区间仅反映测试图抽样差异。']
audit=json.loads((root/'audit/runs.json').read_text())
for g in ['original','E00','E10','E01','E11']:
    if not (res/g/'seconds').exists():continue
    secs=int((res/g/'seconds').read_text())
    lines+=['',f'## {g}',f'单组墙钟 {secs//60}分{secs%60}秒。GPU 利用率均值 {audit[g]["gpu_mean_pct"]:.1f}%。']
    if g=='original': lines+=['最佳检查点来自 /root/experiments/ADualindex/MultiDismantler/runs/main/unit/best.pt，第 85,000 步。']
    else:
        c=torch.load(res/g/'best.pt',map_location='cpu',weights_only=True)
        lines += [f'最佳检查点第 {c["metrics"]["update"]} 步，验证选模指标 {c["metrics"]["val_objective"]:.5f}。']
    lines+=['','| 测试类型 | RCF | 等权 RCF | LMCC-AUDC | C*LMCC |','|---|---:|---:|---:|---:|']
    for f,name in [('er','ER'),('ba','BA'),('gmm','GMM'),('uv','ER+BA')]:
        r=row(g,'best',f)
        lines.append(f'| {name} | {r.RCF:.5f} | {r.RCF_pair:.5f} | {r.AUDC:.5f} | {r.Cstar:.5f} |')
    lines+=['','按 N 分层结果见 summary_by_family_size.csv。']
lines+=['','## 预定配对对比','', '| 对比 | 测试域 | RCF变化 | 等权RCF变化 | LMCC-AUDC变化 |','|---|---|---:|---:|---:|']
for a,b in [('E10','E00'),('E01','E00'),('E11','E10'),('E11','E01'),('E11','E00')]:
    if not (res/a/'seconds').exists() or not (res/b/'seconds').exists():continue
    cells=[]
    for m in ['RCF','RCF_pair','AUDC']:
        x=stat(a,b,m)
        cells.append('待组完成' if x is None else f'{x.relative_pct:+.2f}% [{x.CI_low:+.4f}, {x.CI_high:+.4f}]')
    lines.append(f'| {a}−{b} | ER+BA | '+' | '.join(cells)+' |')
lines+=['','百分比表示相对变化，方括号为绝对均值差的 95% 配对 bootstrap 区间。p 值来自 Wilcoxon 检验。p 值在各测试类型、规模、检查点和指标的预设对比内作 Holm 校正。']
(ev/'REPORT.md').write_text('\n'.join(lines)+'\n')
groups=[g for g in ['original','E00','E10','E01','E11'] if g in audit]
lines+=['','## 直接对比指定基线','', '| 组别 | RCF 变化 | ER 的 RCF 变化 | BA 的 RCF 变化 | 等权 RCF 变化 | AUDC 变化 |','|---|---:|---:|---:|---:|---:|']
for g in groups[1:]:
    vals=[stat(g,'original',m,f).relative_pct for m,f in [('RCF','uv'),('RCF','er'),('RCF','ba'),('RCF_pair','uv'),('AUDC','uv')]]
    lines.append('| '+g+' | '+' | '.join(f'{x:+.2f}%' for x in vals)+' |')
lines+=['','## 检查点与规模','', '| 组别 | 最佳 RCF | 末步 RCF | 最佳等权 RCF | 末步等权 RCF | 30–50 节点 RCF（最佳） | 100–200 节点 RCF（最佳） |','|---|---:|---:|---:|---:|---:|---:|']
for g in groups:
    x,y=[row(g,l,'uv') for l in ['best','last']]
    vals=[x.RCF,y.RCF,x.RCF_pair,y.RCF_pair,row(g,'best','uv','ID').RCF,row(g,'best','uv','OOD').RCF]
    lines.append('| '+g+' | '+' | '.join(f'{v:.6f}' for v in vals)+' |')
if len(groups)==5:
    lines+=['','## 交互收益','', '按 E10 + E01 − E00 − E11 计算。正值表示合并后超出两项单独降幅之和，负值表示合并降幅小于两项之和。','']
    t=stats.query("checkpoint=='best' and scope=='all' and family=='uv' and block=='interaction'")
    for _,v in t[t.metric.isin(['RCF','RCF_pair','AUDC'])].iterrows():
        lines.append(f'- {v.metric} 为 {v.delta:+.6f}，95% 区间为 [{v.CI_low:+.6f}, {v.CI_high:+.6f}]。')
if len(groups)==5:
    def pct(a,b,m,f='uv',ck='best'):
        return 100*(row(a,ck,f)[m]/row(b,ck,f)[m]-1)
    x=stat('E11','E10','RCF')
    lines[3:3]=['','## 主要发现','',
        f"- 按 1,600 张通信测试图，推荐保留 E10。相对原始权重，原 RCF 变化 {pct('E10','original','RCF'):+.2f}%，等权 RCF 变化 {pct('E10','original','RCF_pair'):+.2f}%，LMCC-AUDC 变化 {pct('E10','original','AUDC'):+.2f}%。BA 上的原 RCF 变化 {pct('E10','original','RCF','ba'):+.2f}%，需单独看待。",
        f"- 固定图库重训的 E00 比原基线的通信图 RCF 高 {pct('E00','original','RCF'):.2f}%。因此 E10 相对 E00 的降幅不能用作相对原基线的降幅。",
        f"- 加入模块四后，E11 相对 E10 的原 RCF 变化 {x.relative_pct:+.2f}%，均值差的 95% 区间为 [{x.CI_low:+.6f}, {x.CI_high:+.6f}]，Holm 校正 p={x.holm_p:.3f}。第 10 万步的变化是 {pct('E11','E10','RCF',ck='last'):+.2f}%。两种选模口径下均未发现稳定的平均收益。",
        f"- E11 相对 E10 的原 RCF 在 ER 上变化 {pct('E11','E10','RCF','er'):+.2f}%，BA 上变化 {pct('E11','E10','RCF','ba'):+.2f}%。等权 RCF 在两类图上分别变化 {pct('E11','E10','RCF_pair','er'):+.2f}% 和 {pct('E11','E10','RCF_pair','ba'):+.2f}%。新奖励消除了初始电导大小带来的直接权重差异，但尚无证据显示它改善了这两类图的平均等权表现。",
        '- 模块四对照是 LMCC 奖励与逐对归一化电导奖励的比较。没有单独训练旧电导奖励，不能用本轮结果断言归一化本身提高或降低了性能。']
    details=pd.read_csv(ev/'per_graph_metrics.csv').query("checkpoint=='best' and family!='gmm'")
    lines+=['','## 计算开销及动作统计','', 'GPU 事件的每步耗时按活跃图分摊后求和，再除以动作数。单位为毫秒，仅用于估计批处理开销。原权重补测与 E10 共享过 GPU。','',
        '| 组别 | 平均主动动作数 | 平均级联退出数 | C*F(0.1) | 单步推理 | 单步电导 |','|---|---:|---:|---:|---:|---:|']
    for g in groups:
        part=details[details.exp_id==g]
        steps=part.external_actions.sum()
        lines.append(f'| {g} | {part.external_actions.mean():.2f} | {part.cascade_removed.mean():.2f} | {part.Cstar_F_01.mean():.5f} | {part.inference_ms.sum()/steps:.4f} | {part.conductance_ms.sum()/steps:.4f} |')
lines+=['','## 实验口径','', '指定目录的原始权重是首要参照。E00 重训使用同一基线代码和固定图库，可与其他组做因素归因。E01 和 E11 的训练奖励按初始可达节点对逐对归一化，以原 RCF 选模。没有单独训练旧电导奖励版本。训练均保留原 LMCC 终止规则。','', '[实验说明](../README.md) · [调整记录](../deviations.md) · [逐图结果](per_graph_metrics.csv) · [按规模汇总](summary_by_family_size.csv) · [统计检验](statistical_tests.csv) · [运行审计](../audit/runs.json)','', '![通信图三项指标](results.png)','', '![同图配对散点](paired.png)']
(ev/'REPORT.md').write_text('\n'.join(lines)+'\n')
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False})
colors=['#667685','#93a4b3','#147e82','#b4672c','#3457a4']
fig,axes=plt.subplots(1,3,figsize=(13,3.8),layout='constrained')
for ax,m,title in zip(axes,['RCF','RCF_pair','AUDC'],['RCF','Pair-normalized RCF','LMCC-AUDC']):
    vals=[row(g,'best','uv')[m] for g in groups]
    y=np.arange(len(groups))
    ax.set_axisbelow(True)
    ax.grid(axis='x',alpha=.16)
    bars=ax.barh(y,vals,color=colors[:len(vals)],height=.65)
    ax.bar_label(bars,fmt='%.5f',padding=3,fontsize=9)
    ax.set_yticks(y,['Baseline']+groups[1:])
    ax.tick_params(axis='y',length=0)
    ax.set_xlim(0,max(vals)*1.28)
    ax.invert_yaxis()
    ax.set_title(title,loc='left',weight='bold',pad=10)
fig.suptitle('Communication networks   /   1,600 paired graphs   /   lower is better',fontsize=14,weight='bold')
fig.savefig(ev/'results.png',dpi=180)
plt.close(fig)
d=pd.read_csv(ev/'per_graph_metrics.csv')
d=d[(d.checkpoint=='best')&(d.family!='gmm')]
pairs=[(a,b) for a,b in [('E10','E00'),('E01','E00'),('E11','E10'),('E11','E01'),('E11','E00'),('E11','original')] if a in groups and b in groups]
fig,axes=plt.subplots(2,3,figsize=(11,7),layout='constrained')
for ax in axes.flat:ax.set_visible(False)
for ax,(a,b) in zip(axes.flat,pairs):
    ax.set_visible(True)
    limit=d.RCF.max()*1.04
    ax.plot([0,limit],[0,limit],color='#999999',lw=.8,ls='--')
    for f,color in [('er','#187975'),('ba','#af5728')]:
        part=d[d.family==f].pivot(index='graph_id',columns='exp_id',values='RCF')
        ax.scatter(part[b],part[a],s=5,alpha=.32,linewidth=0,label=f.upper(),c=color)
    ax.set_xlabel(b+' RCF')
    ax.set_ylabel(a+' RCF')
    ax.set_aspect('equal')
    ax.set_xlim(0,limit)
    ax.set_ylim(0,limit)
    ax.grid(alpha=.14)
    ax.legend(loc='upper left',frameon=False)
fig.suptitle('Paired RCF   /   each dot is one graph   /   below the line favors the vertical axis')
fig.savefig(ev/'paired.png',dpi=155)
plt.close(fig)
