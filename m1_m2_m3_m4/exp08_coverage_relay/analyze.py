"""Stratified graph-paired RCF, with training seeds reported separately."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from policy import GROUPS, SEEDS
from policy import SETS
from structure import write
from status import history

PAIRS=[(g,'A') for g in GROUPS if g!='A']+[
    ('C','B'),('D','B'),('E','B'),('E','D'),('E','C'),
    ('F','B'),('G','B'),('F','G'),('C','F'),('C','G'),('F','E'),
    ('Q','C'),('Q','E'),('BQ','B'),('BQ','Q'),('CQ','C'),('CQ','BQ'),
    ('CQ','Q'),('CQ','E'),('CQ','F'),('Local','UnitLocal'),('Local','Q'),
    ('Local','CQ'),('UnitLocal','Q'),('UnitLocal','CQ'),('UnitLocal','E')]

# Difference in differences on the RCF scale. Positive means extra joint benefit.
FACTORS={'coverage_content':('B','C','D','E'),
         'control_data':('B','F','G','C'),
         'coverage_relay':('B','C','BQ','CQ')}

def rows(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def read_scores(root,groups):
    ids=sorted((f,n,f'dev_{n}_{f}_{i}') for f,n in SETS for i in range(200 if n<=50 else 100))
    scores,logs,train={},{},[]
    for g in groups:
        for s in SEEDS:
            folder=root/g/str(s)
            cfg=json.loads((folder/'config.json').read_text())
            h=history(root,g,s)
            logs[g,s]=h
            best=min(h,key=lambda r:r['rcf'])
            train.append(dict(group=g,seed=s,params=cfg["parameters"],active_params=10005 if g in ("Local","UnitLocal") else cfg["parameters"],best_step=best['update'],
                              best_val=best['rcf'],last_val=h[-1]['rcf'],updates=h[-1]['update'],
                              **{k:h[-1][k] for k in ('seconds','episodes','transitions','peak_MiB')}))
    write(root/'training.csv',train)
    for r in rows(root/'scores.csv'):
        g,s,t=r['group'],int(r['seed']),r['checkpoint']
        h=logs[g,s]
        assert int(r['update'])==(min(h,key=lambda v:v['rcf']) if t=='best' else h[-1])['update']
        ix=r['family'],int(r['N']),r['id']
        table=scores.setdefault((g,s,t),{})
        assert ix not in table
        table[ix]=float(r['rcf'])
    assert len(scores)==len(groups)*6 and all(sorted(d)==ids for d in scores.values())
    arrays={t:np.array([[[scores[g,s,t][ix] for ix in ids] for s in SEEDS] for g in groups])
            for t in ('best','last')}
    return ids,arrays


def analyze(root,groups):
    ids,arrays=read_scores(root,groups)
    fam=np.array([x[0] for x in ids])
    size=np.array([x[1] for x in ids])
    masks=dict(all=size>0,er=fam=='er',ba=fam=='ba',within=size<=50,extrapolation=size>50)
    masks.update({str(n):size==n for n in np.unique(size)})
    rng=np.random.default_rng(60641)
    w=np.zeros((4000,len(ids)))
    for f,n in sorted(SETS):
        mask=(fam==f)&(size==n)
        masks[f'{f}_{n}']=mask
        m=mask.sum()
        w[:,mask]=rng.multinomial(m,np.ones(m)/m,size=len(w))
    means,contrasts,effects=[],[],[]
    for tag,z in arrays.items():
        assert np.isfinite(z).all() and z.min()>=0 and z.max()<=1
        for subset,mask in masks.items():
            seed=z[:,:,mask].mean(2)
            mean=seed.mean(1)
            boot=z[:,:,mask].mean(1)@w[:,mask].T/mask.sum()
            for i,g in enumerate(groups):
                means.append(dict(checkpoint=tag,subset=subset,group=g,graphs=mask.sum(),
                                  rcf=mean[i],**dict(zip(map(str,SEEDS),seed[i]))))
            for design,cells in FACTORS.items():
                if not set(cells).issubset(groups):
                    continue
                a,b,c,d=[groups.index(k) for k in cells]
                for label,weights in [('first',[-1.,1.,-1.,1.]),('second',[-1.,-1.,1.,1.]),
                                      ('interaction',[1.,-1.,-1.,1.])]:
                    coeff=-np.array(weights)/(1 if label=='interaction' else 2)
                    values=coeff@seed[[a,b,c,d]]
                    lo,hi=np.percentile(coeff@boot[[a,b,c,d]],[2.5,97.5])
                    effects.append(dict(checkpoint=tag,subset=subset,design=design,term=label,
                                        reduction=values.mean(),lo=lo,hi=hi,**dict(zip(map(str,SEEDS),values))))
            for g,base in PAIRS:
                if g not in groups or base not in groups:
                    continue
                i,j=groups.index(g),groups.index(base)
                gain=100*(1-seed[i]/seed[j])
                lo,hi=np.percentile(100*(1-boot[i]/boot[j]),[2.5,97.5])
                delta=(z[j][:,mask]-z[i][:,mask]).mean(0)
                contrasts.append(dict(checkpoint=tag,subset=subset,group=g,control=base,
                                     graph_wins=int((delta>1e-12).sum()),ties=int((abs(delta)<=1e-12).sum()),
                                     graphs=int(mask.sum()),
                                     reduction_pct=100*(1-mean[i]/mean[j]),ci_low=lo,ci_high=hi,
                                     wins=(gain>0).sum(),**dict(zip(map(str,SEEDS),gain))))
    if effects:
        write(root/'factorial.csv',effects)
    write(root/'means.csv',means)
    write(root/'paired.csv',contrasts)
    main=[r for r in contrasts if r['checkpoint']=='best' and r['subset']=='all']
    for r in main:
        print('{group} vs {control} {reduction_pct:+.3f}% [{ci_low:+.3f}, {ci_high:+.3f}] {wins}/3'.format(**r))
    if tuple(groups)==GROUPS:
        plot(root,groups,main,means)


def plot(root,groups,main,means):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig,axes=plt.subplots(1,2,figsize=(12,7.1),layout='constrained')
    labels=['A    Original MGNN','B    One hop (R0)','C    Coverage only','D    Content only',
            'E    Both (R0h)','F    Control coverage','G    Data coverage','Q    Relay only',
            'BQ    R0 + relay','CQ    Coverage + relay','UnitLocal    Binary paths','Local    Weighted paths']
    colors=['#526579']+['#176B86']*4+['#6d6199']*2+['#B15D34']*3+['#338572']*2
    for i,g in enumerate(groups):
        r=next(x for x in means if (x['group'],x['subset'],x['checkpoint'])==(g,'all','best'))
        v=[r[str(s)] for s in SEEDS]
        axes[0].plot([min(v),max(v)],[i]*2,color=colors[i],alpha=.5)
        axes[0].scatter(v,[i]*3,color=colors[i],s=26,alpha=.6)
        axes[0].scatter(r['rcf'],i,marker='D',color=colors[i],s=58,edgecolor='white',zorder=3)
    axes[0].set(yticks=range(len(labels)),yticklabels=labels,title='Development RCF by training seed',
                xlabel='Lower is better    /    diamond = mean')
    pairs=[('C','B'),('D','B'),('E','C'),('F','B'),('G','B'),('C','F'),
           ('Q','A'),('BQ','B'),('CQ','C'),('CQ','BQ'),('UnitLocal','CQ'),('Local','UnitLocal')]
    for i,(g,b) in enumerate(pairs):
        r=next(x for x in main if (x['group'],x['control'])==(g,b))
        x=r['reduction_pct']
        axes[1].errorbar(x,i,xerr=[[x-r['ci_low']],[r['ci_high']-x]],fmt='o',capsize=4,
                         color=colors[groups.index(g)])
    axes[1].axvline(0,color='#7d8f99',ls='--',lw=1)
    axes[1].xaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=1))
    axes[1].set(yticks=range(len(pairs)),yticklabels=[f'{g} vs {b}' for g,b in pairs],
                title='Paired RCF reduction',xlabel='Positive is better    /    95% graph intervals')
    for ax in axes:
        ax.invert_yaxis()
        ax.grid(axis='x',alpha=.2)
        ax.spines[['left','top','right']].set_visible(False)
        ax.tick_params(axis='y',length=0,pad=8)
        ax.margins(x=.08,y=.10)
    fig.savefig(root/'comparison.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,nargs='?',default=Path('runs/main'))
    root=p.parse_args().root
    analyze(root,GROUPS)
