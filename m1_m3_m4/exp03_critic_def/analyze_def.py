"""Paired comparisons. Positive reductions indicate smaller RCF."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from features import SEEDS, FIELDS
from score_def import SETS, folder

PAIRS=[('D','B'),('E','B'),('F','B'),('E','D'),('F','E'),('F','D'),
       ('B','A'),('D','A'),('E','A'),('F','A')]


def write(file,rows):
    with file.open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run(root):
    curves={}
    training=[]
    best_steps={}
    for group in FIELDS:
        curves[group]=[]
        for seed in SEEDS:
            path=folder(root,group,seed)
            hist=list(map(json.loads,(path/'train.jsonl').read_text().splitlines()))
            steps=[r['update'] for r in hist]
            assert steps==[250,500,1000,1500,2000,2500]
            best=min(hist,key=lambda r:r['rcf'])
            best_steps[group,seed]=best['update']
            curves[group].append([r['rcf'] for r in hist])
            training.append(dict(group=group,seed=seed,best_step=best['update'],best_val=best['rcf'],
                                 last_val=hist[-1]['rcf'],**{k:hist[-1][k] for k in
                                 ('episodes','transitions','seconds','peak_MiB')}))
    write(root/'training.csv',training)
    scores={}
    with (root/'scores.csv').open() as stream:
        for r in csv.DictReader(stream):
            group,tag,seed=r['group'],r['checkpoint'],int(r['seed'])
            assert int(r['update'])==(2500 if tag=='last' else best_steps[group,seed])
            d=scores.setdefault((group,tag,seed),{})
            idx=r['family'],int(r['N']),r['id']
            assert idx not in d
            d[idx]=float(r['rcf'])
    graphs=sorted((f,n,f'test_{n}_{f}_{j}') for f,n in SETS for j in range(200 if n<=50 else 100))
    assert len(scores)==30 and len(graphs)==1600
    assert all(sorted(d)==graphs for d in scores.values())
    families=np.array([g[0] for g in graphs])
    sizes=np.array([g[1] for g in graphs])
    masks={'all':np.ones(len(graphs),bool),'er':families=='er','ba':families=='ba'}
    masks.update({str(n):sizes==n for n in np.unique(sizes)})
    masks.update({f'{f}_{n}':(families==f)&(sizes==n) for f,n in SETS})
    rng=np.random.default_rng(42319)
    weights=np.zeros((4000,len(graphs)))
    for f,n in sorted(SETS):
        mask=masks[f'{f}_{n}']
        m=int(mask.sum())
        weights[:,mask]=rng.multinomial(m,np.ones(m)/m,size=len(weights))
    means,paired=[],[]
    for tag in ('best','last'):
        groups=list(FIELDS)
        z=np.array([[[scores[g,tag,s][i] for i in graphs] for s in SEEDS] for g in groups])
        assert np.isfinite(z).all() and z.min()>=0 and z.max()<=1
        for name,mask in masks.items():
            by_seed=z[:,:,mask].mean(2)
            by_graph=z[:,:,mask].mean(1)
            avg=by_seed.mean(1)
            draws=weights[:,mask]@by_graph.T
            for k,g in enumerate(groups):
                means.append(dict(checkpoint=tag,subset=name,group=g,graphs=int(mask.sum()),rcf=avg[k],
                                  **dict(zip(map(str,SEEDS),by_seed[k]))))
            for group,control in PAIRS:
                i,j=groups.index(group),groups.index(control)
                lo,hi=np.percentile(100*(1-draws[:,i]/draws[:,j]),[2.5,97.5])
                gain=100*(1-by_seed[i]/by_seed[j])
                loo=100*(1-(by_seed[i].sum()-by_seed[i])/(by_seed[j].sum()-by_seed[j]))
                paired.append(dict(checkpoint=tag,subset=name,group=group,control=control,rcf=avg[i],
                                   reference=avg[j],reduction_pct=100*(1-avg[i]/avg[j]),ci_low=lo,
                                   ci_high=hi,wins=int((gain>0).sum()),leave_one_min=loo.min(),
                                   leave_one_max=loo.max(),**dict(zip(map(str,SEEDS),gain))))
    write(root/'means.csv',means)
    write(root/'paired.csv',paired)
    for r in paired:
        if r['subset']=='all':
            print('{checkpoint} {group} vs {control} RCF {rcf:.7f} vs {reference:.7f}, reduction '
                  '{reduction_pct:+.3f}% [{ci_low:+.3f},{ci_high:+.3f}] wins {wins}/3'.format(**r))
    plot(root,paired,curves,steps)


def plot(root,paired,curves,steps):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4.3),constrained_layout=True)
    colors=['#697789','#123769','#b66121','#007d6e','#814484']
    labels=['A   Standard PPO','B   F','D   F + mismatch','E   D inputs + pair share','F   E inputs + layer means']
    for (g,curve),color,label in zip(curves.items(),colors,labels):
        axes[0].plot(steps,np.mean(curve,0),'o-',ms=3,color=color,label=label)
    axes[0].set(title='Validation RCF across three seeds',xlabel='Optimizer updates',xticks=steps,
                ylabel='Mean RCF  (lower is better)')
    axes[0].legend(frameon=False,fontsize=8)
    for idx,g in enumerate('DEF'):
        for j,tag in enumerate(('best','last')):
            r=next(r for r in paired if r['checkpoint']==tag and r['group']==g and
                   r['control']=='B' and r['subset']=='all')
            val=r['reduction_pct']
            y=idx-.13+j*.26
            axes[1].errorbar(val,y,xerr=[[val-r['ci_low']],[r['ci_high']-val]],capsize=4,
                             fmt='o' if not j else 's',color=colors[2+idx],
                             mfc=colors[2+idx] if not j else 'white',ms=6)
    axes[1].axvline(0,color='#777777',lw=1,linestyle='--')
    axes[1].set(yticks=[0,1,2],yticklabels=['D','E','F'],ylim=(2.6,-.6),
                xlabel='RCF reduction vs B (%)  (higher is better)',
                title='Test performance and 95% graph intervals')
    for m,label,c in [('o','Validation choice','#444444'),('s','Last update','white')]:
        axes[1].plot([],[],m,color='#444444',mfc=c,label=label)
    axes[1].legend(frameon=False,ncol=2,fontsize=8,loc='lower center')
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.15)
    fig.savefig(root/'comparison.png',dpi=165)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',nargs='?',type=Path,default=Path('runs/main'))
    run(parser.parse_args().root)
