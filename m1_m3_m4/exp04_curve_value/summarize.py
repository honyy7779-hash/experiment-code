"""Plot the directly comparable greedy scores alongside on-policy forecasts."""
from pathlib import Path
import argparse,csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from curve_policy import HERE, ROOT, PREV, MODULE, SEEDS, sha
from analyze_curve import write


def run(root):
    score=list(csv.DictReader((root/'paired.csv').open()))
    fig,axes=plt.subplots(1,3,figsize=(13.5,4.35),constrained_layout=True)
    stats=[]
    for j,g in enumerate(['E','direct','monotone']):
        arr=[np.load(root/f'forecast_{g}_{s}.npz') for s in SEEDS]
        y=np.stack([a['actual'].mean(0) for a in arr])
        assert y.shape==(3,512,50)
        value=np.stack([a['value'] for a in arr])
        n0=np.stack([a['n0'] for a in arr])
        err=value+y.sum(2)/n0
        row=dict(group=g,value_rmse=np.sqrt(np.mean(err**2)),value_bias=err.mean(),
                 curve_rmse='',rising_curves='',step1_mae='',step5_mae='',step10_mae='')
        if j:
            p=np.stack([a['forecast'] for a in arr])
            row.update(curve_rmse=np.sqrt(np.mean((p-y)**2)),
                       rising_curves=int((np.diff(p,axis=2)>1.e-6).any(2).sum()),
                       **{f'step{k}_mae':np.abs(p[:,:,k-1]-y[:,:,k-1]).mean() for k in [1,5,10]})
            ax=axes[j-1]
            for z,label,col,style in [(y,'Sampled mean','#475569','-'),(p,'Critic forecast','#007d70' if j==2 else '#99542b','--')]:
                mu=np.r_[1.,z.mean((0,1))]
                ax.plot(range(51),mu,ls=style,color=col,label=label,lw=2)
            ax.set(xlim=(0,25),ylim=(-.02,1.04),xlabel='Future removals',ylabel='Retained function',
                   title=['Direct curve','Monotone loss distribution'][j-1])
            ax.legend(frameon=False)
        stats.append(row)
    write(root/'forecast_summary.csv',stats)
    print(stats)
    ax=axes[2]
    for idx,g in enumerate(['direct','monotone']):
        for j,tag in enumerate(['best','last']):
            r=next(r for r in score if r['group']==g and r['control']=='E' and r['subset']=='all' and r['checkpoint']==tag)
            v,lo,hi=map(float,[r['reduction_pct'],r['ci_low'],r['ci_high']])
            col=['#99542b','#007d70'][idx]
            ax.errorbar(v,idx+(j-.5)*.22,xerr=[[v-lo],[hi-v]],fmt='o' if j==0 else 's',
                        color=col,mfc=col if j==0 else 'white',capsize=4)
    ax.axvline(0,ls='--',color='gray',lw=1)
    ax.set(yticks=[0,1],yticklabels=['Direct','Monotone'],ylim=(1.6,-.55),
           xlabel='RCF reduction vs E (%)',title='Greedy policy, 95% graph intervals')
    ax.plot([],[],'o',color='#475569',label='Validation choice')
    ax.plot([],[],'s',color='#475569',mfc='white',label='Last update')
    ax.legend(loc='lower center',frameon=False,fontsize=8,ncol=2)
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.16)
    fig.savefig(root/'comparison.png',dpi=160)
    plt.close(fig)
    src=list(HERE.glob('*.py'))+[MODULE/'curve.py',PREV/'runs/main/sha256.json']
    for ext in ('*.csv','*.npz','*.jsonl','*.pt','config.json'):
        src.extend(p.resolve() for p in root.rglob(ext))
    manifest={str(p.relative_to(ROOT)):sha(p) for p in src}
    dest=root/'sha256.json'
    if dest.exists():
        assert manifest==json.loads(dest.read_text())
    else:
        dest.write_text(json.dumps(manifest,sort_keys=True,indent=2))
    print('Archive hashes:',len(manifest))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',nargs='?',default=Path('runs/main'),type=Path)
    run(p.parse_args().root)
