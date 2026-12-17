"""Recompute paired effects using only fully evaluated runs. No test-time selection."""
from pathlib import Path
import numpy as np
import pandas as pd
import json
from scipy.stats import wilcoxon, rankdata
from itertools import product
from threadpoolctl import threadpool_limits

root=Path(__file__).resolve().parent
result=root/'results'
out=root/'evaluation'
out.mkdir(exist_ok=True)
groups=['original','E00','E10','E01','E11']
metrics=['RCF','RCF_pair','AUDC','Cstar','Cf01','actions','structural_actions','RCF_prefix','cascade']
pairs=[('E10','E00'),('E01','E00'),('E11','E10'),('E11','E01'),('E11','E00')]
labels=['best','last']
def load():
    available=[g for g in groups if (result/g/'seconds').exists()]
    dfs=[]
    for label,g in product(labels,available):
        source=(root/'supplement'/g if g=='original' and (root/'supplement'/g/'verified').exists() else result/g)
        df=pd.read_csv(source/label/'metrics.csv')
        assert len(df)==2400 and df.id.is_unique and np.isfinite(df[metrics]).all().all()
        if dfs: assert df[['id','family','N','N0']].equals(dfs[0][['id','family','N','N0']])
        dfs.append(df.assign(exp_id=g,checkpoint=label,model_seed=2026))
    df=pd.concat(dfs,ignore_index=True)
    df['split']=np.where(df.N<=50,'ID','OOD')
    df['data_layer_type']=df.family.str.upper()
    degrees=out/'degrees.csv'
    if degrees.exists(): df=df.merge(pd.read_csv(degrees),on='id',how='left',validate='m:1',sort=False)
    from timing import timing
    timing()
    if (out/'timing.csv').exists():
        df=df.merge(pd.read_csv(out/'timing.csv'),on=['id','exp_id','checkpoint'],how='left',validate='1:1',sort=False)
    df.rename(columns=dict(id='graph_id',AUDC='LMCC_AUDC',Cstar='Cstar_LMCC',Cf01='Cstar_F_01',
                           actions='external_actions',cascade='cascade_removed')).to_csv(out/'per_graph_metrics.csv',index=False)
    return available,df

def summaries(df):
    records=[]
    for (g,l),d in df.groupby(['exp_id','checkpoint']):
        for family in ['uv','er','ba','gmm']:
            x=d[d.family!='gmm'] if family=='uv' else d[d.family==family]
            for scope in ['all','ID','OOD',30,40,50,100,200]:
                z=x if scope=='all' else x[x.split==scope] if isinstance(scope,str) else x[x.N==scope]
                record=dict(exp_id=g,checkpoint=l,family=family,scope=scope,n=len(z))
                for m in metrics:
                    record[m]=z[m].mean()
                    record[m+'_std']=z[m].std()
                record['positive_after_lmcc']=(z.actions>z.structural_actions).mean()
                records.append(record)
    table=pd.DataFrame(records)
    table.to_csv(out/'summary_by_family_size.csv',index=False)
    print(table.query('family=="uv" and scope=="all"')[['exp_id','checkpoint','RCF','AUDC','Cstar','Cf01','actions']].to_string(index=False))
    return table

def holm(p):
    p=np.asarray(p)
    ix=p.argsort()
    corrected=np.empty_like(p)
    corrected[ix]=np.minimum(1,np.maximum.accumulate(p[ix]*np.arange(len(p),0,-1)))
    return corrected

def stats(available,df):
    # Reuse the same graph draws within a family-size stratum for all policies.
    rng=np.random.default_rng(20261216)
    width=10000
    measured=['RCF','RCF_pair','AUDC','Cstar','Cf01','actions']
    data=np.stack([df[(df.exp_id==g)&(df.checkpoint==l)][measured].values
                   for l,g in product(labels,available)],axis=1)
    meta=df.iloc[:2400]
    strata={}
    for key,indices in meta.groupby(['family','N']).indices.items():
        count=len(indices)
        index=rng.integers(0,count,(width,count),dtype=np.int32)
        counts=np.bincount((index+count*np.arange(width)[:,None]).ravel(),minlength=width*count)
        sums=counts.reshape(width,count).astype(float)@data[indices].reshape(count,-1)
        strata[key]=(indices,sums.reshape(width,len(labels),len(available),-1))
    records=[]
    for f,scope in product(['uv','er','ba','gmm'],['all','ID','OOD',30,40,50,100,200]):
        matched=[item for (k,n),item in strata.items() if (k==f or (f=='uv' and k!='gmm')) and
                 (scope=='all' or scope==n or scope==('ID' if n<=50 else 'OOD'))]
        idx=np.concatenate([ix for ix,_ in matched])
        sampled=sum(z for _,z in matched)/len(idx)
        measured_data=data[idx].reshape(len(idx),len(labels),len(available),-1)
        for il,l in enumerate(labels):
            for im,m in enumerate(measured):
                graph={g:measured_data[:,il,i,im] for i,g in enumerate(available)}
                draws={g:sampled[:,il,i,im] for i,g in enumerate(available)}
                def effect(a,b,block):
                    if block=='interaction':
                        d=graph['E10']+graph['E01']-graph['E00']-graph['E11']
                        boot=draws['E10']+draws['E01']-draws['E00']-draws['E11']
                        name='E10+E01-E00-E11'
                        rel=None
                    else:
                        d=graph[a]-graph[b]
                        boot=draws[a]-draws[b]
                        name=a+'-'+b
                        rel=100*d.mean()/graph[b].mean()
                    low,high=np.quantile(boot,[.025,.975])
                    cleaned=np.round(d,12)
                    nz=cleaned[cleaned!=0]
                    if len(nz):
                        ranks=rankdata(np.abs(nz))
                        rbc=(np.sign(nz)*ranks).sum()/ranks.sum()
                        p=float(wilcoxon(nz,method='approx').pvalue)
                    else:rbc,p=0.,1.
                    return dict(checkpoint=l,family=f,scope=scope,n=len(d),metric=m,block=block,comparison=name,
                                delta=d.mean(),relative_pct=rel,CI_low=low,CI_high=high,wilcoxon_p=p,rank_biserial=rbc,
                                negative=int((cleaned<0).sum()),ties=int((cleaned==0).sum()),positive=int((cleaned>0).sum()))
                for block,comparisons in [('factorial',pairs),('original',[(g,'original') for g in groups[1:]]),
                                          ('interaction',[(None,None)] if len(available)==5 else [])]:
                    rows=[effect(a,b,block) for a,b in comparisons if a is None or a in available and b in available]
                    if not rows:continue
                    for row,p in zip(rows,holm([r['wilcoxon_p'] for r in rows])):
                        row['holm_p']=p
                        records.append(row)
    tab=pd.DataFrame(records)
    if len(tab):
        tab.to_csv(out/'statistical_tests.csv',index=False)
        show=tab.query('family=="uv" and scope=="all" and checkpoint=="best" and metric in ("RCF","AUDC")')
        print(show[['metric','comparison','delta','relative_pct','CI_low','CI_high','holm_p']].to_string(index=False))
    return tab

if __name__=='__main__':
    with threadpool_limits(limits=1):
        available,df=load()
        table=summaries(df)
        tab=stats(available,df)
