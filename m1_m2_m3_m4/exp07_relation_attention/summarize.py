"""Reduce checkpoint diagnostics, keeping raw cases separate from repeated draws."""
import numpy as np
from analyze import rows
from diagnostics import write
from policy import HERE,GROUPS,SEEDS,SHUFFLE,STRUCT

def avg(items,key):
    return np.mean([float(r[key]) for r in items])


def summarize(root):
    small,limited,cost,frozen,cov,gates,train=[rows(root/(s+'.csv')) for s in
        ('small','limited','timing','frozen','coverage','gates','training')]
    result=[]
    for g in GROUPS:
        z=[r for r in small if r['group']==g and r['kind']!='ring']
        times=[r for r in cost if r['group']==g]
        h=[r for r in train if r['group']==g]
        result.append(dict(group=g,params=h[0]['params'],transitions=int(sum(int(r['transitions']) for r in h)),
                    peak_MiB=max(int(r['peak_MiB']) for r in h),
                    hit=avg(z,'hit'),regret=avg(z,'regret'),
                    changed=avg([r for r in z if r['kind']=='permuted'],'changed'),
                    gap_3=avg([r for r in limited if r['group']==g],'gap_3'),
                    **{'ms_'+n:avg([r for r in times if r['N']==n],'ms') for n in ('50','100','200')}))
    write(root/'summary.csv',result)
    probes=[]
    for g,mode in [('R1',s) for s in SHUFFLE]+[(s,'off') for s in STRUCT]:
        z=[r for r in frozen if r['group']==g and r['mode']==mode]
        def tot(k):
            return sum(int(r[k]) for r in z)
        probes.append(dict(group=g,mode=mode,draws_per_seed=len(z)//len(SEEDS),
                           first=tot('first'),graphs=tot('graphs'),changed=tot('changed'),
                           decisions=tot('decisions'),changed_pct=100*tot('changed')/tot('decisions'),
                           mean_abs_delta=sum(float(r['mean_abs_delta'])*int(r['decisions']) for r in z)/tot('decisions'),
                           rcf=avg(z,'rcf'),altered=avg(z,'altered'),
                           increase_pct=100*(avg(z,'altered')/avg(z,'rcf')-1)))
    write(root/'interventions.csv',probes)
    coverage=[]
    for t in ('0','5','10'):
        for label in ('any','11','10','01'):
            z=[r for r in cov if r['stage']==t and r['kind']==label]
            r=z[0]
            keys=('graphs','nodes','records','moved_records','eligible','insufficient')
            assert len(z)==9 and all(len(set(v[k] for v in z))==1 for k in keys)
            coverage.append(dict(stage=t,kind=label,**{k:int(r[k]) for k in keys},
                        zero=r['zero'] if label!='any' else '',one=r['one'] if label!='any' else '',
                        eligible_pct=r['eligible_pct'],insufficient_pct=100-float(r['eligible_pct']),
                        visible_changed_pct=100*avg(z,'visible_changed')/int(r['nodes']),
                        paired_changed_pct=100*avg(z,'paired_changed')/int(r['nodes']),
                        message_changed_pct=100*avg(z,'message_changed')/int(r['nodes'])))
    write(root/'coverage_summary.csv',coverage)
    for row in probes+coverage:
        print(row)
    write(root/'gate_summary.csv',[dict(group=g,layer=layer,stage=t,**{
        key:avg([r for r in gates if r['group']==g and r['stage']==t and r['layer']==layer],key)
        for key in ('mean','std','abs_change','signed_change','abs_score')})
        for g in STRUCT for layer in ('C','D') for t in ('0','5','10')])


if __name__=='__main__':
    summarize(HERE/'runs/main')
