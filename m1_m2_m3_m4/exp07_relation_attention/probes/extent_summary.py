"""Check frozen validation rows and report ratio of mean RCFs."""
from pathlib import Path
import csv,sys
import numpy as np
from collections import defaultdict
folder=Path(sys.argv[1])
def table(filename):
    result=defaultdict(dict)
    with (folder/filename).open() as f:
        for r in csv.DictReader(f):
            key=(r.get('budget','5000'),r.get('setting',r.get('mode')),r['seed'],r.get('rng','0'))
            j=int(r['graph'])
            assert j not in result[key]
            result[key][j]=float(r['rcf'])
    assert all(set(d)==set(range(512)) for d in result.values())
    return {key:np.array([v[i] for i in range(512)]) for key,v in result.items()}
x=table('extent.csv')
y=table('degree.csv')
assert len(x)==24 and len(y)==30
for s in ('2026','2027','2028'):
    np.testing.assert_allclose(x['5000','original',s,'0'],y['5000','original',s,'912'],atol=1e-8,rtol=0)
for t in [x,y]:
    for budget,mode in sorted(set(k[:2] for k in t)):
        def values(m):
            return np.array([np.mean([v for (b,g,s,r),v in t.items() if (b,g,s)==(budget,m,seed)],axis=0) for seed in ['2026','2027','2028']])
        ref=values('original')
        z=values(mode)
        print(budget,mode,round(z.mean(),8),round(100*(z.mean()/ref.mean()-1),5),np.round(100*(z.mean(1)/ref.mean(1)-1),4))
