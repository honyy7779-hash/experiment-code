"""Reconstruct device cascade rounds from raw graphs independently on CPU."""
from pathlib import Path
import numpy as np
import torch, json, sys
from itertools import product
torch.set_num_threads(1)
root=Path(__file__).resolve().parent
def replay(a,h,live):
    n=a.shape[-1]
    neighbors=[[np.flatnonzero(row).tolist() for row in layer] for layer in a]
    degrees=a.sum(-1).tolist()
    alive=set(range(n))
    def drop(nodes):
        alive.difference_update(nodes)
        fallen=set()
        for i in nodes:
            for d,adj in zip(degrees,neighbors):
                for v in adj[i]:
                    if v in alive:
                        d[v]-=1
                        if d[v]==0:fallen.add(v)
        return sorted(fallen)
    def stabilize(wait):
        layers=[]
        while wait:
            layers.append(wait)
            wait=drop(wait)
        return layers
    initial=stabilize([j for j in range(n) if min(degrees[0][j],degrees[1][j])==0])
    assert len(alive)==live[0]
    rounds=[]
    for t,i in enumerate(h):
        assert i in alive
        rounds.append(stabilize(drop([i])))
        assert len(alive)==live[t+1]
    return initial,rounds
def archive(group):
    folder=root/'results'/group
    if not (folder/'seconds').exists():return
    if (root/'supplement'/group/'verified').exists():folder=root/'supplement'/group
    target=root/'evaluation'/f'{group}_actions.jsonl'
    with target.open('w') as fp:
        for label,f,n in product(['best','last'],['er','ba','gmm'],[30,40,50,100,200]):
            key=f'test_{n}_{f}'
            a=torch.load(root/'data'/(key+'.pt'),map_location='cpu',weights_only=True)[0].numpy()
            with np.load(folder/label/(key+'.npz')) as z:
                pair=z['F_pair']
                actions,live,r,fun=[z[k] for k in ['actions','live','LMCC','F']]
            for j,h in enumerate(actions.T):
                seq=h[h>=0].tolist()
                t=len(seq)+1
                entry=dict(graph_id=f'{key}_{j}',checkpoint=label,exp_id=group,model_seed=2026,actions=seq,
                    LMCC=r[:t,j].tolist(),F_pair=pair[:t,j].tolist(),F=fun[:t,j].tolist(),live=live[:t,j].tolist())
                if f!='gmm':
                    init,rounds=replay(a[j],seq,live[:,j])
                    entry.update(initial_peel=init,cascade_rounds=rounds)
                print(json.dumps(entry,separators=(',',':')),file=fp)
    print(group,'verified',target,flush=True)
if __name__=='__main__':
    for group in sys.argv[1:] or ['original','E00','E10','E01','E11']: archive(group)
