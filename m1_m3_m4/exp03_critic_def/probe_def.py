"""Frozen A policies: estimate future pure-conductance returns, by nested feature set."""
import argparse
import csv
import json
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scipy.stats import ttest_rel
from features import FIELDS, SEEDS, Standard, CriticSignals, PREV, M4, sha
from functional import peel
from core import generate

GROUPS = list(FIELDS)
SPLITS = [('train',4096,936001),('val',1024,936002),('test',2048,936003)]
PAIRS = [('B','A'),('D','B'),('E','B'),('F','B'),('E','D'),('F','E')]


def sample_graphs(count,seed):
    """Same communication distribution and filters as the fixed PPO graph pool."""
    rng = torch.Generator(device='cuda').manual_seed(seed)
    families = []
    for family in ('er','ba'):
        need = count//2
        acc = []
        while need:
            raw,alive,meta = generate(min(512,need+8),50,kind=family,low=30,k=6.,
                                      generator=rng,metadata=True)
            xy = meta['xy']
            d2 = (xy[:,:,None]-xy[:,None]).square().sum(-1)
            upper = (alive[:,:,None]&alive[:,None]).triu(1)
            r2 = d2.masked_fill(~upper,torch.inf).flatten(1).sort(1).values.gather(
                1,3*alive.sum(1,keepdim=True)-1).unsqueeze(2)
            c = (d2<=r2)&upper
            c = c|c.transpose(1,2)
            w = torch.exp(-d2/r2)*c
            adj = torch.stack((c,raw[:,1].bool()),1)
            edges,live = peel(adj,alive)
            reach = edges
            for _ in range(6):
                mat = reach.float()
                reach = reach|((mat@mat)>0)
            valid = (live.sum(1)*5>=alive.sum(1)*4)&reach.all(1).triu(1).any((1,2))
            idx = valid.nonzero().flatten()[:need]
            acc.append(tuple(z[idx] for z in (adj,alive,w)))
            need -= len(idx)
        families.append(tuple(torch.cat(ts) for ts in zip(*acc)))
    return tuple(torch.stack(ts,1).flatten(0,1) for ts in zip(*families))


def splits(path):
    seen = set()
    for file in (M4/'data').glob('*.jsonl'):
        if 'gmm' not in file.name:
            seen.update(json.loads(line)['sha256'] for line in file.read_text().splitlines())
    sets = []
    with (path/'graphs.jsonl').open('x') as file:
        for name,count,seed in SPLITS:
            graphs = sample_graphs(count,seed)
            sets.append(graphs)
            for j,(a,v,w) in enumerate(zip(*(t.cpu().numpy() for t in graphs))):
                h = hashlib.sha256(a.tobytes()+v.tobytes()).hexdigest()
                assert h not in seen
                seen.add(h)
                print(json.dumps(dict(split=name,seed=seed,id=j,family=('er','ba')[j%2],
                                      n=int(v.sum()),sha256=h,weight_sha256=hashlib.sha256(w.tobytes()).hexdigest())),file=file)
    return sets


@torch.no_grad()
def dataset(net,graphs,seed):
    torch.manual_seed(seed)
    rows=[]
    count=len(graphs[0])
    for j in range(0,count,512):
        env=CriticSignals(*(z[j:j+512] for z in graphs))
        states, rewards, masks = [],[],[]
        for _ in range(env.edges.size(-1)):
            active = env.f>0
            if not active.any():
                break
            info = env.info()
            logits = net.actor(env.edges,info)
            states.append(torch.cat([net.state.mean(1),info,env.signals('F')],1))
            net.state = None
            logits = logits.masked_fill(~active[:,None],0)
            action = torch.multinomial(logits.softmax(1),1)[:,0]
            masks.append(active)
            rewards.append(env.step(action))
        assert (env.f==0).all()
        t,i=torch.stack(masks).nonzero(as_tuple=True)
        x=torch.stack(states)[t,i]
        y=torch.stack(rewards).flip(0).cumsum(0).flip(0)[t,i].float()
        assert torch.isfinite(x).all() and (x[t==0,36]==1).all() and (y<=0).all()
        rows.append((x,y,i+j))
    return (*map(torch.cat,zip(*rows)),count)


class Heads(nn.Module):
    """Batched independent value heads with common initial predictions."""
    def __init__(self):
        super().__init__()
        mask=torch.zeros(len(GROUPS),1,41,device='cuda')
        for i,g in enumerate(GROUPS):
            assert FIELDS[g]==FIELDS['F'][:len(FIELDS[g])]
            mask[i,:,:36+len(FIELDS[g])]=1
        self.register_buffer('mask',mask)
        first = nn.Linear(36, 32)
        second = nn.Linear(32, 1)
        def copies(t):
            return nn.Parameter(t.detach().cuda().unsqueeze(0).repeat(len(GROUPS), 1, 1))
        self.w = copies(nn.functional.pad(first.weight, (0, 5)).t())
        self.b = copies(first.bias[None])
        self.v = copies(second.weight.t())
        self.c = copies(second.bias[None])

    def forward(self, x):
        h = torch.bmm(self.mask * x[None], self.w) + self.b
        return (torch.bmm(h.tanh(), self.v) + self.c).squeeze(2)


def episode_mse(err, ids, n):
    sums = err.new_zeros(len(GROUPS), n).scatter_add_(1, ids.expand_as(err), err.square())
    lengths = torch.bincount(ids, minlength=n)
    return sums / lengths.clamp_min(1), lengths


def fit(net, sets, seed, path, ckpt, epochs):
    train, val, test = [dataset(net, graphs, seed+s) for graphs,(_,_,s) in zip(sets,SPLITS)]
    x, y, ids, n = train
    xm, xs = x.mean(0), x.std(0).clamp_min(1.e-6)
    ym, ys = y.mean(), y.std()
    x, y = (x-xm)/xs, (y-ym)/ys
    torch.manual_seed(31000 + seed)
    model = Heads()
    opt = torch.optim.Adam(model.parameters(), lr=.003, fused=True)
    best = torch.full((len(GROUPS),), torch.inf, device="cuda")
    chosen = torch.zeros_like(best, dtype=torch.long)
    weights = {k: v.detach().clone() for k, v in model.named_parameters()}
    history = []
    for epoch in range(1, epochs+1):
        for idx in torch.randperm(len(x), device="cuda").split(1024):
            pred = model(x[idx])
            loss = (pred-y[idx]).square().mean(1).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            vx, vy, vi, vn = val
            err = model((vx-xm)/xs)*ys+ym-vy
            per, count = episode_mse(err, vi, vn)
            score = per.sum(1) / (count > 0).sum()
            history.append(score)
            better = score < best
            chosen[better] = epoch
            best = torch.minimum(best, score)
            for k, param in model.named_parameters():
                weights[k] = torch.where(better[:, None, None], param, weights[k])
            if epoch in (60, epochs):
                snapshot=Heads()
                snapshot.load_state_dict(dict(weights,mask=model.mask))
                tx,ty,ti,tn=test
                pred=snapshot((tx-xm)/xs)*ys+ym
                per,count=episode_mse(pred-ty,ti,tn)
                assert torch.isfinite(per).all() and (count>0).all()
                name=path/f'seed{seed}_{epoch}'
                np.savez_compressed(str(name)+'.npz',groups=GROUPS,mse=per.cpu().numpy(),
                                    steps=count.cpu().numpy(),y=ty.cpu().numpy(),ids=ti.cpu().numpy(),
                                    estimates=pred.cpu().numpy(),validation=torch.stack(history).cpu().numpy(),
                                    epochs=chosen.cpu().numpy(),sizes=[len(z[0]) for z in (train,val,test)])
                torch.save(dict(groups=GROUPS,state=snapshot.state_dict(),xm=xm,xs=xs,ym=ym,ys=ys,
                                source_sha256=sha(ckpt)),str(name)+'.pt')
                print(seed,epoch,'chosen',chosen.tolist(),'MSE',per.mean(1).tolist(),flush=True)


def summarize(path,budgets):
    rows=[]
    for budget in budgets:
        arr=np.stack([np.load(path/f'seed{s}_{budget}.npz')['mse'] for s in SEEDS]).astype(float)
        results=[]
        for group,base in PAIRS:
            test,ref=[arr[:,GROUPS.index(g),:] for g in (group,base)]
            p=ttest_rel(ref.mean(0),test.mean(0),alternative='greater').pvalue
            reduction=100*(1-test.mean(1)/ref.mean(1))
            results.append(dict(epochs=budget,group=group,control=base,mse=test.mean(),
                                reference=ref.mean(),reduction_pct=100*(1-test.mean()/ref.mean()),
                                wins=int(sum(reduction>0)),p=p,**dict(zip(map(str,SEEDS),reduction))))
        adjusted=0.
        for j,row in enumerate(sorted(results,key=lambda r:r['p'])):
            adjusted=max(adjusted,min(1.,row['p']*(len(results)-j)))
            row['holm_p']=adjusted
        rows.extend(results)
    with (path/'prediction.csv').open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print('{epochs} {group} vs {control} MSE reduction {reduction_pct:+.2f}% Holm p={holm_p:.3g}'.format(**r))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path',nargs='?',type=Path,default=Path('runs/main/probe'))
    args=parser.parse_args()
    args.path.mkdir(parents=True,exist_ok=False)
    sets=splits(args.path)
    for seed in SEEDS:
        ckpt=PREV/'runs/main/standard'/str(seed)/'best.pt'
        state=torch.load(ckpt,weights_only=True,map_location='cpu')
        net=Standard(32).cuda().eval().requires_grad_(False)
        net.actor.load_state_dict(state['model'])
        fit(net,sets,seed,args.path,ckpt,180)
        assert all(torch.equal(v.cpu(),state['model'][k]) for k,v in net.actor.state_dict().items())
    summarize(args.path,[60,180])
