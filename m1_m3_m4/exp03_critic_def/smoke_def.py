"""Controlled initialization, input isolation and exact reference trajectories."""
from types import SimpleNamespace
import torch
from features import MultiCritic, GROUPS, FIELDS, read, ActorCritic, SEEDS, digest, PREV
from train_def import rollout
from train import rollout as original_rollout
import json


@torch.no_grad()
def check():
    graphs = tuple(x[:32] for x in read('val_uv'))
    torch.manual_seed(SEEDS[0])
    net = ActorCritic(32).cuda()
    args = SimpleNamespace(group='asymmetric', gamma=1., lam=.95)
    torch.manual_seed(945)
    orig = original_rollout(net,graphs,args)
    for group in GROUPS:
        torch.manual_seed(SEEDS[0])
        model = MultiCritic(32,group).cuda()
        cfg = json.loads((PREV/'runs/main/asymmetric/2026/config.json').read_text())
        assert digest(model.actor)==cfg['initial_actor']
        args.group = group
        torch.manual_seed(945)
        data = rollout(model,graphs,args)
        for k in orig:
            actual = data[k][:,:5] if k=='info' else data[k]
            torch.testing.assert_close(actual,orig[k],atol=1e-6,rtol=1e-5)
        x = data['info']
        assert torch.isfinite(x).all() and x.size(1)==4+len(FIELDS[group])
        assert (x[:,4:]>=0).all() and (x[:,4:7]<=1.000001).all()
        model.critic[0].weight[:,36:].fill_(.1)
        l,v,_ = model(data['edges'], x, None)
        for j in range(4,x.size(1)):
            perturbed = x.clone()
            perturbed[:,j] += .5
            logits,value,_ = model(data['edges'],perturbed,None)
            assert torch.equal(l,logits) and not torch.equal(v,value)
        print(group, FIELDS[group],len(x),'transitions equal to B; perturbed critic columns isolated from actor')


if __name__=='__main__':
    check()
