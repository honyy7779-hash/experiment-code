"""Compatibility at initialization, separation of privileged state, and rollout replay."""
import torch
from types import SimpleNamespace
from node_policy import NodePolicy, MultiCritic, CriticSignals, node_conductance, read
from train_node import rollout


def smoke():
    graphs=tuple(x[:32] for x in read('val_uv'))
    torch.manual_seed(2026)
    old=MultiCritic(32,'E').cuda()
    torch.manual_seed(2026)
    net=NodePolicy().cuda()
    env=CriticSignals(*graphs)
    x=node_conductance(env.current)
    info=torch.cat([env.info(),env.signals('E')],1)
    assert torch.isfinite(x).all() and x.min()>=0 and x.max()<=1
    assert not x.masked_select(~env.alive[:,None,:]).any()
    with torch.no_grad():
        ref=old(env.edges,info,None,reconstruct=True)
        result=net(env.edges,info,x,reconstruct=True)
        for a,b in zip(ref,result):
            torch.testing.assert_close(a,b,rtol=1.e-5,atol=1.e-6)
    data=rollout(net,graphs,SimpleNamespace(gamma=1.,lam=.95))
    logits,v,_=net(data['edges'],data['info'],data['weight'])
    logp=logits.log_softmax(1).gather(1,data['action'][:,None]).flatten()
    torch.testing.assert_close(logp,data['old_logp'],rtol=1e-5,atol=1e-5)
    (-logp.mean()).backward()
    assert net.actor.initial.weight.grad[:,2].norm()>0
    with torch.no_grad():
        net.critic[0].weight[:,36:].fill_(.5)
        a,v,_=net(env.edges,info,x)
        changed=info.clone()
        changed[:,4:]=0
        b,w,_=net(env.edges,changed,x)
        assert torch.equal(a,b) and not torch.equal(v,w)
    print('Matched E initialization and reconstruction. Verified',len(logp),'cached log-probabilities, nonzero actor gradient and isolation of F, D, P.')


if __name__=='__main__':
    smoke()
