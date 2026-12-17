"""Architecture, symmetry, masking and unchanged standard PPO contract."""
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import torch
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from policy import (GROUPS, WIDE, EARLY, Policy, ActorCritic, NodeAttention,
                    Communication, read, POOL)
from train_attention import rollout
from check import ref


def sample():
    data = torch.load(POOL/'data/val_uv.pt',map_location='cpu',weights_only=True)
    return tuple(x[:12] for x in data)


def test_formulas():
    torch.manual_seed(421)
    h = torch.randn(8,2,9,32,dtype=torch.double)
    for g in GROUPS:
        a = NodeAttention(g).double()
        actual = a.gate(h)
        for l in range(2):
            x,y=h[:,l],h[:,1-l]
            layer = a.channel if g in WIDE else a.relation
            s,t = layer(x*y),layer(x.square())
            if g in ('N0','N3'):
                s,t=s.sigmoid(),t.sigmoid()
            gate=(s-t).sigmoid()
            if g.startswith('M'):
                gate=gate.mean(-1,keepdim=True)
            torch.testing.assert_close(actual[:,l],gate)
            target=torch.nn.functional.normalize(x+gate*y,dim=-1)
            torch.testing.assert_close(a.mix(h,3)[:,l],target)
        if g in ('N0','N3'):
            assert actual.min()>=1/(1+np.e) and actual.max()<=1/(1+np.exp(-1))


def test_public_inputs_and_equivariance():
    torch.set_num_threads(1)
    env=Communication(*sample())
    edges,info=env.edges,env.info()
    torch.manual_seed(2026)
    base=ActorCritic(32)
    orig=base(edges,info,None,True)
    expected_state=torch.random.get_rng_state()
    perm=torch.randperm(edges.size(-1))
    for g in GROUPS:
        torch.manual_seed(2026)
        net=Policy(g)
        assert torch.equal(expected_state,torch.random.get_rng_state())
        assert sum(p.numel() for p in net.actor.parameters())==7925+1024*(g in WIDE)
        for key,t in base.state_dict().items():
            assert torch.equal(net.state_dict()[key],t)
        assert net.critic[0].in_features==36
        out=net(edges,info,None,True)
        z,v,r=out
        assert torch.equal(z.isfinite(),env.alive)
        if g=='N0':
            for x,y in zip(orig,out):
                torch.testing.assert_close(x,y,rtol=0,atol=0)
        if g not in EARLY:
            torch.testing.assert_close(v,orig[1])
        net.actor.trace={}
        traced=net(edges,info,None,True)
        assert list(net.actor.trace)==([1,2,3] if g in EARLY else [3])
        for x,y in zip(out,traced):
            torch.testing.assert_close(x,y)
        net.actor.trace=None
        zp,vp,rp=net(edges[:,:,perm][:,:,:,perm],info,None,True)
        for x,y in zip((z[:,perm],v,r),(zp,vp,rp)):
            torch.testing.assert_close(x,y,atol=1e-6,rtol=1e-5)
        with pytest.raises(ValueError):
            net.actor(edges,info,env.weights)
        with pytest.raises(ValueError):
            net.actor(edges,torch.cat((info,env.f[:,None]),1))
        loss=z[env.alive].sum()+r+v.sum()
        loss.backward()
        assert all(p.grad is not None and p.grad.norm()>0 for p in net.parameters())


def exact_total(env,scale=None):
    w=env.edges.cpu().double().numpy()
    w[:,0]*=env.weights.cpu().numpy()
    c=np.array([[ref(a) for a in layers] for layers in w])
    if scale is None:
        scale=c.sum((2,3))/(c>0).sum((2,3))
    x,y=(c/scale[:,:,None,None]).transpose(1,0,2,3)
    return np.divide(x*y,x+y,out=np.zeros_like(x),where=(x+y)>0).sum((1,2)),scale


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA graph loader')
@torch.no_grad()
def test_ppo_and_reward():
    graphs=tuple(t[:12] for t in read('val_uv'))
    for g in GROUPS:
        torch.manual_seed(2027)
        net=Policy(g).cuda()
        data,diag=rollout(net,graphs,SimpleNamespace(gamma=1.,lam=.95),True)
        assert 'weight' not in data
        logits,val,_=net(data['edges'],data['info'],None)
        lp=logits.log_softmax(1).gather(1,data['action'][:,None]).flatten()
        torch.testing.assert_close(lp,data['old_logp'],rtol=1e-5,atol=1e-5)
        rewards,valid,values,actions,info=diag
        assert info.size(-1)==4
        adv=torch.zeros_like(values)
        for t in reversed(range(len(adv))):
            tail=0 if t+1==len(adv) else (values[t+1]+.95*adv[t+1])*valid[t+1]
            adv[t]=(rewards[t]+tail-values[t])*valid[t]
        torch.testing.assert_close(data['advantage'],adv[valid])
        env=Communication(*sample())
        start,scale=exact_total(env)
        for action,r,active in zip(actions.cpu(),rewards.cpu(),valid.cpu()):
            assert torch.equal(active,env.f>0)
            assert env.alive[active,action[active]].all()
            env.step(action)
            after,_=exact_total(env,scale)
            np.testing.assert_allclose(r,-after/start/env.n0.numpy(),atol=1e-8)
        assert not env.f.any()
        print(g,'replayed',len(lp))
