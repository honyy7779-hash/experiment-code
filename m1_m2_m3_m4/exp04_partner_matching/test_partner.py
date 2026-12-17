"""Test the proposed examples, sampling controls, cascade and PPO replay."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from scipy.sparse.csgraph import shortest_path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from partner_policy import (PartnerPolicy, PartnerEnv, ActorCritic, Inputs, GROUPS,
                            PAIR, K, read)
from m2.exp04_partner_matching.matching import (component_labels, reach_features,
                                                overlaps, Relations)
from train_partner import rollout
from diagnose_partner import ring, pinv, decompose, examples, expected, harmonic
from verify_paths import stable, fused


def test_examples():
    examples()
    w = ring()
    x, y = map(pinv, w)
    for layer in (x,y):
        np.testing.assert_allclose(np.sort(layer), np.repeat(np.sort(layer[:1]),12,0), atol=1e-12)
    edges = torch.from_numpy(w>0)[None]
    ctrl = torch.from_numpy(w[0])[None]
    strength = torch.tensor(np.stack((x,y)))[None]
    packed = Inputs(edges, ctrl,'sample')(edges,strength)
    torch.testing.assert_close(packed[0,0,38:41], torch.tensor([[1/11],[1/11],[1.]]).expand(3,12))
    assert not packed[:,:,41:45].any()
    ids, direct, two, c = packed[:,:,45:].mT.chunk(4,-1)
    assert torch.equal(ids[:,0],ids[:,1])
    assert (c[...,0]>0).all() and not c[...,1:].any()
    assert (c[0,0,0,0]-c[0,0,2,0]).abs()>.04
    assert not two.any() and not direct[:,0].any()
    torch.manual_seed(17)
    # Identical endpoints: only a long-distance feature can distinguish 0 and 2.
    z = Relations(32)(torch.ones(1,2,12,32), packed[:,:,45:])
    assert (z[0,0]-z[0,2]).norm() > 1e-6
    rng = np.random.default_rng(1)
    a,b = rng.random((2,30,12))
    a[a<.25]=0
    b[b<.25]=0
    decompose(a,b)
    _,_,_,variance = decompose(a,3*a)
    assert np.max(variance)<1e-25
    assert all(np.all(v==0) for v in decompose(0*a, b))
    from itertools import permutations
    perms = np.array([harmonic(a[:,:4],b[:,order]).sum(1) for order in permutations(range(4))])
    np.testing.assert_allclose(expected(a[:,:4],b[:,:4],np.ones((30,4),bool)),perms.mean(0))


def test_reach_and_overlap():
    torch.manual_seed(16)
    for n in (1,2,7,23):
        e = torch.rand(8,2,n,n).triu(1) > .86
        e = e | e.mT
        e[0] = False
        labels = component_labels(e)
        reach = reach_features(labels)
        # Use binary two-step paths only for this independent overlap check.
        two = e.float() @ e.float()
        two.diagonal(dim1=-2,dim2=-1).zero_()
        aux = overlaps(e, two)
        for b, layers in enumerate(e.numpy()):
            c,d = [shortest_path(layer,directed=False,unweighted=True) for layer in layers]
            def ratio(left,right):
                return (left & right).sum(1) / np.maximum(1,(left | right).sum(1))
            x,y = [(dist>0)&np.isfinite(dist) for dist in (c,d)]
            exact = [ratio(x,y),ratio(x&y,x),ratio(x&y,y)]
            np.testing.assert_allclose(reach[b], exact, atol=1e-7)
            np.testing.assert_allclose(aux[b], [ratio(c==i,d==j) for i in [1,2] for j in [1,2]], atol=1e-7)


def test_alignment():
    torch.manual_seed(15)
    for n in (4,9,18):
        e = torch.rand(4,2,n,n).triu(1) > .45
        e = e | e.mT
        e[0] = False
        e[1] = ~torch.eye(n,dtype=torch.bool)
        control = torch.ones_like(e[:,0],dtype=torch.double)
        strength = torch.tensor(np.array([[pinv(a.double().numpy()) for a in g] for g in e]))
        start = 3*n+9
        def pack(g):
            return Inputs(e, control, g, 42)(e,strength)
        before = torch.get_rng_state()
        full, sample, shuffle = map(pack, ('all','sample','shuffle'))
        assert torch.equal(torch.get_rng_state(),before)
        assert torch.equal(sample,pack('sample'))
        assert torch.equal(sample[:,:,:start],shuffle[:,:,:start])
        data = sample[:,:,start:].mT
        swapped = shuffle[:,:,start:].mT
        idx,w,t,c = data.chunk(4,-1)
        other = swapped.chunk(4,-1)[0]
        assert torch.equal(data[:,0],swapped[:,0])
        assert torch.equal(idx[:,0],idx[:,1])
        assert torch.equal(idx[:,1].sort().values,other[:,1].sort().values)
        valid = c[:,0]>0
        joint = (strength>0).all(1)
        count = valid.sum(-1)
        assert torch.equal(count, joint.sum(-1).clamp_max(K))
        assert not (valid & (idx[:,0]==torch.arange(n)[:,None])).any()
        assert joint.gather(-1,idx[:,0].long())[valid].all()
        assert (idx[:,1]!=other[:,1])[valid & (count>1).unsqueeze(-1)].all()
        for batch,row in zip(*valid.any(-1).nonzero(as_tuple=True)):
            ids = idx[batch,0,row,valid[batch,row]]
            assert len(ids)==len(ids.unique())
        for packed in (data,swapped):
            ids, *fields = packed.chunk(4,-1)
            for z,a in zip(fields,(full[:,:,:n],full[:,:,n:2*n],strength.float())):
                torch.testing.assert_close(z,a.gather(-1,ids.long())*valid[:,None])
        m = Relations(32)
        h = torch.rand(4,2,n,32)
        a = m(h,full[:,:,start:],full[:,:,:3*n+2])
        b = m(h,sample[:,:,start:])
        complete = joint.sum(-1)<=K
        torch.testing.assert_close(a[complete],b[complete],atol=2e-7,rtol=2e-6)
        assert not a[0].any() and not b[0].any()
        perm = torch.randperm(n)
        ep = e[:,:,perm][:,:,:,perm]
        wp = control[:,perm][:,:,perm]
        xp = strength[:,:,perm][:,:,:,perm]
        fp = Inputs(ep,wp,'all')(ep,xp)
        ap = m(h[:,:,perm],fp[:,:,start:],fp[:,:,:3*n+2])
        torch.testing.assert_close(a[:,perm],ap,atol=2e-7,rtol=2e-6)


def test_ppo():
    if not torch.cuda.is_available():
        import pytest
        pytest.skip('Requires CUDA for original graph loader')
    graphs = tuple(t[:16] for t in read('val_uv'))
    torch.manual_seed(21)
    baseline = ActorCritic(32).cuda()
    for g in GROUPS:
        torch.manual_seed(21)
        net = PartnerPolicy(g).cuda()
        env = PartnerEnv(graphs,g)
        assert net.critic[0].in_features == 36 and env.info().size(1) == 4
        with torch.no_grad():
            result = net(env.edges,env.info(),env.observation(),True)
            for value,old in zip(result,baseline(env.edges,env.info(),None,True)):
                torch.testing.assert_close(value,old,atol=0,rtol=0)
            # Nonzero projection ensures that stale/resampled inputs would matter.
            net.actor.couple.weight.normal_(std=.1)
        data, details = rollout(net,graphs,SimpleNamespace(group=g,seed=21,gamma=1.,lam=.95),True)
        logits,val,_ = net(data['edges'],data['info'],data['weight'])
        lp = logits.log_softmax(1).gather(1,data['action'][:,None]).flatten()
        torch.testing.assert_close(lp,data['old_logp'],atol=1e-5,rtol=1e-5)
        (-lp.mean()).backward()
        assert net.actor.couple.weight.grad.norm()>0
        if g in PAIR:
            assert all(p.grad.norm()>0 for p in net.actor.pairs.parameters())
        reward, valid, value, action, _ = (t.cpu().numpy() for t in details)
        adv = np.zeros_like(value)
        for t in reversed(range(len(reward))):
            tail = 0 if t+1==len(reward) else (value[t+1]+.95*adv[t+1])*valid[t+1]
            adv[t] = (reward[t]+tail-value[t])*valid[t]
        np.testing.assert_allclose(data['advantage'].cpu(),adv[valid],atol=1e-6)
        for i,(adj,mask,ctrl) in enumerate(zip(*(t.cpu().numpy() for t in graphs))):
            live,_,c = stable(adj,mask.copy(),ctrl)
            n0 = live.sum()
            scale = c.sum((1,2))/(c>0).sum((1,2))
            total = fused(c,scale)
            remain = 1.
            for t in range(len(valid)):
                assert bool(valid[t,i]) == (remain>0)
                if not valid[t,i]:
                    assert reward[t,i]==0
                    continue
                assert live[action[t,i]]
                live[action[t,i]]=False
                live,_,c = stable(adj,live,ctrl)
                remain = fused(c,scale)/total
                assert abs(reward[t,i]+remain/n0)<1e-8
            assert remain==0
        print(g, 'replayed',len(lp),'actions and independent rewards')
