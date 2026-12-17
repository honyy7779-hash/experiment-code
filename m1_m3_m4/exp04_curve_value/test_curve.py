"""Boundary cases: observed terminal, right censoring, shifted areas, E isolation."""
import torch
from types import SimpleNamespace
from curve_policy import (CurvePolicy,MultiCritic,read,rollout,advantages,
                          future_labels,curve_loss,GROUPS,K)
from ppo import gae


def test():
    after=torch.tensor([[.7,.7],[0.,.5],[0.,.3]])
    valid=torch.tensor([[1,1],[1,1],[0,1]],dtype=torch.bool)
    terminal=torch.tensor([[0,0],[1,0],[0,0]],dtype=torch.bool)
    y,mask=future_labels(after,valid,terminal,4)
    torch.testing.assert_close(y[0],torch.tensor([.7,0.,0.,0.]))
    torch.testing.assert_close(y[1],torch.tensor([.7,.5,.3,float('nan')]),equal_nan=True)
    assert mask.sum(1).tolist()==[4,3,4,2,1]
    pred=torch.rand_like(y,requires_grad=True)
    loss=curve_loss(pred,y,mask)
    loss.backward()
    assert torch.isfinite(loss) and not pred.grad[~mask].any()
    assert loss.item()==curve_loss(pred,y.masked_fill(~mask,1.e6),mask).item()
    _,ret=advantages(-after,torch.zeros_like(after),valid,terminal,torch.tensor([9.,-.4]),1.)
    torch.testing.assert_close(ret[0],torch.tensor([-.7,-1.9]))
    print('Terminal zeros, right-censored masks, masked gradients and bootstrap verified.')
    graphs=tuple(x[:32] for x in read('val_uv'))
    args=SimpleNamespace(lam=.95)
    torch.manual_seed(2026)
    base=MultiCritic(32,'E').cuda()
    for mode in GROUPS:
        torch.manual_seed(2026)
        net=CurvePolicy(32,mode).cuda()
        torch.manual_seed(2026)
        data,(r,ok,done,f,v,boot)=rollout(net,graphs,args,True)
        adv,ret=gae(r,v,ok,1.,.95)
        torch.testing.assert_close(adv[ok],data['advantage'])
        torch.testing.assert_close(ret[ok],data['returns'])
        assert data['known'].all()
        mc=r.flip(0).cumsum(0).flip(0)[ok]
        torch.testing.assert_close(-data['target'].sum(1)/data['n0'],mc,atol=1e-6,rtol=1e-5)
        x=data['info']
        logits,val,curve,_=net(data['edges'],x,data['n0'])
        original=base(data['edges'],x,None)[0]
        assert torch.equal(logits,original)
        torch.testing.assert_close(val,-curve.sum(1)/data['n0'])
        assert (curve[:,1:]<=curve[:,:-1]+1.e-6).all()
        assert (curve[:,0]<=x[:,4]+1.e-6).all() and (curve[:,-1]==0).all()
        if mode=='direct':
            init=curve.detach()
        else:
            torch.testing.assert_close(init,curve,atol=2e-6,rtol=1e-5)
        torch.manual_seed(2026)
        short,(rr,vv,dd,ff,vals,b)=rollout(net,graphs,args,True,cut=4)
        assert (b<0).any() and not short['known'].all()
        assert torch.isnan(short['target'][~short['known']]).all()
        assert torch.equal(short['action'],data['action'][:len(short['action'])])
        assert torch.equal(short['info'],data['info'][:len(short['action'])])
        print(mode,len(mc),'steps: unchanged actor, exact area and GAE, matched initial curves, actual 4-step truncation verified.')


if __name__=='__main__':
    test()
