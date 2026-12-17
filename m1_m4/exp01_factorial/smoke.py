"""Check the functional validation path and replay against full evaluation."""
from fit import rollout
from core import *
from score import evaluate
import tempfile, io
torch.manual_seed(2026)
net=net_init().eval()
for uv in [True,False]:
    key='test_40_'+('er' if uv else 'gmm')
    data=read(key)
    val=rollout(net,data,uv,True).cpu().numpy()
    with tempfile.TemporaryDirectory() as d:
        offline=evaluate(net,key,Path(d)/'check.npz')
        assert np.allclose(val,offline[:,[1,2,0]].mean(0),atol=2e-7)
    data=tuple(t[:500] for t in read('val_'+('uv' if uv else 'gmm')))
    for functional in [False,True]:
        torch.manual_seed(2026)
        replay=Replay(30000,'unit')
        buf=io.BytesIO()
        count=rollout(net,data,uv,functional,1.,replay,buf)
        buf.seek(0)
        t,i,r,ret,act=np.load(buf)
        assert np.isfinite(r).all() and (r<=0).all() and (ret<=0).all()
        if functional:
            assert np.array_equal(record,np.stack([t,i,act]))
        else:
            record=np.stack([t,i,act])
        print(key,functional,count,r.mean(),ret.mean(),val,flush=True)
