"""Supplementary last-step comparison with no validation checkpoint choice."""
from run import *
from time import sleep
def fixed(mode):
    folder=ROOT/mode
    step=UPDATES
    path=folder/f'test_{step}.csv'
    while not (folder/'seconds').is_file():sleep(1)
    if path.is_file():
        print(mode,'already evaluated at',step,flush=True)
        return
    start=time.perf_counter()
    net=MultiDismantler(D).cuda().eval()
    net.load_state_dict(torch.load(folder/f'{step}.pt',map_location='cpu',weights_only=True))
    rows=[]
    for fam in ['er','ba']:
        for n in [30,40,50,100,200]:
            key=f'test_{n}_{fam}'
            scores=evaluate(net,read(key))
            rows.extend([[f'{key}_{i}',fam,n,*r] for i,r in enumerate(scores)])
    assert len(rows)==1600
    with path.open('x') as f:
        writer=csv.writer(f)
        writer.writerow(['id','family','N',*METRICS])
        writer.writerows(rows)
    print(mode,'fixed',np.array([row[3:] for row in rows]).mean(0),round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':
    torch.backends.cuda.matmul.allow_tf32=False
    for mode in ['pair','layer','pooled','audc']:fixed(mode)
