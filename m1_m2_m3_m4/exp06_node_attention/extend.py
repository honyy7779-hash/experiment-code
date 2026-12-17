"""Select an extension using the validation set alone, before inspecting development RCF."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from policy import GROUPS, SEEDS, HERE
from status import history

def select(root):
    summary={}
    for g in GROUPS:
        h=[history(root,g,s) for s in SEEDS]
        assert all([r['update'] for r in log]==[250,500,1000,1500,2000,2500] for log in h)
        z=np.array([[r['rcf'] for r in log] for log in h])
        summary[g]=dict(best=float(z.min(1).mean()),step2000=float(z[:,-2].mean()),
                        step2500=float(z[:,-1].mean()))
    nominee=min(('N1','N2','N3','N4'),key=lambda g:summary[g]['best'])
    run=any(summary[g]['step2500']<summary[g]['step2000'] for g in ('N0',nominee))
    return dict(validation=summary,nominee=nominee,extend=run)

if __name__=='__main__':
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('runs/main')
    choice=select(root)
    (root/'selection.json').write_text(json.dumps(choice,indent=2))
    print(choice,flush=True)
    if choice['extend']:
        folder=root/'extended'
        subprocess.run([sys.executable,'-B',str(HERE/'train_attention.py'),'--groups','N0',choice['nominee'],
                        '--out',str(folder),'--updates','5000'],check=True)
        subprocess.run([sys.executable,'-B',str(HERE/'benchmark.py'),str(folder),
                        '--groups','N0',choice['nominee']],check=True)
