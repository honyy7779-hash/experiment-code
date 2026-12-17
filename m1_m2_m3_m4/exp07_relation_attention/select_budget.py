"""Choose each family nominee by validation only, without reading development RCF."""
import json
from pathlib import Path
import numpy as np
from policy import GROUPS,SEEDS,STRUCT,TWO
from status import history


def select(root):
    summary={}
    for g in GROUPS:
        h=[history(root,g,s) for s in SEEDS]
        assert all([r['update'] for r in z]==[250,500,1000,1500,2000,2500] for z in h)
        z=np.array([[r['rcf'] for r in log] for log in h])
        summary[g]=dict(best=z.min(1).mean(),step2000=z[:,-2].mean(),step2500=z[:,-1].mean())
    # Mismatches are destructive controls, never candidates for deployment.
    families=(('R0','R0.1','R0.2','R1','R2')+TWO,STRUCT)
    nominees=[min(f,key=lambda g:summary[g]['best']) for f in families]
    extend=any(summary[g]['step2500']<summary[g]['step2000'] for g in ['N0']+nominees)
    return dict(validation=summary,nominees=nominees,extend=extend)


if __name__=='__main__':
    root=Path('runs/main')
    choice=select(root)
    (root/'selection.json').write_text(json.dumps(choice,indent=2))
    print(choice)
