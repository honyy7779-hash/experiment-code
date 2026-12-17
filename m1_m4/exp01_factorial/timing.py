from pathlib import Path
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parent
def timing():
    rows=[]
    for f in [*(root/'results').glob('*/*/test*.npz'),*(root/'supplement').glob('original/*/test*.npz')]:
        group,label=f.parts[-3:-1]
        if not (root/'results'/group/'seconds').exists():continue
        with np.load(f) as z:
            if 'batch_ms' not in z:continue
            t=z['batch_ms']
            active=z['actions']>=0
            # Divide each whole batch by the number of active trajectories sharing it.
            m=active.sum(1)
            each=active.T@(t/np.maximum(1,m)[:,None])
            for j,d in enumerate(each):
                rows.append([f.stem+'_'+str(j),group,label,*d])
    if rows:
        pd.DataFrame(rows,columns=['id','exp_id','checkpoint','inference_ms','transition_ms','conductance_ms']).to_csv(root/'evaluation'/'timing.csv',index=False)
if __name__=='__main__':timing()
