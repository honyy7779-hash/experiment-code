"""Within-graph association between degree and initial conductance on validation data."""
from pathlib import Path
import sys
import numpy as np
from scipy.stats import spearmanr
base = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(base/'m1_m2_m3_m4/exp01_node_conductance'))
from node_policy import CriticSignals, node_conductance, read

if __name__=='__main__':
    env=CriticSignals(*read('val_uv'))
    u=node_conductance(env.current).cpu().numpy()
    degree=env.edges.sum(-1).cpu().numpy()
    live=env.alive.cpu().numpy()
    print('layer,valid_graphs,mean_spearman,median_spearman')
    for j,name in enumerate(['control','data']):
        rho=[]
        for i,mask in enumerate(live):
            x,y=degree[i,j,mask],u[i,j,mask]
            if np.ptp(x)>0 and np.ptp(y)>0:
                rho.append(spearmanr(x,y)[0])
        print(name,len(rho),np.mean(rho),np.median(rho),sep=',')
