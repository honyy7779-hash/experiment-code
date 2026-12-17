"""Re-evaluate any archived policy missing the equal-pair metric, verifying identical decisions."""
from core import *
from score import main
import pandas as pd
for g in sys.argv[1:]:
    folder=HERE/'results'/g
    if 'RCF_pair' in (folder/'best'/'metrics.csv').read_text().splitlines()[0]:continue
    dest=HERE/'supplement'/g
    dest.mkdir(parents=True,exist_ok=True)
    if g!='original':
        for label in ['best','last']:
            (dest/(label+'.pt')).symlink_to(folder/(label+'.pt'))
    torch.backends.cuda.matmul.allow_tf32=False
    main(g,dest)
    for label in ['best','last']:
        old=pd.read_csv(folder/label/'metrics.csv')
        new=pd.read_csv(dest/label/'metrics.csv')
        pd.testing.assert_frame_equal(old,new[old.columns],rtol=1e-10,atol=1e-10)
        for fn in (folder/label).glob('test*.npz'):
            with np.load(fn) as a,np.load(dest/label/fn.name) as b:
                assert np.array_equal(a['actions'],b['actions'])
    (dest/'verified').write_text('Identical actions and original metrics verified.\n')
