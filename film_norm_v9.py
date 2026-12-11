"""Evidence for Proposition S1: does state conditioning learn the age-dependent normalization?
Global threshold at the 99% quantile of legitimate 5-15 ms scores (pooled, seed ensemble); FAR of that fixed threshold in
older age bins (P_wide). Without conditioning the FAR should climb with age (Prop. S1); with FiLM it should climb less."""
import sys, json, glob
import numpy as np
sys.path.insert(0, '/home/claude/work')
from dfv2 import dataset as DS, data as D
FILES = [f'{s}_{d}' for s, d, _ in D.test_files()]
P = {f'{s}_{d}': DS.build_test_file(s, d, 'wide', seed=0)[0] for s, d, _ in D.test_files()}
bins = [(5, 15), (15, 25), (25, 35), (35, 50), (50, 75), (75, 100)]
res = {}
for m in ['dfm3_csi', 'dfm5', 'dfm6c']:
    zs = [np.load(f) for f in sorted(glob.glob(f'res/scores/HY/{m}_s*.npz'))]
    S = np.concatenate([np.mean([z[f'wide|{f}'] for z in zs], 0) for f in FILES])
    y = np.concatenate([P[f]['y'] for f in FILES]); a = np.concatenate([P[f]['age'] for f in FILES])
    L = (y == 0)
    thr = np.quantile(S[L & (a >= 5) & (a < 15)], 0.99)
    far = [float((S[L & (a >= lo) & (a < hi)] > thr).mean()) for lo, hi in bins]
    q99 = [float(np.quantile(S[L & (a >= lo) & (a < hi)], 0.99)) for lo, hi in bins]
    res[m] = dict(far=far, q99=q99)
    print(m, 'FAR at fixed threshold per bin', np.round(100 * np.array(far), 2))
json.dump(dict(bins=bins, res=res), open('res/film_norm_v9.json', 'w'), indent=1)
