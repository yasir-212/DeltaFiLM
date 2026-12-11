"""v14: P_wide (and P_short) score vectors of the added published baselines for the figures (frozen models)."""
import sys, os
import numpy as np, torch
sys.path.insert(0, '/home/claude/work')
torch.set_num_threads(1)
from dfv2 import dataset as DS, data as D, train as T
import run_security as RS
import baselines_v14 as B
OUT = '/home/claude/work/res/scores/HY/bl14_{}.npz'
proto = sys.argv[1]
fcn = [RS.load_model('fcn', s) for s in range(3)]
lit = [RS.load_model('litenp', s) for s in range(5)]
npw, npr = B.NPW(), B.NeuralPred()
store = {}
for s, dc, _ in D.test_files():
    d, v = DS.build_test_file(s, dc, proto, seed=0)
    f = f'{s}_{dc}'
    store[f'fcn|{f}'] = np.mean([T.predict(m, d, c) for m, c in fcn], 0)
    store[f'litenp|{f}'] = np.mean([T.predict(m, d, c) for m, c in lit], 0)
    store[f'npw_age|{f}'] = npw.score(d)
    store[f'neuralpred|{f}'] = npr.score(d, v)
    store[f'pearson|{f}'] = B.PearsonS().score(d)
    print(proto, f, flush=True)
np.savez_compressed(OUT.format(proto), **store)
