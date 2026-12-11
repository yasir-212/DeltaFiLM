"""Equal-FAR comparison (test ROC, pooled): certified floor of DeltaFiLM-C vs DeltaFiLM-CSI (power-blind, hence
trivially 'certified') and vs clean DeltaFiLM-C."""
import sys, glob
import numpy as np, torch
sys.path.insert(0, '/home/claude/work')
import run_sec_v4 as R
from dfv2 import dataset as DS, data as D, train as T
torch.set_num_threads(1)
obj = R.Neural('dfm5c')
SC = '/home/claude/work/res/scores/HY'
zs = [np.load(f) for f in sorted(glob.glob(f'{SC}/dfm3_csi_s[0-9].npz'))]
Y, S, Sc, Cs = [], [], [], []
for s_, dc, _ in D.test_files():
    d, v = DS.build_test_file(s_, dc, 'short', seed=0)
    S.append(obj.score(d, v)); Y.append(d['y'])
    with torch.no_grad():
        sc = []
        for mo, ctx in obj.models:
            mo.eval(); xr, xp, c, _ = T.to_t(d)
            sc.append(mo.csi(T.rel_tensor(xr, xp), c[:, ctx][:, 0:2]).numpy())
    Sc.append(np.mean(sc, 0))
    Cs.append(np.mean([z[f'short|{s_}_{dc}'] for z in zs], 0))
Y, S, Sc, Cs = map(np.concatenate, (Y, S, Sc, Cs))
print('alpha  floor(DeltaFiLM-C)  clean(DeltaFiLM-C)  CSI-only(DeltaFiLM-CSI)')
for a in [0.002, 0.005, 0.01, 0.02, 0.05, 0.1]:
    t = np.quantile(S[Y == 0], 1 - a); tc = np.quantile(Cs[Y == 0], 1 - a)
    print(f'{a:.3f}  {(Sc[Y==1] > t).mean():.4f}  {(S[Y==1] > t).mean():.4f}  {(Cs[Y==1] > tc).mean():.4f}')
