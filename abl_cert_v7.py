"""v7: does FiLM help inside the CERTIFIED detector? dfm6c (FiLM-modulated CSI term) vs dfm6c_nofilm (CSI term without
state conditioning) vs dfm6c_late (state concatenated late). Same objective, seeds, selection rule. Test, P_short,
five-seed ensembles (res/security/eqfar), Output res/abl_cert_v7.json"""
import json, numpy as np
from scipy.stats import wilcoxon
import sys; sys.path.insert(0, '/home/claude/work')
from dfv2 import metrics as Mx, data as D
OUT = 'res/security/eqfar'
ALPHAS = [0.01, 0.02, 0.05]
res, per = {}, {}
for n in ['dfm6c', 'dfm6c_nofilm', 'dfm6c_late', 'mlp6c']:
    z = np.load(f'{OUT}/{n}.npz'); files = sorted({k.split('|')[0] for k in z.files})
    cl, ad, sc, fl = [], [], [], []
    for f in files:
        y = z[f'{f}|y']; S = z[f'{f}|clean']; A = z[f'{f}|adapt']; C = z[f'{f}|sc']
        I, L = C[y == 1], np.sort(S[y == 0])
        fl.append(0.5 * (np.searchsorted(L, I, 'left').sum() + np.searchsorted(L, I, 'right').sum()) / (len(I) * len(L)))
        cl.append(Mx.auc(y, S)); ad.append(Mx.auc(y, A)); sc.append(Mx.auc(y, C))
    y = np.concatenate([z[f'{f}|y'] for f in files]); S = np.concatenate([z[f'{f}|clean'] for f in files])
    A = np.concatenate([z[f'{f}|adapt'] for f in files]); C = np.concatenate([z[f'{f}|sc'] for f in files])
    L = S[y == 0]; thr = [np.quantile(L, 1 - a) for a in ALPHAS]
    res[n] = dict(auc_clean=float(np.mean(cl)), auc_adapt=float(np.mean(ad)), auc_sc=float(np.mean(sc)),
                  auc_floor=float(np.mean(fl)), rho=float(np.mean(sc) - np.mean(fl)),
                  pd_clean=[float((S[y == 1] > t).mean()) for t in thr], pd_adapt=[float((A[y == 1] > t).mean()) for t in thr],
                  floor=[float((C[y == 1] > t).mean()) for t in thr])
    per[n] = dict(cl=np.array(cl), ad=np.array(ad), fl=np.array(fl), sc=np.array(sc))
for b in ['dfm6c_nofilm', 'dfm6c_late', 'mlp6c']:
    for k in ['cl', 'ad', 'fl', 'sc']:
        d = per['dfm6c'][k] - per[b][k]
        res['dfm6c'][f'vs_{b}_{k}'] = dict(mean=float(d.mean()), wins=int((d > 0).sum()), p=float(wilcoxon(d).pvalue))
json.dump(dict(alphas=ALPHAS, res=res), open('res/abl_cert_v7.json', 'w'), indent=1)
for n, r in res.items():
    print(n, {k: (np.round(v, 4).tolist() if isinstance(v, list) else (round(v, 4) if isinstance(v, float) else v)) for k, v in r.items()})
