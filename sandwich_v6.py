"""Near-minimax sandwich and finite-sample certificate quantities (test, P_short, seed ensembles; inference only).
AUC(s^C): CSI term alone; floor: P(s^C_I > S_L); rho = AUC(s^C) - floor (exact identity, Theorem 3).
Finite-sample: one-sided DKW/Hoeffding lower confidence bound on the certified detection rate at FAR alpha."""
import numpy as np, json
from dfv2 import metrics as Mx
OUT = 'res/security/eqfar'
res = {}
for n in ['dfm6c', 'mlp6c', 'dfm5c']:
    z = np.load(f'{OUT}/{n}.npz'); files = sorted({k.split('|')[0] for k in z.files})
    a_sc, a_fl, a_ad, a_cl, rho = [], [], [], [], []
    for f in files:
        y = z[f'{f}|y']; sc = z[f'{f}|sc']; S = z[f'{f}|clean']; ad = z[f'{f}|adapt']
        I, L = sc[y == 1], np.sort(S[y == 0])
        fl = 0.5 * (np.searchsorted(L, I, 'left').sum() + np.searchsorted(L, I, 'right').sum()) / (len(I) * len(L))
        a_sc.append(Mx.auc(y, sc)); a_fl.append(fl); a_ad.append(Mx.auc(y, ad)); a_cl.append(Mx.auc(y, S))
    y = np.concatenate([z[f'{f}|y'] for f in files]); sc = np.concatenate([z[f'{f}|sc'] for f in files])
    S = np.concatenate([z[f'{f}|clean'] for f in files])
    m = int((y == 1).sum()); nL = int((y == 0).sum())
    cert = {}
    for a in [0.005, 0.01, 0.02, 0.05, 0.1]:
        t = np.quantile(S[y == 0], 1 - a)
        p = float((sc[y == 1] > t).mean())
        for eta in [0.05]:
            eps = np.sqrt(np.log(1 / eta) / (2 * m))
            cert[str(a)] = dict(floor=p, lcb95=p - eps, eps=eps)
    res[n] = dict(auc_sc=float(np.mean(a_sc)), floor=float(np.mean(a_fl)), rho=float(np.mean(a_sc) - np.mean(a_fl)),
                  auc_adapt=float(np.mean(a_ad)), auc_clean=float(np.mean(a_cl)), m_imp=m, n_leg=nL, cert=cert,
                  far_dkw_eps_ncal1877=float(np.sqrt(np.log(1 / 0.05) / (2 * 1877))))
    print(n, json.dumps(res[n], indent=0)[:900])
json.dump(res, open(f'{OUT}/sandwich_v6.json', 'w'), indent=1)
