"""v19: evaluation of the validation-tuned published baselines (cnn_tuned, litenp_tuned, fcn_tuned; final_config.json) with exactly the
rules of the paper: (1) benchmark P_D at 0.5% and 1% FAR with LOCO conformal thresholds on five-seed ensembles
(eqfar_all_v10 rule); (2) two-way cluster-robust comparison of DeltaFiLM-C under C2* with their clean per-capture AUC
(analyses_v19 rule); (3) external Arm A zero-shot (P_mixed): mean per-stream AUC and ROC-based P_D at exactly 1% FAR
(analyses_v15 rule). Seed-mean AUC/EER/min/0.25 lambda come from analyze.py (PREFIX=v19tuned).
Output: res/tuned_v19.json"""
import sys, glob, json, pickle
import numpy as np, torch
sys.path.insert(0, '/home/claude/work'); sys.path.insert(0, '/home/claude/work/extval')
torch.set_num_threads(2)
from sklearn.metrics import roc_auc_score, roc_curve
import analyses_v19 as A19
import run_security as RS
from dfv2 import train as T
W = '/home/claude/work'; SC = f'{W}/res/scores/HY'
NAMES = ['cnn_tuned', 'litenp_tuned', 'fcn_tuned', 'cnn', 'litenp', 'fcn']


def conformal_thr(L, a):
    n = len(L); k = int(np.ceil((n + 1) * (1 - a)))
    return np.inf if k > n else np.sort(L)[k - 1]


def pd_at(y, s, far=0.01):
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.max(tpr[fpr <= far]))


import os
out = json.load(open(f'{W}/res/tuned_v19.json')) if os.path.isfile(f'{W}/res/tuned_v19.json') else {}  # keep entries added by other scripts
CAPS, Y = A19.CAPS, A19.Y
caps_, groups, counts, packs = pickle.load(open(f'{W}/res_ext/zenodo14212401/cache/packs.pkl', 'rb'))
names = sorted(packs['mixed'].keys())
for m in NAMES:
    fs = sorted(glob.glob(f'{SC}/{m}_s[0-9].npz'))
    ens = {c: np.mean([np.load(f)[f'short|{c}'] for f in fs], 0) for c in CAPS}
    r = {'n_seeds': len(fs)}
    for a in (0.005, 0.01):
        det = tot = fa = nl = 0
        for c in CAPS:
            L = np.concatenate([ens[g][~Y[g]] for g in CAPS if g != c]); t = conformal_thr(L, a)
            det += int((ens[c][Y[c]] > t).sum()); tot += int(Y[c].sum()); fa += int((ens[c][~Y[c]] > t).sum()); nl += int((~Y[c]).sum())
        r[f'pd_{a}'] = det / tot; r[f'far_{a}'] = fa / nl
    ens_auc = np.array([roc_auc_score(Y[c], ens[c]) for c in CAPS])
    r['ens_auc'] = float(ens_auc.mean())
    dfc_adv = np.array([roc_auc_score(Y[c], A19.Z[f'{c}|adapt']) for c in CAPS])
    r['dfmC_c2_minus_clean'] = A19.summarize(dfc_adv - ens_auc)
    # external Arm A, zero-shot, five-seed ensemble
    models = [RS.load_model(m, s) for s in range(len(fs))]
    au, pdv = [], []
    for n in names:
        d = packs['mixed'][n]
        s = np.mean([T.predict(mm, d, cc) for mm, cc in models], 0)
        au.append(roc_auc_score(d['y'], s)); pdv.append(pd_at(d['y'], s))
    r['ext_auc'] = float(np.mean(au)); r['ext_pd_eqfar'] = float(np.mean(pdv)); r['ext_per_stream_auc'] = [float(x) for x in au]
    out[m] = r
    print(m, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k not in ('dfmC_c2_minus_clean', 'ext_per_stream_auc')},
          'two-way', round(r['dfmC_c2_minus_clean']['mean'], 4), [round(x, 4) for x in r['dfmC_c2_minus_clean']['ci']],
          round(r['dfmC_c2_minus_clean']['p'], 4), r['dfmC_c2_minus_clean']['wins'], flush=True)
json.dump(out, open(f'{W}/res/tuned_v19.json', 'w'), indent=1, default=float)
