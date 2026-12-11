"""v21: per-capture comparison of DeltaFiLM-C with the monotone baselines (F, C2* AUC, clean AUC): two-way
cluster-robust t (environment x separation, df 3), wild cluster bootstrap and captures won. -> res/mono_v21_stats.json"""
import sys, json
import numpy as np
sys.path.insert(0, '/home/claude/work')
import analyses_v19 as A9
OUT = '/home/claude/work/res/security/eqfar'


def per_capture(name):
    z = np.load(f'{OUT}/{name}.npz'); r = {'clean': [], 'adapt': [], 'floor': []}
    for c in A9.CAPS:
        y = z[f'{c}|y']; cl = z[f'{c}|clean']
        r['clean'].append(A9.auc(y, cl)); r['adapt'].append(A9.auc(y, z[f'{c}|adapt']))
        L = np.sort(cl[y == 0]); I = z[f'{c}|sc'][y == 1]
        r['floor'].append(0.5 * (np.searchsorted(L, I, 'left').sum() + np.searchsorted(L, I, 'right').sum()) / (len(I) * len(L)))
    return {k: np.array(v) for k, v in r.items()}


C = per_capture('dfm6c'); res = {}
for m in ('dfmM3', 'dfmM5'):
    M = per_capture(m)
    res[m] = {k: A9.summarize(C[k] - M[k]) for k in ('clean', 'adapt', 'floor')}
    for k in ('clean', 'adapt', 'floor'):
        r = res[m][k]; print(m, k, f"{r['mean']:+.4f} [{r['ci'][0]:+.4f},{r['ci'][1]:+.4f}] p={r['p']:.3f} wild={r['p_wild_env']:.3f} wins={r['wins']}/28")
json.dump(res, open('/home/claude/work/res/mono_v21_stats.json', 'w'), indent=1)
