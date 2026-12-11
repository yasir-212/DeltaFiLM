"""v26: per-capture comparison of DeltaFiLM-C with the IBP-certified detectors (certified floor F against C2*, C2* AUC,
clean AUC; and the joint-set and CSI-ball IBP floors): two-way cluster-robust t (environment x separation, df 3),
wild cluster bootstrap and captures won. Also the post-hoc IBP floor of the uncertified DeltaFiLM. -> res/ibp_stats_v26.json"""
import sys, json
import numpy as np
sys.path.insert(0, '/home/claude/work')
import analyses_v19 as A9
OUT = '/home/claude/work/res/security/eqfar'


def xa(I, L):
    L = np.sort(L); return 0.5 * (np.searchsorted(L, I, 'left').sum() + np.searchsorted(L, I, 'right').sum()) / (len(I) * len(L))


def per_capture(name):
    z = np.load(f'{OUT}/{name}.npz'); r = {'clean': [], 'adapt': [], 'floor': [], 'floorJ': [], 'floorX': []}
    for c in A9.CAPS:
        y = z[f'{c}|y']; cl = z[f'{c}|clean']
        r['clean'].append(A9.auc(y, cl)); r['adapt'].append(A9.auc(y, z[f'{c}|adapt']))
        r['floor'].append(xa(z[f'{c}|sc'][y == 1], cl[y == 0]))
        for k, key in (('floorJ', 'scJ'), ('floorX', 'scX')):
            if f'{c}|{key}' in z.files:
                r[k].append(xa(z[f'{c}|{key}'][y == 1], cl[y == 0]))
    return {k: np.array(v) for k, v in r.items() if v}


C = per_capture('dfm6c'); res = {}
for m in sys.argv[1].split(','):
    M = per_capture(m)
    res[m] = {'means': {k: float(v.mean()) for k, v in M.items()}}
    for k in ('clean', 'adapt', 'floor'):
        r = A9.summarize(C[k] - M[k]); res[m][k] = r
        print(m, k, f"C {C[k].mean():.4f} {m} {M[k].mean():.4f} diff {r['mean']:+.4f} [{r['ci'][0]:+.4f},{r['ci'][1]:+.4f}] p={r['p']:.3g} wild={r['p_wild_env']:.3f} wins={r['wins']}/28")
    if 'floorJ' in M:
        print(m, 'joint floor', round(M['floorJ'].mean(), 4), 'CSI-ball floor', round(M['floorX'].mean(), 4))
json.dump(res, open('/home/claude/work/res/ibp_stats_v26.json', 'w'), indent=1, default=float)
