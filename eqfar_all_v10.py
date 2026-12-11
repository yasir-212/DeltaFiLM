"""v10: equal-FAR (leave-one-capture-out) clean detection for every detector of main Table 2, so that detection is
compared at the same realized false-alarm level. Ensembles = mean of seed scores (as everywhere in the paper).
Output res/security/eqfar/loco_all_v10.json"""
import sys, glob, json
import numpy as np
sys.path.insert(0, '/home/claude/work')
from dfv2 import dataset as DS, classical as C, data as D
E = np.load('/home/claude/work/res/security/eqfar/dfm6c.npz'); CAPS = sorted({k.split('|')[0] for k in E.files})
Y = {c: E[f'{c}|y'] for c in CAPS}
NAMES = ['pearson', 'npw_age', 'neuralpred', 'litenp', 'cnn', 'fcn', 'mlp', 'dfm3_csi', 'mlp_ctx', 'mlp_ctx_aca', 'mlp_ctx_adv',
         'dfm5', 'dfm2i', 'mlp6c', 'dfm6c']
ALPHAS = [0.005, 0.01, 0.05]


def conformal_thr(L, a):
    n = len(L); k = int(np.ceil((n + 1) * (1 - a)))
    return np.inf if k > n else np.sort(L)[k - 1]


def scores(name):
    if name == 'pearson':
        out = {}
        for s, d, _ in D.test_files():
            dd = DS.build_test_file(s, d, 'short', seed=0)[0]; out[f'{s}_{d}'] = C.pearson(dd)
        return out
    fs = sorted(glob.glob(f'/home/claude/work/res/scores/HY/{name}_s*.npz'))
    return {c: np.mean([np.load(f)[f'short|{c}'] for f in fs], 0) for c in CAPS}


res = {}
rng = np.random.default_rng(0)
for n in NAMES:
    sc = scores(n); r = {}
    for a in ALPHAS:
        per = {}
        for c in CAPS:
            L = np.concatenate([sc[g][Y[g] == 0] for g in CAPS if g != c]); t = conformal_thr(L, a)
            per[c] = ((sc[c][Y[c] == 0] > t).sum(), (Y[c] == 0).sum(), (sc[c][Y[c] == 1] > t).sum(), (Y[c] == 1).sum())
        agg = lambda fs: (sum(per[f][0] for f in fs) / sum(per[f][1] for f in fs), sum(per[f][2] for f in fs) / sum(per[f][3] for f in fs))
        far, pd = agg(CAPS)
        boots = np.array([agg(list(rng.choice(CAPS, len(CAPS))))[1] for _ in range(2000)])
        r[str(a)] = dict(far=far, pd=pd, ci=[float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))])
    res[n] = r
    print(n, {a: (round(100 * v['far'], 2), round(100 * v['pd'], 1), [round(100 * x, 1) for x in v['ci']]) for a, v in r.items()}, flush=True)
json.dump(res, open('/home/claude/work/res/security/eqfar/loco_all_v10.json', 'w'), indent=1, default=float)
