"""v26 (round-3 review P1-1): paired comparison of DeltaFiLM-C (dfm6c) with its power-blind counterpart DeltaFiLM-I
(dfm2i) under C2* on the 28 benchmark test captures (P_short, five-seed ensembles, the stored scores of Tables 5/8).
Per capture: delta AUC under C2*, and the per-capture contribution to the pooled detection difference at 1% FAR with
the LOCO conformal thresholds of eqfar_loco_v8.py (u_c = 28 * n_I,c / sum n_I * (P_D,C - P_D,I)_c, whose mean is the
pooled difference). Two-way cluster-robust t interval (environment x separation, df 3), wild cluster bootstrap over
environments, captures won, and a capture-level cluster bootstrap. Also the clean differences, for context.
-> res/paired_ci_v26.json"""
import sys, json
import numpy as np
sys.path.insert(0, '/home/claude/work')
import analyses_v19 as A9
from eqfar_loco_v8 import conformal_thr
OUT = '/home/claude/work/res/security/eqfar'


def load(name):
    z = np.load(f'{OUT}/{name}.npz')
    return {c: {k: z[f'{c}|{k}'] for k in ('y', 'clean', 'adapt')} for c in A9.CAPS}


def per_capture(D, a=0.01):
    auc_c, auc_a, dc, da, ni = [], [], [], [], []
    for c in A9.CAPS:
        y = D[c]['y']
        auc_c.append(A9.auc(y, D[c]['clean'])); auc_a.append(A9.auc(y, D[c]['adapt']))
        L = np.concatenate([D[g]['clean'][D[g]['y'] == 0] for g in A9.CAPS if g != c]); t = conformal_thr(L, a)
        ni.append((y == 1).sum()); dc.append((D[c]['clean'][y == 1] > t).sum()); da.append((D[c]['adapt'][y == 1] > t).sum())
    return {k: np.array(v, float) for k, v in dict(auc=auc_c, auc_adv=auc_a, dc=dc, da=da, ni=ni).items()}


A_, B_ = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ('dfm6c', 'dfm2i')
C, I = per_capture(load(A_)), per_capture(load(B_))
assert (C['ni'] == I['ni']).all()
w = C['ni'] / C['ni'].sum() * len(C['ni'])
res = {}
res['auc_adv'] = A9.summarize(C['auc_adv'] - I['auc_adv'])
res['auc_clean'] = A9.summarize(C['auc'] - I['auc'])
res['pd_adv'] = A9.summarize(w * (C['da'] - I['da']) / C['ni'])
res['pd_clean'] = A9.summarize(w * (C['dc'] - I['dc']) / C['ni'])
rng = np.random.default_rng(0); B = 4000
for k, (a, b) in {'pd_adv': ('da', 'da'), 'pd_clean': ('dc', 'dc')}.items():
    boots = []
    for _ in range(B):
        idx = rng.integers(0, len(C['ni']), len(C['ni']))
        boots.append((C[a][idx].sum() - I[b][idx].sum()) / C['ni'][idx].sum())
    res[k]['capture_bootstrap_ci'] = [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]
res['pooled'] = {'pd_adv_C': float(C['da'].sum() / C['ni'].sum()), 'pd_adv_I': float(I['da'].sum() / I['ni'].sum()),
                 'pd_C': float(C['dc'].sum() / C['ni'].sum()), 'pd_I': float(I['dc'].sum() / I['ni'].sum()),
                 'auc_adv_C': float(C['auc_adv'].mean()), 'auc_adv_I': float(I['auc_adv'].mean())}
for k, r in res.items():
    if k != 'pooled':
        print(k, f"{r['mean']:+.4f} two-way [{r['ci'][0]:+.4f},{r['ci'][1]:+.4f}] p={r['p']:.3f} wild={r['p_wild_env']:.3f} wins={r['wins']}/28",
              r.get('capture_bootstrap_ci', ''))
print(res['pooled'])
fn = '/home/claude/work/res/paired_ci_v26.json' if (A_, B_) == ('dfm6c', 'dfm2i') else f'/home/claude/work/res/paired_ci_v26_{A_}_{B_}.json'
json.dump(res, open(fn, 'w'), indent=1, default=float)
