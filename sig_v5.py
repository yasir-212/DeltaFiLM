"""Per-capture paired Wilcoxon tests for the security comparisons reported in Section VIII (writes sig_v5.csv)."""
import json, numpy as np, pandas as pd
from scipy.stats import wilcoxon
import sys; sys.path.insert(0, '/home/claude/work')
from dfv2 import metrics as Mx
d = pd.read_csv('/home/claude/work/res/security/attacks_v4.csv')
f = lambda m, a: np.array(json.loads(d[(d.method == m) & (d.attack == a)].auc_files.values[0]))
rows = []
for a, aa, b, bb in [('dfm6c', 'power_adapt', 'dfm3_csi', 'clean'), ('dfm6c', 'power_adapt', 'mlp_ctx_adv', 'power_adapt'),
                     ('dfm6c', 'power_adapt', 'dfm5', 'power_adapt'), ('dfm6c', 'power_adapt', 'dfm5c', 'power_adapt'),
                     ('dfm6c', 'adapt+shape1', 'dfm3_csi', 'shape1'), ('dfm6c', 'adapt+shape1', 'mlp_ctx_adv', 'adapt+shape1'),
                     ('mlp6c', 'power_adapt', 'dfm3_csi', 'clean'), ('mlp6c', 'power_adapt', 'mlp_ctx_adv', 'power_adapt'),
                     ('dfm6c', 'power_adapt', 'mlp6c', 'power_adapt')]:
    dd = f(a, aa) - f(b, bb)
    rows.append(dict(a=f'{a}:{aa}', b=f'{b}:{bb}', diff=dd.mean(), wins=int((dd > 0).sum()), p=wilcoxon(dd).pvalue))
z = np.load('/home/claude/work/res/security/eqfar/dfm6c.npz'); zc = np.load('/home/claude/work/res/security/eqfar/dfm3_csi.npz')
fl, cs = [], []
for k in sorted({k.split('|')[0] for k in z.files}):
    y = z[f'{k}|y']; I = z[f'{k}|sc'][y == 1]; L = np.sort(z[f'{k}|clean'][y == 0])
    fl.append(0.5 * (np.searchsorted(L, I, 'left').sum() + np.searchsorted(L, I, 'right').sum()) / (len(I) * len(L)))
    cs.append(Mx.auc(zc[f'{k}|y'], zc[f'{k}|clean']))
dd = np.array(fl) - np.array(cs)
rows.append(dict(a='dfm6c:certified_floor', b='dfm3_csi:clean', diff=dd.mean(), wins=int((dd > 0).sum()), p=wilcoxon(dd).pvalue))
pd.DataFrame(rows).to_csv('/home/claude/work/res/security/sig_v5.csv', index=False)
print(pd.DataFrame(rows).round(5).to_string())
