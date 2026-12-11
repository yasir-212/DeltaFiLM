"""Validation-only evaluation of guaranteed OR-fusion (min-p) of a CSI-only detector and a power-only detector.
p-values are legitimate-tail probabilities estimated on legitimate validation pairs; fused score = -log(2*min(p)).
Usage: python val_orfusion.py <csi_method> <seed>"""
import json, sys
import numpy as np
sys.path.insert(0, '/home/claude/work')
import torch
torch.set_num_threads(2)
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from dfv2 import dataset as DS, models as M, train as T

meth, seed = sys.argv[1], int(sys.argv[2])
tr, va, vs = DS.build_train_val('HY', seed=0)
vaF = T.forged_copy(va)
CFG = json.load(open('/home/claude/work/final_config.json'))['methods'][meth]
kw = dict(CFG.get('kw', {}))
if CFG['arch'] in ('deltafilm', 'mlp') and CFG.get('ctx') is not None:
    kw['cdim'] = len(CFG['ctx'])
m = M.build(CFG['arch'], **kw); m.load_state_dict(torch.load(f'/home/claude/work/res/ckpt/HY/{meth}_s{seed}.pt')); m.eval()
PW = [0, 1, 2, 3, 4]  # power-only detector: GBDT on the reception context alone
g = lgb.LGBMClassifier(n_estimators=1000, learning_rate=0.03, num_leaves=15, random_state=seed, n_jobs=2, verbose=-1)
g.fit(tr['ctx'][:, PW], tr['y'], eval_set=[(va['ctx'][:, PW], va['y'])], eval_metric='auc',
      callbacks=[lgb.early_stopping(100, verbose=False)])
legit = {k: v[vs['y'] == 0] for k, v in vs.items()}
L_csi = np.sort(T.predict(m, legit, CFG.get('ctx')))
L_pw = np.sort(g.predict_proba(legit['ctx'][:, PW])[:, 1])


def pval(L, s):  # legitimate tail probability P(S_legit >= s), smoothed
    return (len(L) - np.searchsorted(L, s, side='left') + 1) / (len(L) + 1)


def fused(d):
    p1 = pval(L_csi, T.predict(m, d, CFG.get('ctx')))
    p2 = pval(L_pw, g.predict_proba(d['ctx'][:, PW])[:, 1])
    return -np.log(2 * np.minimum(p1, p2)), p1, p2


def pf(d, s, short=False):
    a = []
    for f in np.unique(d['file']):
        mm = d['file'] == f
        if short: mm &= d['age'] < 15
        a.append(roc_auc_score(d['y'][mm], s[mm]))
    return float(np.mean(a))


for name, d in [('clean', va), ('forged', vaF)]:
    s, p1, p2 = fused(d)
    print(f'{meth}+power OR-fusion {name}: mixed {pf(d, s):.4f} short {pf(d, s, True):.4f} | CSI alone mixed {pf(d, -p1):.4f} '
          f'| power alone mixed {pf(d, -p2):.4f} | PD@5% (reject if min p<=.025): {(np.minimum(p1, p2)[d["y"] == 1] <= 0.025).mean():.3f} '
          f'FAR {(np.minimum(p1, p2)[d["y"] == 0] <= 0.025).mean():.3f}')
