"""Design iteration on VALIDATION captures only. Usage: python sweep_val.py <worker_id> <n_workers> <out.csv>"""
import csv, json, os, sys, time
import numpy as np
sys.path.insert(0, '/home/claude/work')
import torch
torch.set_num_threads(1)
from sklearn.metrics import roc_auc_score
from dfv2 import dataset as DS, train as T, classical as C

wid, nw, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
ALL = [0, 1, 2, 3]
CFGS = []
for reg in ('HY', 'AG'):
    ms = 120 if reg in ('AG', 'HY') else None
    CFGS += [
        dict(tag=f'{reg}_film_age_snr', reg=reg, name='deltafilm', kw={}, ctx=[0, 1, 2], seed=0),
        dict(tag=f'{reg}_cnn_contrastive', reg=reg, name='cnn', kw=dict(channels=(16, 32), embed=32), ctx=None, seed=0, loss='contrastive'),
        dict(tag=f'{reg}_cnn_bce', reg=reg, name='cnn', kw=dict(channels=(16, 32), embed=32), ctx=None, seed=0),
        dict(tag=f'{reg}_litenp', reg=reg, name='litenp', kw={}, ctx=None, seed=0),
        dict(tag=f'{reg}_mlp', reg=reg, name='mlp', kw={}, ctx=None, seed=0),
    ]
CFGS += [dict(tag='AW_litenp', reg='AW', name='litenp', kw={}, ctx=None, seed=0),
         dict(tag='AW_cnn_bce', reg='AW', name='cnn', kw=dict(channels=(16, 32), embed=32), ctx=None, seed=0),
         dict(tag='AW_cnn_contrastive', reg='AW', name='cnn', kw=dict(channels=(16, 32), embed=32), ctx=None, seed=0, loss='contrastive')]
done = set()
if os.path.isfile(out):
    for r in csv.DictReader(open(out)):
        done.add((r['tag'], int(r['seed'])))
CFGS = [c for c in CFGS if c['name'] != 'fcn' and (c['tag'], c['seed']) not in done]
CFGS = [c for i, c in enumerate(CFGS) if i % nw == wid]

_cache = {}
def data(reg, seed):
    k = (reg, 0)
    if k not in _cache:
        _cache[k] = DS.build_train_val(reg, seed=0)
    return _cache[k]

def short_auc(va, s):
    a = []
    for f in np.unique(va['file']):
        m = (va['file'] == f) & (va['age'] < 15)
        if 0 < va['y'][m].sum() < m.sum():
            a.append(roc_auc_score(va['y'][m], s[m]))
    return float(np.mean(a))

def mixed_auc(va, s):
    return float(np.mean([roc_auc_score(va['y'][va['file'] == f], s[va['file'] == f]) for f in np.unique(va['file'])]))

new = not os.path.isfile(out)
with open(out, 'a', newline='') as fh:
    w = csv.writer(fh)
    if new:
        w.writerow(['tag', 'seed', 'val_mixed', 'val_short', 'val_sur', 'epochs', 'params', 'sec'])
    if wid == 0 and not any(t == 'pearson' for t, _ in done):
        tr, va, vs = data('AW', 0)
        for nm, fn in [('pearson', C.pearson), ('euclid', C.euclid)]:
            s = fn(va); w.writerow([nm, 0, mixed_auc(va, s), short_auc(va, s), mixed_auc(vs, fn(vs)), 0, 0, 0])
        wn = C.WhitenedNP().fit(tr); s = wn.score(va)
        w.writerow(['np_whitened', 0, mixed_auc(va, s), short_auc(va, s), mixed_auc(vs, wn.score(vs)), 0, 0, 0])
        wa = C.WhitenedNP(age_bins=[15, 25, 35, 50, 75]).fit(tr); s = wa.score(va)
        w.writerow(['np_whitened_age', 0, mixed_auc(va, s), short_auc(va, s), mixed_auc(vs, wa.score(vs)), 0, 0, 0])
        fh.flush()
    for c in CFGS:
        tr, va, vs = data(c['reg'], c['seed'])
        sel = vs if c['reg'] == 'AG' else va   # AG: attacker-agnostic model selection (surrogate validation)
        m, info = T.fit(c['name'], c['kw'], tr, sel, ctx_cols=c['ctx'], seed=c['seed'], lr=c.get('lr', 1e-3),
                        noise=c.get('noise', 0.0), epochs=40, patience=6, loss=c.get('loss', 'bce'),
                        max_steps_per_epoch=120 if c['reg'] in ('AG', 'HY') else None)
        s = T.predict(m, va, c['ctx'])
        ss = T.predict(m, vs, c['ctx'])
        w.writerow([c['tag'], c['seed'], mixed_auc(va, s), short_auc(va, s), mixed_auc(vs, ss), info['epochs'], info['params'], round(info['seconds'])])
        fh.flush()
        print(c['tag'], c['seed'], round(mixed_auc(va, s), 4), round(short_auc(va, s), 4), flush=True)
