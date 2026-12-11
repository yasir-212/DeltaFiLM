"""Validation-only experiments for v3. Usage: python val_v3.py <out.csv> <spec> [<spec> ...]
spec = name|arch|kw_json|ctx|forge_p|robust|seed"""
import sys, csv, json, os, time
sys.path.insert(0, '/home/claude/work')
import torch; torch.set_num_threads(2)
import numpy as np
from sklearn.metrics import roc_auc_score
from dfv2 import dataset as DS, train as T
out = sys.argv[1]
tr, va, vs = DS.build_train_val('HY', seed=0)
vaF = T.forged_copy(va)
def pf(d, s, short=False):
    a = []
    for f in np.unique(d['file']):
        m = d['file'] == f
        if short: m &= d['age'] < 15
        a.append(roc_auc_score(d['y'][m], s[m]))
    return float(np.mean(a))
done = set()
if os.path.isfile(out):
    done = {r['name'] + '|' + r['seed'] for r in csv.DictReader(open(out))}
for spec in sys.argv[2:]:
    name, arch, kw, ctx, fp, rob, seed = spec.split('|')
    if f'{name}|{seed}' in done: continue
    kw = json.loads(kw); ctx = None if ctx == 'none' else [int(c) for c in ctx.split(',')]
    t0 = time.time()
    m, info = T.fit(arch, kw, tr, va, ctx_cols=ctx, seed=int(seed), max_steps_per_epoch=120,
                    forge_p=float(fp), robust_select=rob == '1', loss=('contrastive' if arch in ('cnn', 'fcn') else 'bce'))
    s, sF = T.predict(m, va, ctx), T.predict(m, vaF, ctx)
    row = dict(name=name, seed=seed, mixed=pf(va, s), mixed_forged=pf(vaF, sF), short=pf(va, s, True),
               short_forged=pf(vaF, sF, True), epochs=info['epochs'], params=info['params'], sec=round(time.time() - t0))
    print(row, flush=True)
    new = not os.path.isfile(out)
    with open(out, 'a', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(row)); 
        if new: w.writeheader()
        w.writerow(row)
