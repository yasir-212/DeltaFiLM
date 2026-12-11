"""Leave-one-environment-out: train (HY) on three environments' training captures, test on the held-out
environment's seven test captures. Usage: python run_loeo.py"""
import json, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, '/home/claude/work')
import torch
torch.set_num_threads(2)
import lightgbm as lgb
from dfv2 import dataset as DS, data as D, train as T, metrics as Mx, classical as C

CFG = json.load(open('/home/claude/work/final_config.json'))
OUT = '/home/claude/work/res/loeo_v4.csv'
done = set()
if os.path.isfile(OUT):
    for r in pd.read_csv(OUT).itertuples():
        done.add((r.heldout, r.method, r.seed))
JOBS = [('pearson', 0), ('gbdt_ctx', 0), ('dfm5', 0), ('mlp_ctx_adv', 0), ('dfm3_csi', 0), ('dfm5c', 0), ('cnn', 0)]
for held in (1, 2, 3, 4):
    train_sc = tuple(s for s in (1, 2, 3, 4) if s != held)
    tr, va, vs = DS.build_train_val('HY', seed=0, scenarios=train_sc)
    tests = {p: {d: DS.build_test_file(held, d, p, seed=0)[0] for d in D.DISTANCES_CM} for p in ('short', 'mixed')}
    for m, seed in JOBS:
        if (held, m, seed) in done:
            continue
        if m == 'pearson':
            fn = C.pearson
        elif m == 'gbdt_ctx':
            clf = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=31, subsample=0.8, subsample_freq=1,
                                     colsample_bytree=0.8, reg_lambda=1.0, random_state=seed, n_jobs=2, verbose=-1)
            clf.fit(tr['hc'], tr['y'], eval_set=[(vs['hc'], vs['y'])], eval_metric='auc',
                    callbacks=[lgb.early_stopping(100, verbose=False)])
            fn = lambda d, clf=clf: clf.predict_proba(d['hc'])[:, 1]
        else:
            spec = CFG['methods'][m]
            model, _ = T.fit(spec['arch'], spec.get('kw', {}), tr, vs, ctx_cols=spec.get('ctx'), seed=seed,
                             loss=spec.get('loss', 'bce'), max_steps_per_epoch=spec.get('max_steps'),
                             forge_p=spec.get('forge_p', 0.0), robust_select=spec.get('robust', False),
                             forge_worst=spec.get('worst', 0), aux_csi=spec.get('aux', 0.0))
            fn = lambda d, model=model, ctx=spec.get('ctx'): T.predict(model, d, ctx)
        row = dict(heldout=held, method=m, seed=seed)
        for p, dd in tests.items():
            row[f'auc_{p}'] = float(np.mean([Mx.auc(d['y'], fn(d)) for d in dd.values()]))
        print(row, flush=True)
        pd.DataFrame([row]).to_csv(OUT, mode='a', header=not os.path.isfile(OUT), index=False)
