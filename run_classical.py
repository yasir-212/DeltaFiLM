"""Training-free detectors and the gradient-boosting baseline, scored with the same frozen protocols.
Usage: python run_classical.py <regime>"""
import os, sys
import numpy as np
sys.path.insert(0, '/home/claude/work')
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from dfv2 import dataset as DS, classical as C, data as D

regime = sys.argv[1]
OUT = f'/home/claude/work/res/scores/{regime}'
os.makedirs(OUT, exist_ok=True)
tr, va, vs = DS.build_train_val(regime, seed=0)
tests = {p: {f'{s}_{d}': DS.build_test_file(s, d, p, seed=0)[0] for s, d, _ in D.test_files()}
         for p in ['short', 'mixed', 'legacy', 'wide']}
CSI_ONLY = [i for i in range(21) if i not in (10, 11, 20)]


def dump(name, fn):
    res = {'val_real': fn(va), 'val_sur': fn(vs)}
    for p, dd in tests.items():
        for k, d in dd.items():
            res[f'{p}|{k}'] = fn(d)
    np.savez_compressed(f'{OUT}/{name}_s0.npz', **res)
    print(name, 'val AUC', round(roc_auc_score(va['y'], res['val_real']), 4), flush=True)


dump('pearson', C.pearson)
dump('euclid', C.euclid)
wn = C.WhitenedNP().fit(tr)
dump('npw', wn.score)
wa = C.WhitenedNP(age_bins=[15, 25, 35, 50, 75]).fit(tr)
dump('npw_age', wa.score)
sel = vs  # v4: every learned detector early-stops on the surrogate validation pairs (no impostor frames)
for tag, cols in [('gbdt_csi', CSI_ONLY), ('gbdt_ctx', list(range(21)))]:
    for seed in range(3):
        clf = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=31, subsample=0.8,
                                 subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=seed,
                                 n_jobs=1, verbose=-1)
        clf.fit(tr['hc'][:, cols], tr['y'], eval_set=[(sel['hc'][:, cols], sel['y'])], eval_metric='auc',
                callbacks=[lgb.early_stopping(100, verbose=False)])
        res_fn = lambda d, clf=clf, cols=cols: clf.predict_proba(d['hc'][:, cols])[:, 1] if len(d['y']) else np.zeros(0)
        res = {'val_real': res_fn(va), 'val_sur': res_fn(vs)}
        for p, dd in tests.items():
            for k, d in dd.items():
                res[f'{p}|{k}'] = res_fn(d)
        np.savez_compressed(f'{OUT}/{tag}_s{seed}.npz', **res)
        print(tag, seed, 'iters', clf.best_iteration_, 'val AUC', round(roc_auc_score(va['y'], res['val_real']), 4), flush=True)
