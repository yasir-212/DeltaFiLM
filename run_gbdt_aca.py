"""GBDT+ctx control with the same capability-aware (C2 power-forging) augmentation as DeltaFiLM-v3.
Usage: python run_gbdt_aca.py <regime>"""
import os, sys
import numpy as np
sys.path.insert(0, '/home/claude/work')
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from dfv2 import dataset as DS, data as D, train as T

regime = sys.argv[1]
OUT = f'/home/claude/work/res/scores/{regime}'
tr, va, vs = DS.build_train_val(regime, seed=0)
tests = {p: {f'{s}_{d}': DS.build_test_file(s, d, p, seed=0)[0] for s, d, _ in D.test_files()} for p in ['short', 'mixed', 'legacy', 'wide']}


def forge_hc(d, seed):
    """Forge the power features of a random half of impostor rows (hc cols 11 snr_probe, 20 dRSSI)."""
    rng = np.random.default_rng(seed)
    X = d['hc'].copy()
    att = np.where((d['y'] == 1) & (rng.random(len(d['y'])) < 0.5))[0]
    for sc in np.unique(d['scen']):
        a = att[d['scen'][att] == sc]
        leg = np.where((d['scen'] == sc) & (d['y'] == 0))[0]
        if len(a) == 0 or len(leg) == 0:
            continue
        pick = leg[rng.integers(len(leg), size=len(a))]
        X[a, 11] = X[a, 10] + (X[pick, 11] - X[pick, 10])
        X[a, 20] = X[pick, 20]
    return X


sel = vs  # v4: every learned detector early-stops on the surrogate validation pairs (no impostor frames)
for seed in range(3):
    Xtr = np.concatenate([tr['hc'], forge_hc(tr, seed)])
    ytr = np.concatenate([tr['y'], tr['y']])
    clf = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=31, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.8, reg_lambda=1.0, random_state=seed, n_jobs=2, verbose=-1)
    clf.fit(Xtr, ytr, eval_set=[(sel['hc'], sel['y'])], eval_metric='auc', callbacks=[lgb.early_stopping(100, verbose=False)])
    fn = lambda d: clf.predict_proba(d['hc'])[:, 1] if len(d['y']) else np.zeros(0)
    res = {'val_real': fn(va), 'val_sur': fn(vs)}
    for p, dd in tests.items():
        for k, d in dd.items():
            res[f'{p}|{k}'] = fn(d)
    np.savez_compressed(f'{OUT}/gbdt_ctx_aca_s{seed}.npz', **res)
    clf.booster_.save_model(f'/home/claude/work/res/ckpt/{regime}/gbdt_ctx_aca_s{seed}.txt')
    print('gbdt_ctx_aca', seed, round(roc_auc_score(va['y'], res['val_real']), 4), flush=True)
