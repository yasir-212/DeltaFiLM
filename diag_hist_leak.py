import sys, numpy as np
sys.path.insert(0, '/home/claude/work')
from sklearn.metrics import roc_auc_score
from dfv2 import data as D, pairs as P, features as F
for s, cap in D.train_captures((2, 3, 4)):
    v = F.PacketView(cap); A = v.amp
    for lo, hi in [(5, 15), (5, 100)]:
        pr = P.history_matched(cap, lo, hi, 12, seed=0, hbin_ms=float(sys.argv[1]))
        r, p, r2, y = pr['ref'], pr['prb'], pr['ref2'], pr['y']
        e = ((A[p] - A[r]) ** 2).sum(1); e0 = ((A[r] - A[r2]) ** 2).sum(1)
        print(f'S{s} [{lo},{hi}] n={len(y)} AUC age={roc_auc_score(y, pr["age_ms"]):.3f} hgap={roc_auc_score(y, pr["hgap_ms"]):.3f} '
              f'e0={roc_auc_score(y, e0):.3f} | single={roc_auc_score(y, e):.4f} histnorm={roc_auc_score(y, np.log(e+1e-4)-0.5*np.log(e0+1e-4)):.4f}')
