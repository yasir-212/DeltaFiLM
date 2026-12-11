import sys, numpy as np
sys.path.insert(0, '/home/claude/work')
from sklearn.metrics import roc_auc_score
from dfv2 import data as D, pairs as P, features as F
for s, cap in D.train_captures((2, 3, 4)):
    v = F.PacketView(cap); A = v.amp; t = v.t_ms
    bob = np.where(~cap.is_mal)[0]
    pr = P.gap_matched(cap, 5, 100, 12, seed=0)
    r, p, y = pr['ref'], pr['prb'], pr['y']
    pos = np.searchsorted(bob, r); ok = pos >= 1
    r, p, y = r[ok], p[ok], y[ok]; r2 = bob[pos[ok] - 1]
    e0 = ((A[r] - A[r2]) ** 2).sum(1); g0 = t[r] - t[r2]
    # is there a Mallory frame between r2 and r?
    mal_between = np.array([cap.is_mal[a:b].any() for a, b in zip(r2, r)])
    print(f'S{s}: AUC(e0 alone)={roc_auc_score(y, e0):.3f}  AUC(gap r2->r)={roc_auc_score(y, g0):.3f}  '
          f'AUC(Mallory between r2,r)={roc_auc_score(y, mal_between):.3f}')
