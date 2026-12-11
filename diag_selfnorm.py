# Validation-only check (training captures S2-S4, last-25% blocks): does the recent legitimate change normalize the probe change?
import sys, numpy as np
sys.path.insert(0, '/home/claude/work')
from sklearn.metrics import roc_auc_score
from dfv2 import data as D, pairs as P, features as F
for s, cap in D.train_captures((2, 3, 4)):
    v = F.PacketView(cap); A = v.amp; t = v.t_ms
    mva = P.time_block_mask(cap, 0.75, 1.0)
    bob = np.where(~cap.is_mal)[0]
    for lo, hi in [(5, 15), (5, 100)]:
        pr = P.gap_matched(cap, lo, hi, 12, seed=0, probe_mask=mva, ref_mask=mva)
        r, p, y = pr['ref'], pr['prb'], pr['y']
        pos = np.searchsorted(bob, r)
        r2 = bob[np.clip(pos - 1, 0, None)]
        ok = pos >= 1
        r, p, y, r2 = r[ok], p[ok], y[ok], r2[ok]
        e = ((A[p] - A[r]) ** 2).sum(1)
        e0 = ((A[r] - A[r2]) ** 2).sum(1)
        g0 = np.maximum(t[r] - t[r2], 1)
        rate = e0 / g0  # legit change per ms just before the reference
        a = t[p] - t[r]
        for name, sc in [('single', e), ('ratio e/e0', e / (e0 + 1e-3)), ('e - k*rate*age', e - 0.5 * rate * a), ('log e - 0.5 log e0', np.log(e + 1e-4) - 0.5 * np.log(e0 + 1e-4))]:
            print(f'S{s} [{lo},{hi}] {name:20s} AUC {roc_auc_score(y, sc):.4f}')
