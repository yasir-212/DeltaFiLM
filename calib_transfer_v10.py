"""v10: does a threshold calibrated on anchor-to-anchor pairs transfer to the PLA decisions? (frozen models, no selection)
For each impostor-free stream (real validation and test), the calibration distribution is the set of scores of protected
frames against the previous protected frame after the warm-up (the pool of Algorithm S3), and the decision scores are the
scores of the station's unprotected frames decided by PLA in the replay (chain and anchor-first, q in {0.75, 0.5, 0.25}).
Reported: the probability integral transform u = F_cal(s_dec) per stream and the pooled exceedance P(u > 1 - b) for
nominal levels b; exceedance <= b for every b means the decision scores are stochastically no larger than the
calibration scores, the condition of Proposition S6 (conservative transfer). Output res/security/calib_transfer_v10.json"""
import sys, os, json
import numpy as np
sys.path.insert(0, '/home/claude/work')
import torch; torch.set_num_threads(1)
from dfv2 import stream as S
import stream_v7 as V7
import stream_v10 as V
import report_v10 as R
LEVELS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
NAMES = ['dfm6c', 'dfm2i', 'mlp_ctx', 'dfm3_csi', 'cnn']
CFG = [('chain', 0.5, 'v9'), ('chain', 0.75, 'v9'), ('chain', 0.25, 'v9'), ('anchorfirst', 0.5, 'v10'), ('anchorfirst', 0.75, 'v10'), ('anchorfirst', 0.25, 'v10')]
res = {'levels': LEVELS}
for kind in ('test', 'val'):
    strm = dict(V7.streams(kind))
    for name in NAMES:
        sc = V7.load(name); runs = {ver: R.load(kind, name, 'none', ver) for ver in ('v9', 'v10')}
        cal_cache = {}
        for mode, q, ver in CFG:
            X = runs[ver].get((mode, q, 'h0'))
            if not X:
                continue
            U = []
            for tag, x in X.items():
                v = strm[tag]; v0 = S.bob_only(v)
                seed = 900 + 7 * int(tag[-1]) if kind == 'val' else 1000 * int(tag.split('_')[0]) + int(tag.split('_')[1])
                key = (tag, q)
                if key not in cal_cache:
                    prot0 = V.protect_mask(v, q, seed)[np.where(~v.cap.is_mal)[0]]
                    pidx = np.where(prot0)[0][V.N0:]
                    r, p = pidx[:-1], pidx[1:]
                    cal_cache[key] = np.sort(sc.batch(v0, r, p, v0.t_ms[p] - v0.t_ms[r]))
                cal = cal_cache[key]; sd = x['score'][x['dec'].astype(bool)].astype(np.float64)
                U.append(np.searchsorted(cal, sd, side='right') / (len(cal) + 1))
            u = np.concatenate(U)
            res[f'{kind}|{name}|{mode}|{q}'] = dict(n=int(len(u)), exceed=[float((u > 1 - b).mean()) for b in LEVELS])
            print(kind, name, mode, q, len(u), [round(100 * e, 2) for e in res[f'{kind}|{name}|{mode}|{q}']['exceed']], flush=True)
json.dump(res, open('/home/claude/work/res/security/calib_transfer_v10.json', 'w'), indent=1)
