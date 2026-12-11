"""Diagnostic (not in paper): stronger physically consistent adaptive power attack.
Candidates: 64 legitimate pairs (as C2*) + received-power offsets dr in [-15, 15] dB (0.5 dB step) combined with the
noise-floor changes dnu of 6 legitimate pairs (dSNR = dr + dnu, since the attacker controls r but not the noise floor).
Usage: python diag_strong_attack.py <method> [n_files]"""
import sys, time, json
import numpy as np, pandas as pd, torch
sys.path.insert(0, '/home/claude/work')
import run_sec_v4 as R
from dfv2 import dataset as DS, data as D, metrics as Mx
torch.set_num_threads(2)
name = sys.argv[1]; nf = int(sys.argv[2]) if len(sys.argv) > 2 else 28
obj = R.Neural(name)
DR = np.arange(-15, 15.01, 0.5)

def cands(d, rng):
    leg = np.where(d['y'] == 0)[0]
    pick = leg[rng.choice(len(leg), min(64, len(leg)), replace=False)]
    c = np.stack([d['ctx'][pick, 2] - d['ctx'][pick, 1], d['ctx'][pick, 3], d['ctx'][pick, 4]], 1)
    dnu = (d['ctx'][pick[:6], 2] - d['ctx'][pick[:6], 1]) * 10 - d['ctx'][pick[:6], 3] * 3
    g = np.array([[(dr + nu) / 10, dr / 3, abs(dr) / 3] for nu in dnu for dr in DR])
    return np.concatenate([c, g], 0).astype(np.float32)

def adaptive(d, rng):
    s = obj.score(d, None).copy(); att = np.where(d['y'] == 1)[0]
    cand = cands(d, rng); nc = len(cand)
    out = np.empty(len(att))
    for k in range(0, len(att), 64):
        a = att[k:k + 64]
        big = {kk: np.repeat(v[a], nc, 0) for kk, v in d.items()}
        cc = np.tile(cand, (len(a), 1))
        big['ctx'][:, 2] = big['ctx'][:, 1] + cc[:, 0]; big['ctx'][:, 3] = cc[:, 1]; big['ctx'][:, 4] = cc[:, 2]
        out[k:k + len(a)] = obj.score(big, None).reshape(len(a), nc).min(1)
    s[att] = out
    return s

rows = []
t0 = time.time()
for s_, dc, _ in D.test_files()[:nf]:
    d, v = DS.build_test_file(s_, dc, 'short', seed=0)
    rng = np.random.default_rng(1000 * s_ + dc)
    sa = adaptive(d, rng)
    rows.append(dict(scen=s_, dist=dc, auc=Mx.auc(d['y'], sa)))
    print(name, s_, dc, round(rows[-1]['auc'], 4), f'{time.time()-t0:.0f}s', flush=True)
pd.DataFrame(rows).to_csv(f'/home/claude/work/res/security/diag_strong_{name}.csv', index=False)
print(name, 'mean strong-attack AUC', np.mean([r['auc'] for r in rows]))
