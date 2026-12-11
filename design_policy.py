"""Design the reference-maintenance policy on VALIDATION streams only (last 25% of the S2-S4 training captures, which
contain real impostor frames; models never trained on them). Selection rule fixed in advance:
  among configurations with stream FAR <= 3% and capture probability <= 1% of impostor frames, maximise P_D;
  ties -> fewer re-anchors per second.
Usage: python design_policy.py <method> <seed>"""
import itertools, json, sys
import numpy as np
import pandas as pd
sys.path.insert(0, '/home/claude/work')
import torch
torch.set_num_threads(2)
from dfv2 import data as D, dataset as DS, pairs as P, features as F, closedloop as CL, models as M, train as T

method, seed = sys.argv[1], int(sys.argv[2])
CFG = json.load(open('/home/claude/work/final_config.json'))['methods'][method]
kw = dict(CFG.get('kw', {})); kw['cdim'] = len(CFG['ctx']) if CFG.get('ctx') else 5
model = M.build(CFG['arch'], **kw)
ck = sys.argv[3] if len(sys.argv) > 3 else f'/home/claude/work/res/ckpt/HY/{method}_s{seed}.pt'
model.load_state_dict(torch.load(ck)); model.eval()
sc = CL.Scorer(model, CFG.get('ctx'))
_, va, vs = DS.build_train_val('HY', seed=0)
leg = {k: v[vs['y'] == 0] for k, v in vs.items()}
legit = T.predict(model, leg, CFG.get('ctx'))
streams = []
for s, cap in D.train_captures((2, 3, 4)):
    v = F.PacketView(cap)
    streams.append(CL.subset_view(v, P.time_block_mask(cap, 0.75, 1.0)))
rows = []
for q_u, L in itertools.product([0.3, 0.5, 0.7, 0.9], [3, 5, 8]):
    tau = CL.AgeThreshold(legit, leg['age'], 0.01)
    tup = CL.AgeThreshold(legit, leg['age'], 1 - q_u)
    agg = dict(FAR=[], PD=[], cap=0, nmal=0, re=[])
    for v in streams:
        r = CL.simulate(v, sc, tau, tup, 'aware', L_lock=L)
        agg['FAR'].append(r['FAR']); agg['PD'].append(r['PD']); agg['cap'] += r['captures']; agg['nmal'] += r['n_mal']
        agg['re'].append(r['reanchor_per_s'])
    row = dict(q_u=q_u, L=L, FAR=np.mean(agg['FAR']), PD=np.mean(agg['PD']), p_capture=agg['cap'] / agg['nmal'],
               reanchor_per_s=np.mean(agg['re']))
    rows.append(row); print(row, flush=True)
d = pd.DataFrame(rows)
d.to_csv(f'/home/claude/work/res/policy_design_{method}.csv', index=False)
ok = d[(d.FAR <= 0.03) & (d.p_capture <= 0.01)]
pick = (ok if len(ok) else d).sort_values(['PD', 'reanchor_per_s'], ascending=[False, True]).iloc[0]
print('SELECTED', dict(pick), 'feasible' if len(ok) else 'NO FEASIBLE CONFIG; best PD shown')
json.dump({k: float(v) for k, v in pick.items()}, open(f'/home/claude/work/res/policy_selected_{method}.json', 'w'))
