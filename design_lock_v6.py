"""Design the lock-out parameter of the 'lock' policy (fresh updating + lock-out re-anchoring) on VALIDATION streams only
(last 25% of the S2-S4 training captures). Rule fixed in advance (same as design_policy.py): among configurations with
stream FAR <= 3% and capture probability <= 1% of impostor frames maximise P_D; if none is feasible, take the highest P_D.
Usage: python design_lock_v6.py <method>"""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/work')
import torch
torch.set_num_threads(2)
from dfv2 import data as D, dataset as DS, pairs as P, features as F, closedloop as CL, models as M, train as T, metrics as Mx
method = sys.argv[1]
CFG = json.load(open('/home/claude/work/final_config.json'))['methods'][method]
kw = dict(CFG.get('kw', {}))
if CFG['arch'] in ('deltafilm', 'mlp', 'certfilm', 'certmlp') and CFG.get('ctx') is not None:
    kw['cdim'] = len(CFG['ctx'])
model = M.build(CFG['arch'], **kw)
model.load_state_dict(torch.load(f'/home/claude/work/res/ckpt/HY/{method}_s0.pt')); model.eval()
sc = CL.Scorer(model, CFG.get('ctx'))
_, va, vs = DS.build_train_val('HY', seed=0)
leg = {k: v[vs['y'] == 0] for k, v in vs.items()}
legit = T.predict(model, leg, CFG.get('ctx'))
short = leg['age'] < 15
tau = Mx.threshold_for_far(legit[short], 0.01)
streams = []
for s, cap in D.train_captures((2, 3, 4)):
    v = F.PacketView(cap)
    streams.append(CL.subset_view(v, P.time_block_mask(cap, 0.75, 1.0)))
rows = []
for L in [2, 3, 5, 8]:
    agg = dict(FAR=[], PD=[], cap=0, nmal=0, re=[])
    for v in streams:
        r = CL.simulate(v, sc, tau, None, 'lock', L_lock=L)
        agg['FAR'].append(r['FAR']); agg['PD'].append(r['PD']); agg['cap'] += r['captures']; agg['nmal'] += r['n_mal']
        agg['re'].append(r['reanchor_per_s'])
    row = dict(L=L, FAR=np.mean(agg['FAR']), PD=np.mean(agg['PD']), p_capture=agg['cap'] / agg['nmal'], reanchor_per_s=np.mean(agg['re']))
    rows.append(row); print(row, flush=True)
d = pd.DataFrame(rows); d.to_csv(f'/home/claude/work/res/policy_design_lock_{method}.csv', index=False)
f = d[(d.FAR <= 0.03) & (d.p_capture <= 0.01)]
sel = (f if len(f) else d).sort_values(['PD', 'reanchor_per_s'], ascending=[False, True]).iloc[0]
json.dump({k: float(v) for k, v in sel.items()}, open(f'/home/claude/work/res/policy_selected_lock_{method}.json', 'w'))
print('selected', dict(sel))
