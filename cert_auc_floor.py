"""Certified AUC floor of DeltaFiLM-C (seed ensemble): attacked impostor scores are >= s^C, hence
AUC_adv >= 1/2[P(s^C_I > S_L) + P(s^C_I >= S_L)] per capture (S_L: clean legitimate scores). Computed on P_short test pairs."""
import sys, json
import numpy as np, torch
sys.path.insert(0, '/home/claude/work')
import run_sec_v4 as R
from dfv2 import dataset as DS, data as D, train as T
torch.set_num_threads(1)
obj = R.Neural('dfm5c')
out = []
for s, dc, _ in D.test_files():
    d, v = DS.build_test_file(s, dc, 'short', seed=0)
    S = obj.score(d, v)
    sc = []
    with torch.no_grad():
        for mo, ctx in obj.models:
            mo.eval()
            xr, xp, c, _ = T.to_t(d)
            sc.append(mo.csi(T.rel_tensor(xr, xp), c[:, ctx][:, 0:2]).numpy())
    Sc = np.mean(sc, 0)
    I, L = Sc[d['y'] == 1], S[d['y'] == 0]
    Ls = np.sort(L)
    gt = np.searchsorted(Ls, I, side='left').sum()       # #L < I
    ge = np.searchsorted(Ls, I, side='right').sum()      # #L <= I
    auc_floor = 0.5 * (gt + ge) / (len(I) * len(L))
    out.append(dict(scen=s, dist=dc, auc_floor=float(auc_floor)))
    print(out[-1], flush=True)
m = float(np.mean([o['auc_floor'] for o in out]))
json.dump(dict(per_file=out, mean=m), open('/home/claude/work/res/security/cert_auc_floor_v4.json', 'w'), indent=1)
print('mean certified AUC floor', m)
