"""v24: corner certificate of the monotone detectors without a range bound, evaluated where every ReLU unit has
saturated. v23 used e1 = e2 = -100 (scaled units), which is not yet the limit for DeltaFiLM-M. Here the limit is
taken at LIM = 1e4 and checked against 1e5 (identical). Clean scores from res/wide_env_v23/<name>.npz.
Updates F_cornerinf in res/wide_env_v23.json and stores the v23 value as F_cornerinf_v23_lim100."""
import sys, json
import numpy as np, torch
sys.path.insert(0, '/home/claude/work'); torch.set_num_threads(2)
import wide_env_v23 as W
import run_sec_v4 as R
from dfv2 import dataset as DS, data as D
res = json.load(open('/home/claude/work/res/wide_env_v23.json'))
for name in sys.argv[1].split(','):
    obj = R.Neural(name); z = np.load(f'/home/claude/work/res/wide_env_v23/{name}.npz')
    F = {}
    for LIM in (1e4, 1e5):
        def f(m, LIM=LIM):
            el = m.lift_e(torch.tensor([[-LIM, -LIM, 0.0]]))[0].clone(); el[3:] = -LIM; return el
        acc = []
        for s, dc, _ in D.test_files():
            d, v = DS.build_test_file(s, dc, 'short', seed=0); k = f'{s}_{dc}'
            c = W.corner(obj, d, f); y = z[f'{k}|y']; assert (y == d['y']).all()
            acc.append(W.cross_auc(c[y == 1], z[f'{k}|clean'][y == 0]))
        F[LIM] = float(np.mean(acc))
    assert abs(F[1e4] - F[1e5]) < 1e-9, F
    res[name]['F_cornerinf_v23_lim100'] = res[name]['F_cornerinf']; res[name]['F_cornerinf'] = F[1e4]
    print(name, 'v23 (LIM=100):', round(res[name]['F_cornerinf_v23_lim100'], 4), 'limit:', round(F[1e4], 4), flush=True)
json.dump(res, open('/home/claude/work/res/wide_env_v23.json', 'w'), indent=1)
