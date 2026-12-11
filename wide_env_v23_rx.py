"""v23 (exploratory): corner certificate of the monotone detectors when the AP bounds the forged power offsets by
the receiver's dynamic range (|D| <= 45 or 60 dB) instead of the 9 dB of the evidence set. Same captures, rng and
legitimate candidates as wide_env_v23.py. Appends F_corner45 / F_corner60 to res/wide_env_v23.json."""
import sys, json, copy
import numpy as np, torch
sys.path.insert(0, '/home/claude/work')
torch.set_num_threads(1)
import wide_env_v23 as W
import run_sec_v4 as R
from dfv2 import dataset as DS, data as D, attacks as A
res = json.load(open('/home/claude/work/res/wide_env_v23.json'))
for name in sys.argv[1].split(','):
    obj = R.Neural(name)
    acc = {45: [], 60: []}
    for s, dc, _ in D.test_files():
        d, v = DS.build_test_file(s, dc, 'short', seed=0)
        rng = np.random.default_rng(1000 * s + dc)
        A.forge_context(d, rng)
        clean = obj.score(d, v)
        cand = R.candidates(d, copy.deepcopy(rng)); leg = cand[:len(cand) - len(R.GRID)]
        for Dm in acc:
            Ew = np.concatenate([leg, W.grid_cand(np.arange(-Dm, Dm + 1, 1.0))], 0)
            c = W.corner(obj, d, lambda m, Ew=Ew: m.lift_e(torch.from_numpy(Ew)).min(0).values)
            acc[Dm].append(W.cross_auc(c[d['y'] == 1], clean[d['y'] == 0]))
    for Dm in acc:
        res.setdefault(name, {})[f'F_corner{Dm}'] = float(np.mean(acc[Dm]))
    print(name, {Dm: round(float(np.mean(v)), 4) for Dm, v in acc.items()}, flush=True)
json.dump(res, open('/home/claude/work/res/wide_env_v23.json', 'w'), indent=1)
