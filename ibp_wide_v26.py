"""v26 (exploratory, as wide_env_v23): IBP floors of the IBP-certified detectors when the evidence box must cover
power offsets beyond the assumed set, |D| <= Dmax dB for Dmax in {30, 60} (same 64 legitimate candidates and rng as
ibp_eval_v26). An unbounded power range gives an unbounded box, on which the IBP bound is -inf unless the network
ignores the evidence. Writes res/ibp_wide_v26.json. Usage: python ibp_wide_v26.py dfmB,dfmBe"""
import sys, os, json, copy
import numpy as np, torch
sys.path.insert(0, '/home/claude/work')
torch.set_num_threads(int(os.environ.get('NTH', '1')))
import run_sec_v4 as R
import ibp_eval_v26 as E
from dfv2 import dataset as DS, data as D, attacks as A
JS = '/home/claude/work/res/ibp_wide_v26.json'
res = json.load(open(JS)) if os.path.isfile(JS) else {}
for name in sys.argv[1].split(','):
    obj = R.Neural(name); F = {30: [], 60: []}
    for s, dc, _ in D.test_files():
        d, v = DS.build_test_file(s, dc, 'short', seed=0)
        rng = np.random.default_rng(1000 * s + dc); A.forge_context(d, rng)
        clean = obj.score(d, v); cand = R.candidates(d, copy.deepcopy(rng)); y = d['y']
        for Dm in F:
            g = np.arange(-Dm, Dm + 1, 1.0)
            cw = np.concatenate([cand, np.stack([g / 10.0, g / 3.0, np.abs(g) / 3.0], 1).astype(np.float32)])
            sc = E.lower(obj, d, cw, 0.0)
            F[Dm].append(E.cross_auc(sc[y == 1], clean[y == 0]))
    res[name] = {f'F_pm{k}': float(np.mean(v)) for k, v in F.items()}
    res[name].update({f'F_pm{k}_per_capture': [float(x) for x in v] for k, v in F.items()})
    print(name, res[name], flush=True)
    json.dump(res, open(JS, 'w'), indent=1)
