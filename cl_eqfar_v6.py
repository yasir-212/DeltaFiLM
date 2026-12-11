"""Closed-loop operating curves (evaluation only; no parameter is selected on test). For each detector, the naive
and the age-aware policies (age-aware q_u, L fixed from validation) are replayed on the 28 test streams with the
acceptance threshold set at several validation FAR targets, tracing realized-FAR vs P_D / captures curves so that
policies can be compared at EQUAL realized false-alarm rate. Usage: python cl_eqfar_v6.py dfm6c,mlp6c"""
import sys, os, json, time
import numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/work')
import run_security as RS
from dfv2 import data as D, closedloop as CL, metrics as Mx, features as F
out = f'{RS.OUT}/closedloop_eqfar_v6.csv'
rows = pd.read_csv(out).to_dict('records') if os.path.isfile(out) else []
done = {(r['method'], r['policy'], r['far_target']) for r in rows}
views = {(s, d): F.PacketView(D.test_capture(s, d)) for s, d, _ in D.test_files()}
GRID = {'naive': [0.0005, 0.001, 0.002, 0.005, 0.01], 'aware': [0.0025, 0.005, 0.01, 0.02, 0.04],
        'lock': [0.0025, 0.005, 0.01, 0.02, 0.04]}
POLS = sys.argv[2].split(',') if len(sys.argv) > 2 else ['aware', 'naive']
FARS = [float(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else None
for name in sys.argv[1].split(','):
    model, ctx = RS.load_model(name, 0)
    sc = CL.Scorer(model, ctx)
    m = RS.vs['y'] == 0
    sub = {k: v[m] for k, v in RS.vs.items()}
    legit = RS.score(name, [(model, ctx)], sub)
    sel = json.load(open(f'/home/claude/work/res/policy_selected_{name}.json'))
    tup = CL.AgeThreshold(legit, sub['age'], 1 - sel['q_u'])
    short = sub['age'] < 15
    for pol in POLS:
        for far in (FARS or GRID[pol]):
            if (name, pol, far) in done:
                continue
            if pol == 'naive':
                ta, tu, kw = Mx.threshold_for_far(legit[short], far), None, {}
            elif pol == 'lock':
                sl = json.load(open(f'/home/claude/work/res/policy_selected_lock_{name}.json'))
                ta, tu, kw = Mx.threshold_for_far(legit[short], far), None, dict(L_lock=int(sl['L']))
            else:
                ta, tu, kw = CL.AgeThreshold(legit, sub['age'], far), tup, dict(L_lock=int(sel['L']))
            t0 = time.time()
            for (s_, d_cm), v in views.items():
                r = CL.simulate(v, sc, ta, tu, pol, **kw)
                rows.append(dict(method=name, policy=pol, far_target=far, scen=s_, dist=d_cm, **r))
            print(name, pol, far, f'{time.time() - t0:.0f}s', flush=True)
            pd.DataFrame(rows).to_csv(out, index=False)
