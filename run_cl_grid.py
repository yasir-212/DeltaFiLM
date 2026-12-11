"""Post-hoc SENSITIVITY analysis (not used for any selection): test-stream results of the age-aware policy for every
(q_u, L) configuration of the validation grid, DeltaFiLM seed 0. The selected configuration was fixed on validation
streams before this run. Usage: python run_cl_grid.py"""
import itertools, json, sys, time
import numpy as np
import pandas as pd
sys.path.insert(0, '/home/claude/work')
import run_security as RS
from dfv2 import data as D, closedloop as CL, features as F

name = 'dfm4'
model, ctx = RS.load_model(name, 0)
sc = CL.Scorer(model, ctx)
m = RS.vs['y'] == 0
sub = {k: v[m] for k, v in RS.vs.items()}
legit = RS.score(name, [(model, ctx)], sub)
tau = CL.AgeThreshold(legit, sub['age'], 0.01)
views = {(s, d): F.PacketView(D.test_capture(s, d)) for s, d, _ in D.test_files()}
rows = []
for q_u, L in itertools.product([0.3, 0.5, 0.7, 0.9], [3, 5, 8]):
    tup = CL.AgeThreshold(legit, sub['age'], 1 - q_u)
    t0 = time.time()
    for (s, d), v in views.items():
        r = CL.simulate(v, sc, tau, tup, 'aware', L_lock=L)
        rows.append(dict(method=name, q_u=q_u, L=L, scen=s, dist=d, **r))
    print(q_u, L, f'{time.time() - t0:.0f}s', flush=True)
    pd.DataFrame(rows).to_csv(f'{RS.OUT}/closedloop_grid_dfm4.csv', index=False)
