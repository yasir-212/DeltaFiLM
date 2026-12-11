"""Receiver-hardware shift (v3.1): every detector sees the SAME random ripple realisation per (capture, condition)
(seeded by capture and condition), and thresholds are evaluated both as calibrated on clean validation data and
after session-start recalibration on the shifted receiver's own legitimate traffic (first 20% of each capture).
Usage: python run_hw_v31.py"""
import os, sys, zlib
import numpy as np
import pandas as pd
sys.path.insert(0, '/home/claude/work')
import run_security as RS  # reuses frozen-model loading, scoring and validation calibration
from dfv2 import dataset as DS, data as D, attacks as A, metrics as Mx

RS.SCORER_METHODS = ['dfm4', 'dfm4_noaca', 'dfm3_csi', 'mlp_ctx_aca', 'mlp_ctx', 'cnn']
RS.N_SEEDS = 5
S = RS.scorers()
S['pearson'] = None
packs = {(s, d): DS.build_test_file(s, d, 'short', seed=0) for s, d, _ in D.test_files()}
early = {}
for (s, dcm), (d, v) in packs.items():
    t = v.cap.t_us
    early[(s, dcm)] = ((t[d['prb']] - t[0]) / (t[-1] - t[0])) < 0.2
CONDS = [('none', 0.0), ('ripple', 0.1), ('ripple', 0.2), ('ripple', 0.3), ('iq', 0.05), ('iq', 0.1), ('quant', 2.0), ('quant', 4.0)]
rows = []
for name, obj in S.items():
    thr = RS.calib(name, obj)
    for kind, lv in CONDS:
        aucs, Y, Sc, rl, nl, ra, na = [], [], [], 0, 0, 0, 0
        for (s, dcm), (d, v) in packs.items():
            rng = np.random.default_rng(zlib.crc32(f'{s}_{dcm}_{kind}_{lv}'.encode()))
            dd = d if kind == 'none' else A.receiver_shift(d, v, kind, lv, rng)
            sc = RS.score(name, obj, dd, v)
            aucs.append(Mx.auc(dd['y'], sc)); Y.append(dd['y']); Sc.append(sc)
            e, y = early[(s, dcm)], dd['y']
            ts = Mx.threshold_for_far(sc[e & (y == 0)], 0.05)  # session-start recalibration on the new receiver
            rl += (sc[~e & (y == 0)] > ts).sum(); nl += (~e & (y == 0)).sum()
            ra += (sc[~e & (y == 1)] > ts).sum(); na += (~e & (y == 1)).sum()
        Y, Sc = np.concatenate(Y), np.concatenate(Sc)
        f5, p5 = Mx.rates_at_threshold(Y, Sc, thr[0.05])
        rows.append(dict(method=name, kind=kind, level=lv, auc=float(np.mean(aucs)), pd5=p5, far5=f5,
                         pdS5=ra / na, farS5=rl / nl))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(f'{RS.OUT}/hardware_v31.csv', index=False)
