"""v26: external (Arm A, P_mixed) per-stream comparison DeltaFiLM-C minus the IBP-certified detectors (clean AUC,
C2* AUC, certified floor), two-way cluster-robust interval (station x impostor transmitter) as ext_mono_stats_v21,
and the one-sided Fisher combination with the benchmark (res/ibp_stats_v26.json). -> res/ibp_ext_stats_v26.json"""
import sys, json, hashlib, pickle, os
import numpy as np
from scipy.stats import chi2
sys.path.insert(0, '/home/claude/work'); sys.path.insert(0, '/home/claude/work/extval')
import ext_mono_stats_v21 as S   # reuses its data, DeltaFiLM-C values and twoway() (prints the v21 results again)
W = '/home/claude/work'
Ib = json.load(open(f'{W}/res_ext/zenodo14212401_v26/summary.json'))
B = json.load(open(f'{W}/res/ibp_stats_v26.json'))
out, comb = {}, {}
for m in sys.argv[1].split(','):
    out[m] = {k: S.twoway(np.array([S.C[n][k] - Ib[m]['per_stream'][n][k] for n in S.names])) for k in ('auc', 'auc_c2', 'floor')}
    for k, r in out[m].items():
        print(m, k, f"{r['mean']:+.4f} [{r['ci'][0]:+.4f},{r['ci'][1]:+.4f}] p1={r['p_one']:.4f} wins={r['wins']}/{r['n']}")
    for k in ('floor', 'adapt'):
        ke = 'floor' if k == 'floor' else 'auc_c2'
        pb = B[m][k]['p'] / 2 if B[m][k]['mean'] > 0 else 1 - B[m][k]['p'] / 2
        pe = out[m][ke]['p_one']
        X = -2 * (np.log(pb) + np.log(pe)); comb[f'{m}|{k}'] = dict(p_bench=pb, p_ext=pe, p_fisher=float(chi2.sf(X, 4)))
        print('fisher', m, k, round(pb, 4), round(pe, 4), round(float(chi2.sf(X, 4)), 6))
json.dump(dict(ext=out, combined=comb), open(f'{W}/res/ibp_ext_stats_v26.json', 'w'), indent=1)
