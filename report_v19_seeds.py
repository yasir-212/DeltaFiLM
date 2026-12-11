"""v19 (review item B2): seed-to-seed spread of the closed-loop results. Seeds 1-4 of DeltaFiLM-C, DeltaFiLM-I and
CNN-Siamese replayed by stream_v19_seeds.py (same streams, masks, attack, k_b rule and report code as Table 6); seed 0 is
read from the original stream_v9 replay. Output: res/security/report_v19_seeds.json"""
import sys, json, os
import numpy as np
sys.path.insert(0, '/home/claude/work')
import report_v10 as R
import report_v9 as R9
OUT = '/home/claude/work/res/security/report_v19_seeds.json'
KEYS = [('anchored', 1.0), ('anchored', 0.5), ('chain', 0.5)]
res = {}
for name in ['dfm6c', 'dfm2i', 'cnn']:
    for seed in range(5):
        R.DIRS['v9'] = '/home/claude/work/res/security/stream_v9' if seed == 0 else f'/home/claude/work/res/security/stream_v19_seeds/s{seed}'
        val = R.load('val', name, 'none', 'v9'); test = R.load('test', name, 'none', 'v9')
        if not test or not val:
            continue
        for mode, q in KEYS:
            if (mode, q, 'h0') not in test:
                continue
            kb = R9.choose_kb(val, mode, q)[0]
            h0 = R9.h0_stats(test[(mode, q, 'h0')], kb)
            ha = R.h1(test[(mode, q, 'h1att')], kb, mode)
            res.setdefault(name, {}).setdefault(f'{mode}|{q}', {})[seed] = dict(
                kb=kb, far=h0['frame_far'], false_alerts=h0['false_alerts'], rej=ha['rej'], pd_dec=ha['pd_dec'],
                alerted=ha['alerted'], delay=ha['delay_med'], cover=ha['cover'])
summ = {}
for name, d in res.items():
    for k, s in d.items():
        v = {m: [x[m] for x in s.values()] for m in ('far', 'rej', 'pd_dec', 'alerted', 'delay', 'false_alerts', 'kb')}
        summ[f'{name}|{k}'] = {m: dict(mean=float(np.mean(x)), min=float(np.min(x)), max=float(np.max(x)), sd=float(np.std(x)), n=len(x))
                               for m, x in v.items()}
        print(name, k, 'seeds', len(s), {m: (round(100 * summ[f'{name}|{k}'][m]['min'], 2), round(100 * summ[f'{name}|{k}'][m]['max'], 2))
                                          if m in ('far', 'rej', 'pd_dec') else (summ[f'{name}|{k}'][m]['min'], summ[f'{name}|{k}'][m]['max'])
                                          for m in v}, flush=True)
json.dump(dict(per_seed=res, summary=summ), open(OUT, 'w'), indent=1, default=float)
