"""v8: equal-FAR detection with thresholds that are INDEPENDENT of the evaluated capture.
For every test capture c, the threshold at FAR target alpha is the conformal (1-alpha) order statistic of the clean
legitimate scores of the OTHER 27 captures (leave-one-capture-out, LOCO), so calibration and evaluation never share a
capture. Reported: realized FAR on capture c's own legitimate pairs, detection clean / under C2* / certified floor
(CSI term), pooled over captures, with 95% capture-level cluster-bootstrap intervals (2000 resamples of captures) and
environment-level (S1..S4) breakdown. Output res/security/eqfar/loco_v8.json"""
import json, sys
import numpy as np
OUT = '/home/claude/work/res/security/eqfar'
ALPHAS = [0.005, 0.01, 0.02, 0.05, 0.1]
B = 2000


def conformal_thr(L, a):
    n = len(L); k = int(np.ceil((n + 1) * (1 - a)))
    return np.inf if k > n else np.sort(L)[k - 1]


def run(name):
    z = np.load(f'{OUT}/{name}.npz'); files = sorted({k.split('|')[0] for k in z.files})
    D = {f: {k: z[f'{f}|{k}'] for k in ('y', 'clean', 'adapt') + (('sc',) if f'{f}|sc' in z.files else ())} for f in files}
    cert = 'sc' in D[files[0]]
    per = {}   # per capture, per alpha: counts
    for f in files:
        L = np.concatenate([D[g]['clean'][D[g]['y'] == 0] for g in files if g != f])
        y = D[f]['y']; row = []
        for a in ALPHAS:
            t = conformal_thr(L, a)
            r = dict(nl=int((y == 0).sum()), ni=int((y == 1).sum()), fa=int((D[f]['clean'][y == 0] > t).sum()),
                     dc=int((D[f]['clean'][y == 1] > t).sum()), da=int((D[f]['adapt'][y == 1] > t).sum()))
            if cert:
                r['df'] = int((D[f]['sc'][y == 1] > t).sum())
            row.append(r)
        per[f] = row
    rng = np.random.default_rng(0)
    res = {'alphas': ALPHAS, 'cert': cert, 'pooled': [], 'ci': [], 'env': {}}
    keys = ['fa', 'dc', 'da'] + (['df'] if cert else [])
    def agg(fs, i):
        tot = {k: sum(per[f][i][k] for f in fs) for k in keys + ['nl', 'ni']}
        return {'far': tot['fa'] / tot['nl'], 'pd': tot['dc'] / tot['ni'], 'pd_adv': tot['da'] / tot['ni'],
                **({'floor': tot['df'] / tot['ni']} if cert else {})}
    for i in range(len(ALPHAS)):
        res['pooled'].append(agg(files, i))
        boots = [agg(list(rng.choice(files, len(files))), i) for _ in range(B)]
        res['ci'].append({k: [float(np.quantile([b[k] for b in boots], 0.025)), float(np.quantile([b[k] for b in boots], 0.975)),
                              float(np.quantile([b[k] for b in boots], 0.05))] for k in boots[0]})
    for s in '1234':
        fs = [f for f in files if f.startswith(s + '_')]
        res['env'][s] = [agg(fs, i) for i in range(len(ALPHAS))]
    return res


if __name__ == '__main__':
    names = sys.argv[1].split(',')
    f = f'{OUT}/loco_v8.json'
    try:
        allr = json.load(open(f))
    except FileNotFoundError:
        allr = {}
    for n in names:
        allr[n] = run(n)
        r = allr[n]; i = 1
        print(f"{n:12s} @1%: FAR {100*r['pooled'][i]['far']:.2f}  PD {100*r['pooled'][i]['pd']:.1f}  PDadv {100*r['pooled'][i]['pd_adv']:.1f} [{100*r['ci'][i]['pd_adv'][0]:.1f},{100*r['ci'][i]['pd_adv'][1]:.1f}]"
              + (f"  floor {100*r['pooled'][i]['floor']:.1f} [one-sided 95% LCB {100*r['ci'][i]['floor'][2]:.1f}]" if r['cert'] else ''))
    json.dump(allr, open(f, 'w'), indent=1)
