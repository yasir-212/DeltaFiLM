"""Equal-FAR security analysis on the 28 test captures (P_short, seed ensembles).
Saves, per detector, clean and adaptively attacked scores (C2*, same candidate set as run_sec_v4) and, for certified
detectors, the CSI term s^C. Thresholds are read from the pooled clean legitimate TEST scores at each false-alarm rate,
so every detector is compared at exactly the same FAR (ROC-derived operating points).
Usage: python floor_v5.py compute <m1,m2,...> | python floor_v5.py report <m1,...>"""
import sys, os, json
import numpy as np, torch
sys.path.insert(0, '/home/claude/work')
import run_sec_v4 as R
from dfv2 import dataset as DS, data as D, train as T, attacks as A
torch.set_num_threads(2)
OUT = '/home/claude/work/res/security/eqfar'
os.makedirs(OUT, exist_ok=True)
ALPHAS = [0.005, 0.01, 0.02, 0.05, 0.1]


PROTO = __import__('os').environ.get('PROTO', 'short')


def compute(name):
    obj = R.Neural(name)
    cert = hasattr(obj.models[0][0], 'parts')
    store = {}
    for s, dc, _ in D.test_files():
        d, v = DS.build_test_file(s, dc, PROTO, seed=0)
        sub = float(__import__('os').environ.get('SUBSAMPLE', '1'))
        if sub < 1:                                   # keep every legitimate pair and a random fraction of impostor pairs
            g = np.random.default_rng(500 + 1000 * s + dc)
            keep = (d['y'] == 0) | (g.random(len(d['y'])) < sub)
            d = {k: val[keep] for k, val in d.items()}
        rng = np.random.default_rng(1000 * s + dc)
        A.forge_context(d, rng)                      # consume the rng exactly as run_sec_v4 does
        clean = obj.score(d, v)
        adapt = clean if name in R.POWER_BLIND else R.adaptive(obj, d, v, rng)
        store[f'{s}_{dc}|y'] = d['y']; store[f'{s}_{dc}|clean'] = clean; store[f'{s}_{dc}|adapt'] = adapt
        if cert:
            store[f'{s}_{dc}|sc'] = np.mean([T.cert_parts(m, d, c)[0] for m, c in obj.models], 0)
        print(name, s, dc, flush=True)
    np.savez_compressed(f'{OUT}/{name}.npz' if PROTO == 'short' else f'{OUT}/{name}_{PROTO}.npz', **store)


def pooled(name, key):
    z = np.load(f'{OUT}/{name}.npz'); files = sorted({k.split('|')[0] for k in z.files})
    y = np.concatenate([z[f'{f}|y'] for f in files]); s = np.concatenate([z[f'{f}|{key}'] for f in files])
    return y, s, z, files


def report(names):
    res = {}
    for n in names:
        y, clean, z, files = pooled(n, 'clean'); _, adapt, _, _ = pooled(n, 'adapt')
        L = clean[y == 0]
        r = {'adapt': [], 'clean': []}
        has_sc = f'{files[0]}|sc' in z.files
        if has_sc:
            _, sc, _, _ = pooled(n, 'sc'); r['floor'] = []
        for a in ALPHAS:
            t = np.quantile(L, 1 - a)
            r['clean'].append(float((clean[y == 1] > t).mean())); r['adapt'].append(float((adapt[y == 1] > t).mean()))
            if has_sc:
                r['floor'].append(float((sc[y == 1] > t).mean()))
        # per-capture AUCs (clean, adaptive, certified floor)
        from dfv2 import metrics as Mx
        r['auc_clean'] = float(np.mean([Mx.auc(z[f'{f}|y'], z[f'{f}|clean']) for f in files]))
        r['auc_adapt'] = float(np.mean([Mx.auc(z[f'{f}|y'], z[f'{f}|adapt']) for f in files]))
        if has_sc:
            fl = []
            for f in files:
                yy = z[f'{f}|y']; I = z[f'{f}|sc'][yy == 1]; Ls = np.sort(z[f'{f}|clean'][yy == 0])
                fl.append(0.5 * (np.searchsorted(Ls, I, 'left').sum() + np.searchsorted(Ls, I, 'right').sum()) / (len(I) * len(Ls)))
            r['auc_floor'] = float(np.mean(fl))
        res[n] = r
        print(n, {k: (np.round(v, 4).tolist() if isinstance(v, list) else round(v, 4)) for k, v in r.items()})
    json.dump(dict(alphas=ALPHAS, res=res), open(f'{OUT}/report.json', 'w'), indent=1)


if __name__ == '__main__':
    if sys.argv[1] == 'compute':
        for n in sys.argv[2].split(','):
            fn = f'{OUT}/{n}.npz' if PROTO == 'short' else f'{OUT}/{n}_{PROTO}.npz'
            if not os.path.isfile(fn):
                compute(n)
    else:
        report(sys.argv[2].split(','))
