"""Recompute every reported number from saved score files. Usage: python analyze.py <regime> [methods...]"""
import glob, json, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, '/home/claude/work')
from dfv2 import dataset as DS, data as D, metrics as Mx

REG = sys.argv[1]
SC = f'/home/claude/work/res/scores/{REG}'
OUT = f'/home/claude/work/res/tables/{REG}'
os.makedirs(OUT, exist_ok=True)
FARS = [0.01, 0.05, 0.10]
AGE_RANGE = {'short': (5, 15), 'mixed': (5, 100.01), 'legacy': (5, 15), 'wide': (5, 400)}

_, va, vs = DS.build_train_val(REG, seed=0)
TEST = {p: {f'{s}_{d}': DS.build_test_file(s, d, p, seed=0)[0] for s, d, _ in D.test_files()}
        for p in ['short', 'mixed', 'legacy']}
FILES = [f'{s}_{d}' for s, d, _ in D.test_files()]
PREFIX = os.environ.get('PREFIX', 'main')  # 'abl' for the ablation family (separate Holm family)


def load_scores(method):
    fs = sorted(glob.glob(f'{SC}/{method}_s[0-9]*.npz'))
    return [dict(np.load(f)) for f in fs]


def calib_scores(z, proto):
    lo, hi = AGE_RANGE[proto]
    m = (vs['y'] == 0) & (vs['age'] >= lo) & (vs['age'] < hi)
    return z['val_sur'][m]


def evaluate(z, proto):
    """z: dict of scores for one model (or ensemble). Returns per-file frame and pooled operating points."""
    rows, Y, S = [], [], []
    for k in FILES:
        d = TEST[proto][k]
        s = z[f'{proto}|{k}']
        y = d['y']
        sc, dist = map(int, k.split('_'))
        rows.append(dict(file=k, scen=sc, dist=dist, auc=Mx.auc(y, s), eer=Mx.eer(y, s), n=len(y), n_att=int(y.sum())))
        Y.append(y); S.append(s)
    Y, S = np.concatenate(Y), np.concatenate(S)
    cal = calib_scores(z, proto)
    op = {}
    # session-start calibration: threshold from legitimate pairs whose probe lies in the first 20% of each capture
    # (frames right after cryptographic association), evaluated on pairs whose probe lies in the remaining 80%.
    Ys, Ss, cal_s = [], [], []
    for k in FILES:
        d = TEST[proto][k]; s_ = z[f'{proto}|{k}']
        sc, dist = map(int, k.split('_'))
        t = D.test_capture(sc, dist).t_us
        tp = (t[d['prb']] - t[0]) / (t[-1] - t[0])
        early = tp < 0.2
        cal_s.append((s_[early & (d['y'] == 0)], s_[~early], d['y'][~early]))
    for far in FARS:
        rej_l, rej_a, nl, na = 0, 0, 0, 0
        for cl, sl, yl in cal_s:
            thr_s = Mx.threshold_for_far(cl, far)
            rej_l += (sl[yl == 0] > thr_s).sum(); nl += (yl == 0).sum()
            rej_a += (sl[yl == 1] > thr_s).sum(); na += (yl == 1).sum()
        op[f'pdS{int(far*100)}'] = rej_a / na
        op[f'farS{int(far*100)}'] = rej_l / nl
    for far in FARS:
        thr = Mx.threshold_for_far(cal, far)
        a_far, pd_ = Mx.rates_at_threshold(Y, S, thr)
        op[f'pd{int(far*100)}'] = pd_
        op[f'far{int(far*100)}'] = a_far
        op[f'pdroc{int(far*100)}'] = Mx.pd_at_far_roc(Y, S, far)
    return pd.DataFrame(rows), op


def ensemble(zs):
    return {k: np.mean([z[k] for z in zs], 0) for k in zs[0]}


def summarize(method, proto, mode='seeds'):
    zs = load_scores(method)
    if not zs:
        return None
    if mode == 'ensemble':
        zs = [ensemble(zs)]
    per_seed = []
    for z in zs:
        df, op = evaluate(z, proto)
        q = df[df.dist == 3]
        per_seed.append(dict(auc=df.auc.mean(), auc_min=df.auc.min(), auc_q=q.auc.mean(), eer=df.eer.mean(), **op,
                             _files=df))
    keys = [k for k in per_seed[0] if k != '_files']
    out = {k: float(np.mean([p[k] for p in per_seed])) for k in keys}
    out.update({k + '_sd': float(np.std([p[k] for p in per_seed])) for k in keys})
    out['n_seeds'] = len(zs)
    files = pd.concat([p['_files'].assign(seed=i) for i, p in enumerate(per_seed)])
    out['_perfile'] = files.groupby('file', sort=False)[['auc', 'eer']].mean().reindex(FILES)
    return out


if __name__ == '__main__':
    methods = sys.argv[2:] or sorted({os.path.basename(f).rsplit('_s', 1)[0] for f in glob.glob(f'{SC}/*.npz')})
    allres = {}
    for proto in ['short', 'mixed', 'legacy']:
        for mode in ['seeds', 'ensemble']:
            rows = []
            for m in methods:
                r = summarize(m, proto, mode)
                if r is None:
                    continue
                allres[(proto, mode, m)] = r
                rows.append({'method': m, **{k: v for k, v in r.items() if not k.startswith('_')}})
            df = pd.DataFrame(rows).sort_values('auc', ascending=False)
            df.to_csv(f'{OUT}/{PREFIX}_{proto}_{mode}.csv', index=False)
            cols = ['method', 'n_seeds', 'auc', 'auc_sd', 'auc_min', 'auc_q', 'eer', 'pd1', 'far1', 'pd5', 'far5', 'pdroc1', 'pdS1', 'farS1', 'pdS5', 'farS5']
            print(f'\n=== {REG} | {proto} | {mode} ===')
            print(df[cols].round(4).to_string(index=False))
    # paired tests on per-file AUC (seed-averaged) for the short and mixed protocols
    ref = os.environ.get('REF', 'dfm')
    for proto in ['short', 'mixed']:
        if ('%s' % proto, 'seeds', ref) not in allres:
            continue
        a = allres[(proto, 'seeds', ref)]['_perfile'].auc.values
        tests = []
        for m in methods:
            if m == ref or (proto, 'seeds', m) not in allres:
                continue
            b = allres[(proto, 'seeds', m)]['_perfile'].auc.values
            tests.append(dict(method=m, **Mx.paired_test(a, b)))
        if tests:
            t = pd.DataFrame(tests)
            t['p_holm'] = Mx.holm(t.p.values)
            t.to_csv(f'{OUT}/paired_{"" if PREFIX == "main" else PREFIX + "_"}{proto}_{ref}.csv', index=False)
            print(f'\n--- paired per-file AUC, {ref} minus method ({proto}) ---')
            print(t.round(5).to_string(index=False))
    pd.concat({f'{p}|{mo}|{m}': r['_perfile'] for (p, mo, m), r in allres.items()}).to_csv(f'{OUT}/perfile_{PREFIX}.csv')
