"""v4 security evaluation on the 28 test captures (P_short), frozen models, validation-calibrated thresholds.
Attacks: clean; power_rand (C2, random legitimate power evidence = the training-time forgery); power_adapt (C2*,
detector-ADAPTIVE: per impostor pair the power evidence minimising the detector's (ensemble) score among 64 legitimate
pairs of the capture and a 19-point grid dr = dSNR in -9..+9 dB); shape1 (C4); adapt+shape1 (C2*+C4); nearfield (C1);
timing_<lo> (C3, 2 ms windows, worst per detector); joint_<lo> (C1+C2*+C3+C4).
Usage: python run_sec_v4.py [methods]"""
import os, sys, json
import numpy as np, pandas as pd, torch
sys.path.insert(0, '/home/claude/work')
import run_security as RS
from dfv2 import dataset as DS, data as D, attacks as A, metrics as Mx, train as T

torch.set_num_threads(int(__import__("os").environ.get("NTH", "2")))
K_POOL = 64
GRID = np.arange(-9, 10, 1.0)
WINDOWS = [5, 7, 9, 11, 13]
SEEDS = {'dfm5_randaca': 3, 'dfm5_noaca': 3}
POWER_BLIND = {'pearson', 'cnn', 'dfm3_csi', 'dfm2i'}  # dfm2i: no attacker-controlled input


class Neural:
    def __init__(self, name):
        n = SEEDS.get(name, 5)
        self.models = [RS.load_model(name, s) for s in range(n) if os.path.isfile(f'{RS.CK}/{name}_s{s}.pt')]

    def score(self, d, v):
        return np.mean([T.predict(m, d, c) for m, c in self.models], 0)


class GB:
    def __init__(self, name):
        self.clf = RS.gbdt(0) if name == 'gbdt_ctx' else RS.gbdt_aca(0)

    def score(self, d, v):
        return self.clf.predict_proba(RS.hc_from(d, v))[:, 1]


class Pearson:
    def score(self, d, v):
        return RS.C.pearson(d)


def candidates(d, rng):
    leg = np.where(d['y'] == 0)[0]
    pick = leg if len(leg) <= K_POOL else leg[rng.choice(len(leg), K_POOL, replace=False)]
    c = np.stack([d['ctx'][pick, 2] - d['ctx'][pick, 1], d['ctx'][pick, 3], d['ctx'][pick, 4]], 1)
    g = np.stack([GRID / 10.0, GRID / 3.0, np.abs(GRID) / 3.0], 1)
    return np.concatenate([c, g], 0).astype(np.float32)


def adaptive(obj, d, v, rng):
    """Attacked scores: impostor rows get the score-minimising power evidence (ensemble-level min)."""
    s = obj.score(d, v).copy()
    att = np.where(d['y'] == 1)[0]
    if len(att) == 0:
        return s
    cand = candidates(d, rng)
    nc = len(cand)
    big = {k: np.repeat(val[att], nc, 0) for k, val in d.items()}
    cc = np.tile(cand, (len(att), 1))
    big['ctx'][:, 2] = big['ctx'][:, 1] + cc[:, 0]
    big['ctx'][:, 3] = cc[:, 1]
    big['ctx'][:, 4] = cc[:, 2]
    s[att] = obj.score(big, v).reshape(len(att), nc).min(1)
    return s


def run(methods):
    packs = {(s, dc): DS.build_test_file(s, dc, 'short', seed=0) for s, dc, _ in D.test_files()}
    out = f'{RS.OUT}/attacks_v4.csv'
    rows = pd.read_csv(out).to_dict('records') if os.path.isfile(out) else []
    done = {r['method'] for r in rows}
    for name in methods:
        if name in done:
            continue
        obj = Pearson() if name == 'pearson' else (GB(name) if name.startswith('gbdt') else Neural(name))
        # thresholds on legitimate validation pairs (5-15 ms)
        m = (RS.vs['y'] == 0) & (RS.vs['age'] < 15)
        sub = {k: x[m] for k, x in RS.vs.items()}
        legit = RS.C.pearson(sub) if name == 'pearson' else (obj.clf.predict_proba(sub['hc'])[:, 1] if isinstance(obj, GB) else obj.score(sub, None))
        thr = {far: Mx.threshold_for_far(legit, far) for far in RS.FARS}
        res = {}
        for (s, dc), (d, v) in packs.items():
            rng = np.random.default_rng(1000 * s + dc)
            r = {'clean': (d, obj.score(d, v))}
            dr = A.forge_context(d, rng)
            r['power_rand'] = (dr, obj.score(dr, v))
            if name in POWER_BLIND:
                r['power_adapt'] = r['clean']
            else:
                r['power_adapt'] = (d, adaptive(obj, d, v, rng))
            ds = A.spectral_shaping(d, v, 1.0)
            r['shape1'] = (ds, obj.score(ds, v))
            r['adapt+shape1'] = (ds, obj.score(ds, v) if name in POWER_BLIND else adaptive(obj, ds, v, rng))
            res[(s, dc)] = r
        attacks = ['clean', 'power_rand', 'power_adapt', 'shape1', 'adapt+shape1', 'nearfield'] + \
                  [f'timing_{lo}' for lo in WINDOWS] + [f'joint_{lo}' for lo in WINDOWS]
        for atk in attacks:
            Y, Sc, aucs = [], [], []
            for (s, dc), r in res.items():
                if (atk == 'nearfield' or atk.startswith('joint')) and dc != 3:
                    continue
                base = 'adapt+shape1' if atk.startswith('joint') else ('clean' if atk in ('nearfield',) or atk.startswith('timing') else atk)
                dd, sc = r[base]
                keep = np.ones(len(sc), bool)
                if atk.startswith('timing') or atk.startswith('joint'):
                    lo = float(atk.split('_')[1])
                    keep = (dd['y'] == 0) | ((dd['age'] >= lo) & (dd['age'] < lo + 2.0))
                y = dd['y'][keep]
                if y.sum() < 5:
                    continue
                aucs.append(Mx.auc(y, sc[keep])); Y.append(y); Sc.append(sc[keep])
            Y, Sc = np.concatenate(Y), np.concatenate(Sc)
            row = dict(method=name, attack=atk, auc=float(np.mean(aucs)), auc_files=json.dumps([round(a, 5) for a in aucs]),
                       n_files=len(aucs))
            for far in RS.FARS:
                f, p_ = Mx.rates_at_threshold(Y, Sc, thr[far])
                row[f'pd{int(far * 100)}'], row[f'far{int(far * 100)}'] = p_, f
            rows.append(row)
            print({k: (round(x, 4) if isinstance(x, float) else x) for k, x in row.items() if k != 'auc_files'}, flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == '__main__':
    run(sys.argv[1].split(',') if len(sys.argv) > 1 else
        ['pearson', 'cnn', 'dfm3_csi', 'gbdt_ctx', 'gbdt_ctx_aca', 'mlp_ctx', 'mlp_ctx_aca', 'mlp_ctx_adv',
         'dfm5_noaca', 'dfm5_randaca', 'dfm5', 'dfm5c'])
