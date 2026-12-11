"""Channel-prediction baselines: hyper-parameters chosen on VALIDATION (real validation pairs, S2-S4), then the
frozen configurations are scored on the test files (same score-file format as run_final.py).
Usage: python run_pred.py select     -> res/pred_select.json (validation only)
       python run_pred.py final      -> res/scores/HY/{linpred_s0, neuralpred_s0..4}.npz"""
import json, os, sys, time, itertools
import numpy as np, torch
sys.path.insert(0, '/home/claude/work')
torch.set_num_threads(2)
from dfv2 import dataset as DS, data as D, features as F, pairs as P, predbase as PB, train as T

OUT = '/home/claude/work/res/scores/HY'
SEL = '/home/claude/work/res/pred_select.json'
views = {cap.name: F.PacketView(cap) for _, cap in D.train_captures((1, 2, 3, 4))}


def pack_views(d):
    return [(np.where(d['file'] == f)[0], views[f]) for f in np.unique(d['file'])]


def legit_train_pairs(lo=0.0, hi=0.75, gmin=5.0, gmax=100.0):
    out = []
    for name, v in views.items():
        m = P.time_block_mask(v.cap, lo, hi)
        pr = P.legit_pairs(v.cap, gmin, gmax, 12, mask=m)
        out.append((v, pr['ref'], pr['prb']))
    return out


def lin_scores(d_or_pairs, L, g, kind, sigma, view=None):
    if view is not None:
        xh = PB.linpred(view, d_or_pairs['ref'], d_or_pairs['prb'], L, g)
        return PB.score(xh, view.amp[d_or_pairs['prb']], kind, sigma)
    s = np.zeros(len(d_or_pairs['y']))
    for idx, v in pack_views(d_or_pairs):
        xh = PB.linpred(v, d_or_pairs['ref'][idx], d_or_pairs['prb'][idx], L, g)
        s[idx] = PB.score(xh, v.amp[d_or_pairs['prb'][idx]], kind, sigma)
    return s


def lin_sigma(L, g):
    R = [v.amp[p] - PB.linpred(v, r, p, L, g) for v, r, p in legit_train_pairs()]
    return np.concatenate(R).std(0) + 1e-3


def train_forecaster(L, seed, epochs=30):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    tr = [PB.forecaster_inputs(v, r, p, L) + (v.amp[p].astype(np.float32),) for v, r, p in legit_train_pairs()]
    va = [PB.forecaster_inputs(v, r, p, L) + (v.amp[p].astype(np.float32),) for v, r, p in legit_train_pairs(0.75, 1.0)]
    cat = lambda Z, i: torch.from_numpy(np.concatenate([z[i] for z in Z]))
    Xt, At, at, Yt = (cat(tr, i) for i in range(4))
    Xv, Av, av, Yv = (cat(va, i) for i in range(4))
    model = PB.Forecaster(L)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-4)
    best, state, bad = 1e9, None, 0
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(Yt))
        for i in range(0, len(perm), 512):
            b = perm[i:i + 512]
            loss = ((model(Xt[b], At[b], at[b]) - Yt[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            v = float(((model(Xv, Av, av) - Yv) ** 2).mean())  # label-free validation (Bob->Bob forecasting MSE)
        if v < best - 1e-6:
            best, state, bad = v, {k: t.clone() for k, t in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 4:
                break
    model.load_state_dict(state); model.eval()
    with torch.no_grad():
        sig = (Yv - model(Xv, Av, av)).std(0).numpy() + 1e-3
    return model, sig, best


@torch.no_grad()
def neural_scores(model, sig, d, view=None):
    L = model.L
    if view is not None:
        X, A, a = PB.forecaster_inputs(view, d['ref'], d['prb'], L)
        xh = model(torch.from_numpy(X), torch.from_numpy(A), torch.from_numpy(a)).numpy()
        return PB.score(xh, view.amp[d['prb']], 'wnp', sig)
    s = np.zeros(len(d['y']))
    for idx, v in pack_views(d):
        X, A, a = PB.forecaster_inputs(v, d['ref'][idx], d['prb'][idx], L)
        xh = model(torch.from_numpy(X), torch.from_numpy(A), torch.from_numpy(a)).numpy()
        s[idx] = PB.score(xh, v.amp[d['prb'][idx]], 'wnp', sig)
    return s


if __name__ == '__main__':
    tr, va, vs = DS.build_train_val('HY', seed=0)
    if sys.argv[1] == 'select':
        res = []
        for L, g, kind in itertools.product([1, 2, 3, 5, 8], [0.5, 1.0], ['wnp', 'pearson']):
            if L == 1 and g == 0.5:
                continue
            sig = lin_sigma(L, g)
            auc = T.per_file_auc(va, lin_scores(va, L, g, kind, sig))
            res.append(dict(kind='lin', L=L, gamma=g, score=kind, val_auc=auc)); print(res[-1], flush=True)
        for L in [2, 4, 8]:
            model, sig, mse = train_forecaster(L, 0)
            auc = T.per_file_auc(va, neural_scores(model, sig, va))
            res.append(dict(kind='neural', L=L, val_mse=mse, val_auc=auc)); print(res[-1], flush=True)
        json.dump(res, open(SEL, 'w'), indent=1)
    else:
        sel = json.load(open(SEL))
        bl = max([r for r in sel if r['kind'] == 'lin' and r['L'] > 1], key=lambda r: r['val_auc'])
        bn = max([r for r in sel if r['kind'] == 'neural'], key=lambda r: r['val_auc'])
        print('selected', bl, bn)
        tests = {p: {f'{s}_{d}': DS.build_test_file(s, d, p, seed=0) for s, d, _ in D.test_files()}
                 for p in ['short', 'mixed', 'legacy']}
        sig = lin_sigma(bl['L'], bl['gamma'])
        res = {'val_real': lin_scores(va, bl['L'], bl['gamma'], bl['score'], sig),
               'val_sur': lin_scores(vs, bl['L'], bl['gamma'], bl['score'], sig)}
        for p, T_ in tests.items():
            for k, (d, v) in T_.items():
                res[f'{p}|{k}'] = lin_scores(d, bl['L'], bl['gamma'], bl['score'], sig, view=v)
        np.savez_compressed(f'{OUT}/linpred_s0.npz', **res)
        for seed in range(5):
            model, sigN, _ = train_forecaster(bn['L'], seed)
            res = {'val_real': neural_scores(model, sigN, va), 'val_sur': neural_scores(model, sigN, vs)}
            for p, T_ in tests.items():
                for k, (d, v) in T_.items():
                    res[f'{p}|{k}'] = neural_scores(model, sigN, d, view=v)
            np.savez_compressed(f'{OUT}/neuralpred_s{seed}.npz', **res)
            torch.save(model.state_dict(), f'/home/claude/work/res/ckpt/HY/neuralpred_s{seed}.pt')
            print('neuralpred seed', seed, flush=True)
