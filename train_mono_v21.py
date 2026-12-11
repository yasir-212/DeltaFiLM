"""v21 (review P1-1): monotone-in-evidence fusion baseline, trained exactly like DeltaFiLM-C ('dfm6c').

Same backbone (DeltaFiLM CSI features conditioned on the AP-measured state n by gated FiLM), data, optimiser, budget,
capability-aware power forging (adv. ACA, p_f = 0.5, K_f = 8) and checkpoint rule (mean of the clean AUC and the
certified AUC floor on surrogate validation pairs) as DeltaFiLM-C. Only the fusion differs: the score is monotone
non-decreasing in the evidence (MonoDeltaFiLM in dfv2/models.py), and its certificate is the score at the
coordinatewise minimum e_lo of the evidence set E (box corner). The analogue of DeltaFiLM-C's auxiliary CSI loss
trains the certified (corner) score as a detector with the same weight mu = 1.
E per capture = legitimate evidence of the capture plus the 19-point power grid of the attack (run_sec_v4.GRID).
Tags: dfmM3 (monotone in e = [dSNR, dr, |dr|]), dfmM5 (monotone in the lifted [dSNR, dr, |dr|, -dSNR, -dr]).
Fixed before any run. Usage: python train_mono_v21.py <worker> <n_workers> <seeds a-b> <tag>"""
import copy, json, os, sys, time
import numpy as np
sys.path.insert(0, '/home/claude/work')
import torch
import torch.nn.functional as Fn
torch.set_num_threads(int(os.environ.get('NTH', '1')))
from dfv2 import dataset as DS, train as T, data as D, models as M

wid, nw = int(sys.argv[1]), int(sys.argv[2])
a_, b_ = sys.argv[3].split('-'); SEEDS = list(range(int(a_), int(b_) + 1))
TAG = sys.argv[4]
LIFT = {'dfmM3': 3, 'dfmM5': 5}[TAG]
CFG = json.load(open('/home/claude/work/final_config.json'))
SPEC = CFG['methods']['dfm6c']
OUT = '/home/claude/work/res/scores/HY'; CK = '/home/claude/work/res/ckpt/HY'
CTX = SPEC['ctx']
GRID = np.arange(-9, 10, 1.0)


def evid(ctx):
    return np.stack([ctx[:, 2] - ctx[:, 1], ctx[:, 3], ctx[:, 4]], 1)


def corner(e3, lift):
    g = np.stack([GRID / 10.0, GRID / 3.0, np.abs(GRID) / 3.0], 1)
    E = np.concatenate([e3, g], 0)
    if lift == 5:
        E = np.concatenate([E, -E[:, 0:2]], 1)
    return E.min(0).astype(np.float32)


def corner_scores(model, d, lift, key='file', bs=8192):
    """certified (corner) score of every pair, corner from the legitimate evidence of its own group (capture)."""
    model.eval(); out = np.zeros(len(d['y']), np.float32)
    with torch.no_grad():
        for g in np.unique(d[key]):
            m = np.where(d[key] == g)[0]
            el = corner(evid(d['ctx'][m][d['y'][m] == 0]), lift)
            for i in range(0, len(m), bs):
                idx = m[i:i + bs]
                c = torch.from_numpy(d['ctx'][idx][:, CTX]); n = c[:, 0:2]
                rel = T.rel_tensor(torch.from_numpy(d['xr'][idx]), torch.from_numpy(d['xp'][idx]))
                out[idx] = model.score_lifted(rel, n, torch.from_numpy(np.repeat(el[None], len(idx), 0))).numpy()
    return out


def corner_floor_auc(model, d, lift):
    S = T.predict(model, d, CTX); sc = corner_scores(model, d, lift); res = []
    for f in np.unique(d['file']):
        m = d['file'] == f; y = d['y'][m]
        I, L = sc[m][y == 1], np.sort(S[m][y == 0])
        if len(I) == 0 or len(L) == 0:
            continue
        gt = np.searchsorted(L, I, side='left').sum(); ge = np.searchsorted(L, I, side='right').sum()
        res.append(0.5 * (gt + ge) / (len(I) * len(L)))
    return float(np.mean(res))


def fit_mono(tr, va, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    model = M.build('monofilm', dense=SPEC['kw']['dense'], lift=LIFT)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs, patience, bs, msteps = 40, 6, 256, SPEC['max_steps']
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    y = tr['y']; pw = torch.tensor((y == 0).sum() / max(1, (y == 1).sum()), dtype=torch.float32)
    rng = np.random.default_rng(seed); n = len(y)
    pools = {int(sc): np.where((tr['scen'] == sc) & (y == 0))[0] for sc in np.unique(tr['scen'])}; pools['ctx'] = tr['ctx']
    elo = {sc: corner(evid(tr['ctx'][pools[sc]]), LIFT) for sc in pools if sc != 'ctx'}
    best, best_state, bad, hist = -1, None, 0, []; t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(n)[:msteps * bs]
        tot = 0.0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            if len(idx) < 8:
                continue
            xr, xp = torch.from_numpy(tr['xr'][idx]), torch.from_numpy(tr['xp'][idx])
            yy = torch.from_numpy(tr['y'][idx])
            c = torch.from_numpy(T.forge_rows_worst(model, xr, xp, tr['ctx'][idx].copy(), tr['y'][idx], tr['scen'][idx],
                                                    rng, SPEC['forge_p'], pools, CTX, K=SPEC['worst']))[:, CTX]
            rel = T.rel_tensor(xr, xp)
            s = model(rel, c)
            el = torch.from_numpy(np.stack([elo[int(sc)] for sc in tr['scen'][idx]]))
            s_lo = model.score_lifted(rel, c[:, 0:2], el)
            l = Fn.binary_cross_entropy_with_logits(s, yy, pos_weight=pw) + \
                SPEC['aux'] * Fn.binary_cross_entropy_with_logits(s_lo, yy, pos_weight=pw)
            opt.zero_grad(); l.backward(); opt.step()
            tot += float(l.detach()) * len(idx)
        sched.step()
        v = 0.5 * (T.val_score(model, va, CTX) + corner_floor_auc(model, va, LIFT))
        hist.append((ep, tot / len(perm), v))
        if v > best + 1e-4:
            best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state); model.eval()
    return model, dict(best_val=best, epochs=len(hist), hist=hist, params=M.n_params(model), seconds=time.time() - t0)


if __name__ == '__main__':
    jobs = [s for i, s in enumerate(SEEDS) if i % nw == wid]
    tr, va, vs = DS.build_train_val('HY', seed=0)
    tests = {}
    for seed in jobs:
        tag = f'{TAG}_s{seed}'; fout = f'{OUT}/{tag}.npz'
        if os.path.isfile(fout):
            print('skip', tag); continue
        t0 = time.time()
        model, info = fit_mono(tr, vs, seed)
        torch.save(model.state_dict(), f'{CK}/{tag}.pt')
        res = {'val_real': T.predict(model, va, CTX), 'val_sur': T.predict(model, vs, CTX)}
        for p in ['short', 'mixed']:
            if p not in tests:
                tests[p] = {f'{s}_{d}': DS.build_test_file(s, d, p, seed=0)[0] for s, d, _ in D.test_files()}
            for k, d in tests[p].items():
                res[f'{p}|{k}'] = T.predict(model, d, CTX)
        np.savez_compressed(fout, **res)
        json.dump({**info, 'train_sec': time.time() - t0}, open(f'{OUT}/{tag}.json', 'w'))
        print(tag, 'val', round(info['best_val'], 4), 'ep', info['epochs'], f'{time.time() - t0:.0f}s', flush=True)
