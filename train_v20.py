"""v20: hardened DeltaFiLM-C ('dfm7c'), trained on the benchmark training captures only.

Same architecture, data, optimiser, budget, capability-aware power forging (adv. ACA, K_f = 8), auxiliary CSI
loss and checkpoint rule as DeltaFiLM-C ('dfm6c'). Two additions:

1. Receiver-shift augmentation (RSA): with probability P_RX a pair is seen through a random receiver. Both raw
   amplitude vectors of the pair get the same smooth multiplicative gain ripple (3 random cosines across the 51
   subcarriers, log-amplitude up to SIGMA_RX) and, with probability P_Q, a coarser amplitude quantization, before
   min-max normalization. Reference and probe share the receiver, so the ripple is shared.
2. Capability-aware training for timing and over-the-air power (term weight LAM): for every impostor pair, the CSI
   term s^C is also trained on the probe re-estimated after a random transmit-power step D in {0,...,-15} dB
   (complex Gaussian estimation noise at the reduced SNR, as in the signal-level attack) and on the most evasive of
   K_AGE reference ages in [5, 20] ms. Legitimate pairs get the same random power step at their real age, so the
   term carries no label information through noise or age.

Usage: python train_v20.py <worker> <n_workers> <seeds e.g. 0-4> [tag]
"""
import copy, json, os, sys, time
import numpy as np
sys.path.insert(0, '/home/claude/work')
import torch
import torch.nn.functional as Fn
torch.set_num_threads(int(os.environ.get('NTH', '1')))
from dfv2 import dataset as DS, train as T, data as D, features as FE, models as M

wid, nw = int(sys.argv[1]), int(sys.argv[2])
a_, b_ = sys.argv[3].split('-'); SEEDS = list(range(int(a_), int(b_) + 1))
TAG = sys.argv[4] if len(sys.argv) > 4 else 'dfm7c'
CFG = json.load(open('/home/claude/work/final_config.json'))
SPEC = CFG['methods']['dfm6c']                     # identical base recipe
HP = dict(P_RX=0.5, SIGMA_RX=0.3, P_Q=0.3, LAM=0.5, K_AGE=4, D_STEPS=[0.0, -3.0, -6.0, -9.0, -12.0, -15.0])
if TAG == 'dfm7c_rsa':                             # ablation: receiver-shift augmentation only
    HP['LAM'] = 0.0
if TAG == 'dfm7c_cap':                             # ablation: timing/over-the-air term only
    HP['P_RX'] = 0.0
OUT = '/home/claude/work/res/scores/HY'; CK = '/home/claude/work/res/ckpt/HY'
os.makedirs(OUT, exist_ok=True); os.makedirs(CK, exist_ok=True)
CTX = SPEC['ctx']


def attach_raw(d):
    """Add raw amplitudes and probe SNR (needed by the augmentations) to a training pack."""
    caps = {cap.name: cap for _, cap in D.train_captures((1, 2, 3, 4))}
    ar = np.zeros_like(d['xr']); ap = np.zeros_like(d['xp']); sp = np.zeros(len(d['y']), np.float32)
    for f in np.unique(d['file']):
        m = d['file'] == f
        cap = caps[f]
        ar[m] = cap.amp[d['ref'][m]]; ap[m] = cap.amp[d['prb'][m]]; sp[m] = cap.snr[d['prb'][m]]
    d['ar'], d['ap'], d['snrp'] = ar.astype(np.float32), ap.astype(np.float32), sp
    return d


def minmax_np(a):
    lo = a.min(1, keepdims=True); hi = a.max(1, keepdims=True)
    return ((a - lo) / (hi - lo + 1e-8)).astype(np.float32)


def rx_shift(ar, ap, rng):
    n = len(ar); k = np.arange(51)[None, :]
    sig = rng.uniform(0, HP['SIGMA_RX'], (n, 1))
    g = np.zeros((n, 51))
    for m in (1, 2, 3):
        g += rng.standard_normal((n, 1)) * np.cos(np.pi * m * k / 50.0 + rng.uniform(0, 2 * np.pi, (n, 1)))
    g = np.exp(sig * g / np.sqrt(3.0))
    ar2, ap2 = ar * g, ap * g
    q = rng.random(n) < HP['P_Q']
    if q.any():
        step = (ar2[q].mean(1, keepdims=True) / rng.uniform(4, 16, (q.sum(), 1)))
        ar2[q] = np.round(ar2[q] / step) * step
        ap2[q] = np.round(ap2[q] / step) * step
    return ar2, ap2


def ota_probe(ap, snr, rng):
    """Probe amplitude after a random transmit-power step D: |a + n|, n ~ CN(0, s2); for circular noise the
    amplitude law depends only on |h|, so the raw amplitude suffices."""
    D_ = rng.choice(HP['D_STEPS'], len(ap))
    p = (ap.astype(np.float64) ** 2).mean(1)
    s2 = p * 10 ** (-snr / 10.0) * (10 ** (-D_ / 10.0) - 1.0)
    nz = np.sqrt(s2 / 2.0)[:, None] * (rng.standard_normal(ap.shape) + 1j * rng.standard_normal(ap.shape))
    return np.abs(ap + nz).astype(np.float32)


def fit_hard(tr, va, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    model = M.build('certfilm', **{**SPEC['kw'], 'cdim': len(CTX)})
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs, patience, bs, msteps = 40, 6, 256, SPEC['max_steps']
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    y = tr['y']; pw = torch.tensor((y == 0).sum() / max(1, (y == 1).sum()), dtype=torch.float32)
    rng = np.random.default_rng(seed); n = len(y)
    pools = {int(sc): np.where((tr['scen'] == sc) & (y == 0))[0] for sc in np.unique(tr['scen'])}; pools['ctx'] = tr['ctx']
    best, best_state, bad, hist = -1, None, 0, []; t0 = time.time()
    lages = np.log(np.array([5.0, 20.0]))
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(n)[:msteps * bs]
        tot = 0.0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            if len(idx) < 8:
                continue
            ar, ap = tr['ar'][idx].copy(), tr['ap'][idx].copy()
            rx = rng.random(len(idx)) < HP['P_RX']
            xr_np, xp_np = tr['xr'][idx].copy(), tr['xp'][idx].copy()
            if rx.any():
                a2, p2 = rx_shift(ar[rx], ap[rx], rng)
                ar[rx], ap[rx] = a2, p2
                xr_np[rx], xp_np[rx] = minmax_np(a2), minmax_np(p2)
            xr, xp = torch.from_numpy(xr_np), torch.from_numpy(xp_np)
            yy = torch.from_numpy(tr['y'][idx])
            c = torch.from_numpy(T.forge_rows_worst(model, xr, xp, tr['ctx'][idx].copy(), tr['y'][idx], tr['scen'][idx],
                                                    rng, SPEC['forge_p'], pools, CTX, K=SPEC['worst']))[:, CTX]
            s_c, phi = model.parts(T.rel_tensor(xr, xp), c)
            l = Fn.binary_cross_entropy_with_logits(s_c + phi, yy, pos_weight=pw)
            l = l + SPEC['aux'] * Fn.binary_cross_entropy_with_logits(s_c, yy, pos_weight=pw)
            if HP['LAM'] > 0:
                xp_ota = torch.from_numpy(minmax_np(ota_probe(ap, tr['snrp'][idx].astype(np.float64), rng)))
                rel_o = T.rel_tensor(xr, xp_ota)
                imp = (tr['y'][idx] == 1)
                cand = np.concatenate([np.repeat(lages[None], len(idx), 0),
                                       np.log(rng.uniform(5, 20, (len(idx), HP['K_AGE'] - 2)))], 1).astype(np.float32)
                sc_list = []
                for kk in range(HP['K_AGE']):
                    cc = c.clone(); cc[:, 0] = torch.from_numpy(cand[:, kk])
                    sc_list.append(model.parts(rel_o, cc)[0])
                sc_min = torch.stack(sc_list, 1).min(1).values      # most evasive age (impostors)
                sc_real = model.parts(rel_o, c)[0]                   # real age (legitimate pairs)
                it = torch.from_numpy(imp)
                l_ex = torch.zeros(())
                if imp.any():
                    l_ex = l_ex + Fn.binary_cross_entropy_with_logits(sc_min[it], torch.ones(int(imp.sum())), reduction='sum') * pw
                if (~imp).any():
                    l_ex = l_ex + Fn.binary_cross_entropy_with_logits(sc_real[~it], torch.zeros(int((~imp).sum())), reduction='sum')
                l = l + HP['LAM'] * l_ex / len(idx)
            opt.zero_grad(); l.backward(); opt.step()
            tot += float(l.detach()) * len(idx)
        sched.step()
        v = 0.5 * (T.val_score(model, va, CTX) + T.cert_floor_auc(model, va, CTX))   # same rule as dfm6c
        hist.append((ep, tot / len(perm), v))
        if v > best + 1e-4:
            best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state); model.eval()
    return model, dict(best_val=best, epochs=len(hist), hist=hist, params=M.n_params(model), seconds=time.time() - t0, hp=HP)


if __name__ == '__main__':
    jobs = [s for i, s in enumerate(SEEDS) if i % nw == wid]
    tr, va, vs = DS.build_train_val('HY', seed=0)
    tr = attach_raw(tr)
    tests = {}
    for seed in jobs:
        tag = f'{TAG}_s{seed}'; fout = f'{OUT}/{tag}.npz'
        if os.path.isfile(fout):
            print('skip', tag); continue
        t0 = time.time()
        model, info = fit_hard(tr, vs, seed)
        torch.save(model.state_dict(), f'{CK}/{tag}.pt')
        res = {'val_real': T.predict(model, va, CTX), 'val_sur': T.predict(model, vs, CTX)}
        for p in ['short', 'mixed', 'legacy', 'wide']:
            if p not in tests:
                tests[p] = {f'{s}_{d}': DS.build_test_file(s, d, p, seed=0)[0] for s, d, _ in D.test_files()}
            for k, d in tests[p].items():
                res[f'{p}|{k}'] = T.predict(model, d, CTX)
        np.savez_compressed(fout, **res)
        json.dump({**info, 'train_sec': time.time() - t0}, open(f'{OUT}/{tag}.json', 'w'))
        print(tag, 'val', round(info['best_val'], 4), 'ep', info['epochs'], f'{time.time() - t0:.0f}s', flush=True)
