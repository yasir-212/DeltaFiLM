"""v26 (round-3 review P2-1/P2-4): DeltaFiLM certified by interval bound propagation (IBP, Gowal et al. 2019).

Same architecture as DeltaFiLM (DeltaFiLMv2, ctx_mode='split', dense 128), data, optimiser, budget, capability-aware
power forging (adv. ACA, p_f = 0.5, K_f = 8) and auxiliary weight (mu = 1) as DeltaFiLM-C and DeltaFiLM-M. Only the
certificate differs: the certified score is the IBP lower bound of the score over the joint set
    X_eps(x) x B(E),  X_eps(x) = {x' in [0,1]^N : ||x' - x||_inf <= eps} for both frames,  B(E) = bounding box of E,
so the certificate covers perturbations of the CSI input (x-space) and the attacker's evidence choice (e-space).
E per capture = legitimate evidence of the capture plus the 19-point power grid of the attack (as DeltaFiLM-M).
eps = 0.01, one tenth of the median per-subcarrier difference between legitimate frames (0.10 on the training set).
Training: loss = BCE(s) + mu * BCE(s_lo) (as DeltaFiLM-M with the IBP bound in place of the corner score); the set
is ramped linearly from the point to its full size over the first RAMP epochs (Gowal et al.); checkpoint rule =
mean of the clean AUC and the certified AUC floor on surrogate validation pairs, applied after the ramp.
Tags: dfmB (joint set, eps = 0.01), dfmBe (evidence box only, eps = 0; training variant).
Fixed before any run. Usage: python train_ibp_v26.py <worker> <n_workers> <seeds a-b> <tag>"""
import copy, json, os, sys, time
import numpy as np
sys.path.insert(0, '/home/claude/work')
import torch
import torch.nn.functional as Fn
torch.set_num_threads(int(os.environ.get('NTH', '1')))
from dfv2 import dataset as DS, train as T, data as D, models as M, ibp as I

wid, nw = int(sys.argv[1]), int(sys.argv[2])
a_, b_ = sys.argv[3].split('-'); SEEDS = list(range(int(a_), int(b_) + 1))
TAG = sys.argv[4]
EPS = {'dfmB': 0.01, 'dfmBe': 0.0}[TAG]
CFG = json.load(open('/home/claude/work/final_config.json'))
SPEC = CFG['methods']['dfm5']
AUX = 1.0
RAMP = 10
OUT = '/home/claude/work/res/scores/HY'; CK = '/home/claude/work/res/ckpt/HY'
CTX = SPEC['ctx']
GRID = np.arange(-9, 10, 1.0)


def evid(ctx):
    return np.stack([ctx[:, 2] - ctx[:, 1], ctx[:, 3], ctx[:, 4]], 1)


def ebox(e3):
    g = np.stack([GRID / 10.0, GRID / 3.0, np.abs(GRID) / 3.0], 1)
    E = np.concatenate([e3, g], 0)
    return E.min(0).astype(np.float32), E.max(0).astype(np.float32)


@torch.no_grad()
def ibp_lower(model, d, eps, key='file', bs=2048):
    """certified (IBP lower) score of every pair; box from the legitimate evidence of its own group (capture)."""
    model.eval(); out = np.zeros(len(d['y']), np.float32)
    for g in np.unique(d[key]):
        m = np.where(d[key] == g)[0]
        lo, hi = ebox(evid(d['ctx'][m][d['y'][m] == 0]))
        for i in range(0, len(m), bs):
            idx = m[i:i + bs]; n = len(idx)
            c = torch.from_numpy(d['ctx'][idx][:, CTX])
            _, l, _ = I.joint_bounds(model, torch.from_numpy(d['xr'][idx]), torch.from_numpy(d['xp'][idx]), c, eps,
                                     torch.from_numpy(np.repeat(lo[None], n, 0)), torch.from_numpy(np.repeat(hi[None], n, 0)))
            out[idx] = l.numpy()
    return out


def floor_auc(model, d, eps):
    S = T.predict(model, d, CTX); sc = ibp_lower(model, d, eps); res = []
    for f in np.unique(d['file']):
        m = d['file'] == f; y = d['y'][m]
        Ii, L = sc[m][y == 1], np.sort(S[m][y == 0])
        if len(Ii) == 0 or len(L) == 0:
            continue
        gt = np.searchsorted(L, Ii, side='left').sum(); ge = np.searchsorted(L, Ii, side='right').sum()
        res.append(0.5 * (gt + ge) / (len(Ii) * len(L)))
    return float(np.mean(res))


def fit_ibp(tr, va, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    model = M.build('deltafilm', **{**SPEC['kw'], 'cdim': len(CTX)})
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs, patience, bs, msteps = 40, 6, 256, SPEC['max_steps']
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    y = tr['y']; pw = torch.tensor((y == 0).sum() / max(1, (y == 1).sum()), dtype=torch.float32)
    rng = np.random.default_rng(seed); n = len(y)
    pools = {int(sc): np.where((tr['scen'] == sc) & (y == 0))[0] for sc in np.unique(tr['scen'])}; pools['ctx'] = tr['ctx']
    box = {sc: ebox(evid(tr['ctx'][pools[sc]])) for sc in pools if sc != 'ctx'}
    best, best_state, bad, hist = -1, None, 0, []; t0 = time.time(); step = 0; total_ramp = RAMP * msteps
    ep0 = 0; rp = f'{CK}/{TAG}_s{seed}.resume.pt'
    if os.path.isfile(rp):  # resume after an interrupted run (state saved at the end of every epoch)
        R = torch.load(rp, weights_only=False)
        model.load_state_dict(R['model']); opt.load_state_dict(R['opt']); sched.load_state_dict(R['sched'])
        rng.bit_generator.state = R['rng']; torch.set_rng_state(R['torch_rng'])
        best, best_state, bad, hist, step, ep0 = R['best'], R['best_state'], R['bad'], R['hist'], R['step'], R['ep'] + 1
        print(f'  resume {TAG} s{seed} at epoch {ep0}', flush=True)
        if R.get('stopped'):
            ep0 = epochs
    for ep in range(ep0, epochs):
        model.train()
        perm = rng.permutation(n)[:msteps * bs]
        tot = 0.0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            if len(idx) < 8:
                continue
            t = min(1.0, (step + 1) / total_ramp); step += 1
            xr, xp = torch.from_numpy(tr['xr'][idx]), torch.from_numpy(tr['xp'][idx])
            yy = torch.from_numpy(tr['y'][idx])
            c = torch.from_numpy(T.forge_rows_worst(model, xr, xp, tr['ctx'][idx].copy(), tr['y'][idx], tr['scen'][idx],
                                                    rng, SPEC['forge_p'], pools, CTX, K=SPEC['worst']))[:, CTX]
            model.train()
            s = model(T.rel_tensor(xr, xp), c)
            e = torch.stack([c[:, 2] - c[:, 1], c[:, 3], c[:, 4]], 1)
            blo = torch.from_numpy(np.stack([box[int(sc)][0] for sc in tr['scen'][idx]]))
            bhi = torch.from_numpy(np.stack([box[int(sc)][1] for sc in tr['scen'][idx]]))
            _, s_lo, _ = I.joint_bounds(model, xr, xp, c, t * EPS, e + t * (blo - e), e + t * (bhi - e))
            l = Fn.binary_cross_entropy_with_logits(s, yy, pos_weight=pw) + \
                AUX * Fn.binary_cross_entropy_with_logits(s_lo, yy, pos_weight=pw)
            opt.zero_grad(); l.backward(); opt.step()
            tot += float(l.detach()) * len(idx)
        sched.step()
        vc = T.val_score(model, va, CTX); vf = floor_auc(model, va, EPS)
        v = 0.5 * (vc + vf)
        hist.append((ep, tot / len(perm), vc, vf))
        print(f'  {TAG} s{seed} ep{ep:02d} loss={tot / len(perm):.4f} clean={vc:.4f} floor={vf:.4f} '
              f'({time.time() - t0:.0f}s)', flush=True)
        stop = False
        if ep >= RAMP - 1:
            if v > best + 1e-4:
                best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                stop = bad >= patience
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), rng=rng.bit_generator.state,
                        torch_rng=torch.get_rng_state(), best=best, best_state=best_state, bad=bad, hist=hist, step=step, ep=ep,
                        stopped=stop), rp)
        if stop:
            break
    model.load_state_dict(best_state); model.eval()
    return model, dict(best_val=best, epochs=len(hist), hist=hist, params=M.n_params(model), seconds=time.time() - t0,
                       eps=EPS, ramp=RAMP, aux=AUX)


if __name__ == '__main__':
    jobs = [s for i, s in enumerate(SEEDS) if i % nw == wid]
    tr, va, vs = DS.build_train_val('HY', seed=0)
    tests = {}
    for seed in jobs:
        tag = f'{TAG}_s{seed}'; fout = f'{OUT}/{tag}.npz'
        if os.path.isfile(fout):
            print('skip', tag); continue
        t0 = time.time()
        model, info = fit_ibp(tr, vs, seed)
        torch.save(model.state_dict(), f'{CK}/{tag}.pt')
        if os.path.isfile(f'{CK}/{tag}.resume.pt'):
            os.remove(f'{CK}/{tag}.resume.pt')
        res = {'val_real': T.predict(model, va, CTX), 'val_sur': T.predict(model, vs, CTX)}
        for p in ['short', 'mixed']:
            if p not in tests:
                tests[p] = {f'{s}_{d}': DS.build_test_file(s, d, p, seed=0)[0] for s, d, _ in D.test_files()}
            for k, d in tests[p].items():
                res[f'{p}|{k}'] = T.predict(model, d, CTX)
        np.savez_compressed(fout, **res)
        json.dump({**info, 'train_sec': time.time() - t0}, open(f'{OUT}/{tag}.json', 'w'))
        print(tag, 'val', round(info['best_val'], 4), 'ep', info['epochs'], f'{time.time() - t0:.0f}s', flush=True)
