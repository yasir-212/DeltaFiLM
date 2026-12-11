"""v18 (exploratory, added after the pre-registered external run): certified evidence head on a FROZEN published backbone.

FCN-Siamese-C:  S = s_FCN(x_i, x_j) + phi(e, n),  phi = softplus(h(e, n)) >= 0.
The FCN-Siamese checkpoints (3 seeds) are used unchanged. Only the evidence head h (5-16-16-1, the same as in
DeltaFiLM-C) is trained, with the DeltaFiLM-C recipe: capability-aware training (p = 0.5, worst of K_f = 8 legitimate
power-evidence candidates of the same capture), BCE with class weighting, AdamW (1e-3, 1e-4), batch 256, <= 40 epochs
of 120 steps, patience 6, checkpoint by mean(clean AUC, certified AUC floor) on the surrogate validation pairs.
Because s_FCN does not depend on the power evidence, the attack minimises phi over the same 83 candidates as C2*.

Usage: python fcnc_v18.py train | bench | ext | all       Output: res/fcnc_v18/*.json
"""
import sys, os, json, time, copy, pickle, hashlib
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
sys.path.insert(0, '/home/claude/work')
from sklearn.metrics import roc_auc_score, roc_curve
from dfv2 import dataset as DS, data as D, train as T, models as M

torch.set_num_threads(int(os.environ.get('NTH', '2')))
W = '/home/claude/work'; CK = f'{W}/res/ckpt/HY'; OUT = f'{W}/res/fcnc_v18'; os.makedirs(OUT, exist_ok=True)
SEEDS = (0, 1, 2)
EXT = f'{W}/res_ext/zenodo14212401/cache/packs.pkl'


def ev_net():
    return nn.Sequential(nn.Linear(5, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 1))


def en(ctx):
    """[e, n] exactly as CertDeltaFiLM.split: n = ctx[:, 0:2], e = [ctx2 - ctx1, ctx3, ctx4]."""
    ctx = np.asarray(ctx, np.float32)
    return np.concatenate([np.stack([ctx[..., 2] - ctx[..., 1], ctx[..., 3], ctx[..., 4]], -1), ctx[..., 0:2]], -1)


def phi(net, z):
    with torch.no_grad():
        return Fn.softplus(net(torch.from_numpy(np.ascontiguousarray(z, np.float32))).squeeze(-1)).numpy()


def fcn(seed):
    m = M.build('fcn'); m.load_state_dict(torch.load(f'{CK}/fcn_s{seed}.pt')); m.eval(); return m


def fcn_scores(seed, d, tag):
    f = f'{OUT}/sc_{tag}_s{seed}.npy'
    if os.path.isfile(f):
        return np.load(f)
    s = T.predict(fcn(seed), d, None).astype(np.float32); np.save(f, s); return s


def file_auc(y, s, files):
    a = [roc_auc_score(y[files == f], s[files == f]) for f in np.unique(files) if 0 < y[files == f].sum() < (files == f).sum()]
    return float(np.mean(a))


def floor_auc(y, sc, S, files):
    out = []
    for f in np.unique(files):
        m = files == f; I, L = sc[m][y[m] == 1], np.sort(S[m][y[m] == 0])
        if len(I) and len(L):
            out.append(0.5 * (np.searchsorted(L, I, 'left').sum() + np.searchsorted(L, I, 'right').sum()) / (len(I) * len(L)))
    return float(np.mean(out))


def train(seed, tr, vs, sc_tr, sc_vs):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = ev_net(); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40)
    y = tr['y']; pw = torch.tensor((y == 0).sum() / max(1, (y == 1).sum()), dtype=torch.float32)
    pools = {int(s): np.where((tr['scen'] == s) & (y == 0))[0] for s in np.unique(tr['scen'])}
    z_vs = en(vs['ctx']); best, state, bad, hist = -1.0, None, 0, []
    for ep in range(40):
        net.train(); perm = rng.permutation(len(y))[:120 * 256]
        for i in range(0, len(perm), 256):
            idx = perm[i:i + 256]; c = tr['ctx'][idx].copy(); yy = y[idx]
            att = [k for k in np.where((yy == 1) & (rng.random(len(idx)) < 0.5))[0] if len(pools.get(int(tr['scen'][idx[k]]), []))]
            if att:
                att = np.array(att)
                J = np.stack([pools[int(tr['scen'][idx[k]])][rng.integers(len(pools[int(tr['scen'][idx[k]])]), size=8)] for k in att])
                C = np.repeat(c[att][:, None], 8, 1); P = tr['ctx'][J]
                C[..., 2] = C[..., 1] + (P[..., 2] - P[..., 1]); C[..., 3] = P[..., 3]; C[..., 4] = P[..., 4]
                net.eval(); best_k = phi(net, en(C).reshape(-1, 5)).reshape(len(att), 8).argmin(1); net.train()
                c[att] = C[np.arange(len(att)), best_k]
            S = torch.from_numpy(sc_tr[idx]) + Fn.softplus(net(torch.from_numpy(en(c))).squeeze(-1))
            loss = Fn.binary_cross_entropy_with_logits(S, torch.from_numpy(yy.astype(np.float32)), pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step(); net.eval()
        Sv = sc_vs + phi(net, z_vs)
        v = 0.5 * (file_auc(vs['y'], Sv, vs['file']) + floor_auc(vs['y'], sc_vs, Sv, vs['file']))
        hist.append((ep, v))
        if v > best + 1e-4:
            best, state, bad = v, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= 6:
                break
    net.load_state_dict(state); net.eval()
    return net, dict(best_val=best, epochs=len(hist), hist=hist)


def heads():
    out = []
    for s in SEEDS:
        net = ev_net(); net.load_state_dict(torch.load(f'{OUT}/head_s{s}.pt')); net.eval(); out.append(net)
    return out


def attack_phi(nets, d, K=64, seed=0):
    """C2* on the ensemble: per impostor row, the candidate power evidence minimising the mean phi."""
    ph = np.mean([phi(n, en(d['ctx'])) for n in nets], 0)
    rng = np.random.default_rng(seed)
    leg, att = np.where(d['y'] == 0)[0], np.where(d['y'] == 1)[0]
    pick = leg if len(leg) <= K else leg[rng.choice(len(leg), K, replace=False)]
    cand = np.stack([d['ctx'][pick, 2] - d['ctx'][pick, 1], d['ctx'][pick, 3], d['ctx'][pick, 4]], 1)
    g = np.arange(-9, 10, 1.0)
    cand = np.concatenate([cand, np.stack([g / 10.0, g / 3.0, np.abs(g) / 3.0], 1)], 0).astype(np.float32)
    pa = ph.copy()
    for r0 in range(0, len(att), 500):
        rows = att[r0:r0 + 500]
        z = np.concatenate([np.repeat(cand[None], len(rows), 0), np.repeat(d['ctx'][rows][:, None, 0:2], len(cand), 1)], -1)
        pa[rows] = np.mean([phi(n, z.reshape(-1, 5)).reshape(len(rows), len(cand)) for n in nets], 0).min(1)
    return ph, pa


def pd_roc(y, s, far=0.01):
    fpr, tpr, _ = roc_curve(y, s); return float(np.max(tpr[fpr <= far]))


def evaluate(packs, tag, loco=False):
    nets = heads(); rows = {}
    for name, d in packs.items():
        sc = np.mean([fcn_scores(s, d, f"{tag}_{hashlib.sha1(name.encode()).hexdigest()[:12]}") for s in SEEDS], 0)
        ph, pa = attack_phi(nets, d)
        y = d['y']; S, Sa = sc + ph, sc + pa
        I, L = sc[y == 1], np.sort(S[y == 0])
        fl = 0.5 * (np.searchsorted(L, I, 'left').sum() + np.searchsorted(L, I, 'right').sum()) / (len(I) * len(L))
        rows[name] = dict(n=int(len(y)), auc_fcn=roc_auc_score(y, sc), auc=roc_auc_score(y, S), auc_c2=roc_auc_score(y, Sa),
                          floor=float(fl), pd_fcn=pd_roc(y, sc), pd=pd_roc(y, S), pd_c2=pd_roc(y, Sa),
                          _S=S, _Sa=Sa, _sc=sc, _y=y)
    if loco:  # LOCO conformal thresholds at 1% FAR (as in Tables 4 and 5)
        for name in rows:
            Lp = np.sort(np.concatenate([rows[o]['_S'][rows[o]['_y'] == 0] for o in rows if o != name]))
            k = int(np.ceil((len(Lp) + 1) * 0.99)) - 1; tau = Lp[min(k, len(Lp) - 1)]
            r = rows[name]; yy = r['_y']
            r['pdloco'] = float((r['_S'][yy == 1] > tau).mean()); r['pdloco_c2'] = float((r['_Sa'][yy == 1] > tau).mean())
            r['pdloco_floor'] = float((r['_sc'][yy == 1] > tau).mean()); r['far_loco'] = float((r['_S'][yy == 0] > tau).mean())
            Lf = np.sort(np.concatenate([rows[o]['_sc'][rows[o]['_y'] == 0] for o in rows if o != name]))
            tf = Lf[min(int(np.ceil((len(Lf) + 1) * 0.99)) - 1, len(Lf) - 1)]
            r['pdloco_fcn'] = float((r['_sc'][yy == 1] > tf).mean())
    keys = [k for k in next(iter(rows.values())) if not k.startswith('_') and k != 'n']
    summ = {k: float(np.mean([r[k] for r in rows.values()])) for k in keys}
    per = {n: {k: v for k, v in r.items() if not k.startswith('_')} for n, r in rows.items()}
    return summ, per


if __name__ == '__main__':
    what = sys.argv[1]
    if what in ('train', 'all'):
        tr, va, vs = DS.build_train_val('HY', seed=0)
        info = {}
        for s in SEEDS:
            t0 = time.time()
            sc_tr, sc_vs = fcn_scores(s, tr, 'train'), fcn_scores(s, vs, 'valsur')
            net, inf = train(s, tr, vs, sc_tr, sc_vs)
            torch.save(net.state_dict(), f'{OUT}/head_s{s}.pt'); info[s] = {**inf, 'sec': time.time() - t0}
            print('seed', s, 'val', round(inf['best_val'], 4), 'ep', inf['epochs'], f'{time.time() - t0:.0f}s', flush=True)
        json.dump(info, open(f'{OUT}/train.json', 'w'), indent=1)
    if what in ('bench', 'all'):
        packs = {f'{s}_{d}': DS.build_test_file(s, d, 'short', seed=0)[0] for s, d, _ in D.test_files()}
        summ, per = evaluate(packs, 'short', loco=True)
        json.dump(dict(summary=summ, per=per), open(f'{OUT}/bench_short.json', 'w'), indent=1)
        print('bench', json.dumps({k: round(v, 4) for k, v in summ.items()}), flush=True)
    if what in ('ext', 'all'):
        caps, groups, counts, packs = pickle.load(open(EXT, 'rb'))
        summ, per = evaluate(packs['mixed'], 'extmixed')
        json.dump(dict(summary=summ, per=per), open(f'{OUT}/ext_mixed.json', 'w'), indent=1)
        print('ext', json.dumps({k: round(v, 4) for k, v in summ.items()}), flush=True)
