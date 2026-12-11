"""v26 (round-3 review P2-1/P2-4): evaluate the IBP-certified DeltaFiLM exactly like DeltaFiLM-C (floor_v5) and
DeltaFiLM-M (mono_eval_v21). Per test capture (P_short, five-seed ensembles): clean scores, C2* scores
(run_sec_v4.adaptive: ensemble-level minimum over the same 83 candidates, same rng) and three certified lower scores
(ensemble mean of per-seed IBP lower bounds, sound for the ensemble mean):
  sc  : evidence box B(E) of the same 83 candidates, CSI fixed (certificate against C2*, comparable with F of
        DeltaFiLM-C and DeltaFiLM-M);
  scJ : joint set, CSI l_inf ball of radius EPS around both frames x B(E);
  scX : CSI ball only, evidence fixed at its observed value (an x-space certificate; it does not cover C2*).
Also post-hoc IBP floors (sc) of the uncertified DeltaFiLM (dfm5). Writes res/security/eqfar/<name>.npz and
res/ibp_v26.json. Usage: python ibp_eval_v26.py dfmB,dfmBe,dfm5"""
import sys, os, json, copy
import numpy as np, torch
sys.path.insert(0, '/home/claude/work')
torch.set_num_threads(int(os.environ.get('NTH', '2')))
import run_sec_v4 as R
from dfv2 import dataset as DS, data as D, attacks as A, metrics as Mx, ibp as I
OUT = '/home/claude/work/res/security/eqfar'
JS = '/home/claude/work/res/ibp_v26.json'
EPS = 0.01


def cross_auc(si, sl):
    L = np.sort(sl); gt = np.searchsorted(L, si, side='left').sum(); ge = np.searchsorted(L, si, side='right').sum()
    return 0.5 * (gt + ge) / (len(si) * len(sl))


@torch.no_grad()
def lower(obj, d, cand, eps, box=True, bs=1024):
    lo_e, hi_e = torch.from_numpy(cand.min(0)), torch.from_numpy(cand.max(0))
    out = []
    for m, c in obj.models:
        m.eval(); res = []
        for i in range(0, len(d['y']), bs):
            sl = slice(i, i + bs)
            ctx = torch.from_numpy(d['ctx'][sl][:, c]); n = len(ctx)
            if box:
                el, eh = lo_e.repeat(n, 1), hi_e.repeat(n, 1)
            else:
                e0 = torch.stack([ctx[:, 2] - ctx[:, 1], ctx[:, 3], ctx[:, 4]], 1); el, eh = e0, e0
            _, l, _ = I.joint_bounds(m, torch.from_numpy(d['xr'][sl]), torch.from_numpy(d['xp'][sl]), ctx, eps, el, eh)
            res.append(l.numpy())
        out.append(np.concatenate(res))
    return np.mean(out, 0)


def run(name):
    obj = R.Neural(name); cert = name != 'dfm5'
    store, per = {}, {k: [] for k in ('clean', 'adapt', 'F', 'FJ', 'FX')}
    for s, dc, _ in D.test_files():
        d, v = DS.build_test_file(s, dc, 'short', seed=0)
        rng = np.random.default_rng(1000 * s + dc)
        A.forge_context(d, rng)
        clean = obj.score(d, v)
        cand = R.candidates(d, copy.deepcopy(rng))
        adapt = R.adaptive(obj, d, v, rng)
        y = d['y']; k = f'{s}_{dc}'
        sc = lower(obj, d, cand, 0.0)
        assert np.all(sc[y == 1] <= adapt[y == 1] + 1e-4), 'IBP bound violated'
        store[f'{k}|y'] = y; store[f'{k}|clean'] = clean; store[f'{k}|adapt'] = adapt; store[f'{k}|sc'] = sc
        per['clean'].append(Mx.auc(y, clean)); per['adapt'].append(Mx.auc(y, adapt))
        per['F'].append(cross_auc(sc[y == 1], clean[y == 0]))
        if cert:
            scJ = lower(obj, d, cand, EPS); scX = lower(obj, d, cand, EPS, box=False)
            store[f'{k}|scJ'] = scJ; store[f'{k}|scX'] = scX
            per['FJ'].append(cross_auc(scJ[y == 1], clean[y == 0])); per['FX'].append(cross_auc(scX[y == 1], clean[y == 0]))
        print(name, k, *(round(v_[-1], 4) for v_ in per.values() if v_), flush=True)
    np.savez_compressed(f'{OUT}/{name}{"" if cert else "_ibp"}.npz', **store)
    r = {k: float(np.mean(v_)) for k, v_ in per.items() if v_}
    if cert:
        ym = {f'{s}_{dc}': DS.build_test_file(s, dc, 'mixed', seed=0)[0]['y'] for s, dc, _ in D.test_files()}
        r['mixed_seedmean'] = float(np.mean([np.mean([Mx.auc(ym[k], np.load(f'/home/claude/work/res/scores/HY/{name}_s{sd}.npz')[f'mixed|{k}'])
                                                      for k in ym]) for sd in range(5)]))
    allr = json.load(open(JS)) if os.path.isfile(JS) else {}
    allr[name] = r; json.dump(allr, open(JS, 'w'), indent=1)
    print(name, r, flush=True)


if __name__ == '__main__':
    for n in sys.argv[1].split(','):
        run(n)
