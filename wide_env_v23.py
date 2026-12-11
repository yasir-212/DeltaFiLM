"""v23 (re-review P1-1, exploratory): power forgery beyond the assumed evidence set.
The C2* attacker of Definition 1 picks e from E = {legitimate evidence of the capture} plus power offsets
D in [-9, 9] dB (run_sec_v4.GRID). Here the attacker may also use offsets |D| <= Dmax for Dmax in WIDE, as a radio
with a larger power range or a step attenuator allows, so the readings fall outside the set assumed by the AP.
Everything else is identical to mono_eval_v21 / floor_v5: P_short, five-seed ensembles, same rng and same 64
legitimate candidates, ensemble-level minimum over candidates.
For each detector and Dmax we store the attacked impostor scores. For the monotone detectors we also store the
corner score at the coordinatewise minimum of (a) the assumed set (Dmax = 9) and (b) the widened set, and, as the
limit of an unbounded power range, the score at e1 = e2 = -LIM (lifted: also -e1 = -e2 = -LIM), e3 = 0.
Writes res/wide_env_v23/<name>.npz and res/wide_env_v23.json.
Usage: python wide_env_v23.py dfm6c,dfmM3,dfmM5,dfm5,dfm5_noaca,mlp_ctx"""
import sys, os, json, copy
import numpy as np, torch
sys.path.insert(0, '/home/claude/work')
torch.set_num_threads(int(os.environ.get('NTH', '1')))
import run_sec_v4 as R
from dfv2 import dataset as DS, data as D, attacks as A, metrics as Mx
from dfv2.train import rel_tensor
OUT = '/home/claude/work/res/wide_env_v23'
os.makedirs(OUT, exist_ok=True)
WIDE = [9, 15, 20, 30]
GRIDW = np.arange(-max(WIDE), max(WIDE) + 1, 1.0)
LIM = 100.0   # scaled units: 1000 dB of SNR change, far beyond any receiver range


def grid_cand(g):
    return np.stack([g / 10.0, g / 3.0, np.abs(g) / 3.0], 1).astype(np.float32)


def scores_for(obj, d, v, idx, cand):
    """Ensemble-mean score of rows idx with every candidate evidence -> (len(idx), len(cand))."""
    nc = len(cand)
    big = {k: np.repeat(val[idx], nc, 0) for k, val in d.items()}
    cc = np.tile(cand, (len(idx), 1))
    big['ctx'][:, 2] = big['ctx'][:, 1] + cc[:, 0]
    big['ctx'][:, 3] = cc[:, 1]
    big['ctx'][:, 4] = cc[:, 2]
    return obj.score(big, v).reshape(len(idx), nc)


@torch.no_grad()
def corner(obj, d, elo_fn):
    out = []
    for m, c in obj.models:
        elo = elo_fn(m)
        ctx = torch.from_numpy(d['ctx'][:, c] if c is not None else d['ctx'])
        rel = rel_tensor(torch.from_numpy(d['xr']), torch.from_numpy(d['xp']))
        out.append(m.score_lifted(rel, ctx[:, 0:2], elo.repeat(len(d['y']), 1)).numpy())
    return np.mean(out, 0)


def cross_auc(si, sl):
    L = np.sort(sl)
    return 0.5 * (np.searchsorted(L, si, 'left').sum() + np.searchsorted(L, si, 'right').sum()) / (len(si) * len(sl))


def run(name):
    obj = R.Neural(name)
    mono = hasattr(obj.models[0][0], 'lift_e')
    store = {}
    for s, dc, _ in D.test_files():
        d, v = DS.build_test_file(s, dc, 'short', seed=0)
        rng = np.random.default_rng(1000 * s + dc)
        A.forge_context(d, rng)                          # consume the rng exactly as floor_v5 / mono_eval_v21
        clean = obj.score(d, v)
        cand = R.candidates(d, copy.deepcopy(rng))       # identical to the candidates of R.adaptive
        nleg = len(cand) - len(R.GRID)
        leg = cand[:nleg]
        att = np.where(d['y'] == 1)[0]
        S_leg = scores_for(obj, d, v, att, leg)
        S_grid = scores_for(obj, d, v, att, grid_cand(GRIDW))
        k = f'{s}_{dc}'
        store[f'{k}|y'] = d['y']; store[f'{k}|clean'] = clean
        for Dm in WIDE:
            sel = np.abs(GRIDW) <= Dm
            a = clean.copy(); a[att] = np.minimum(S_leg.min(1), S_grid[:, sel].min(1))
            store[f'{k}|adapt{Dm}'] = a
        if mono:
            for Dm in WIDE:
                Ew = np.concatenate([leg, grid_cand(GRIDW[np.abs(GRIDW) <= Dm])], 0)
                store[f'{k}|corner{Dm}'] = corner(obj, d, lambda m, Ew=Ew: m.lift_e(torch.from_numpy(Ew)).min(0).values)
            lim = torch.tensor([[-LIM, -LIM, 0.0]])
            def inf_fn(m):
                el = m.lift_e(lim)[0].clone()
                el[3:] = -LIM                            # lifted coordinates -e1, -e2 also at their infimum
                return el
            store[f'{k}|cornerinf'] = corner(obj, d, inf_fn)
        print(name, k, ' '.join(f'{Dm}:{Mx.auc(d["y"], store[f"{k}|adapt{Dm}"]):.4f}' for Dm in WIDE), flush=True)
    np.savez_compressed(f'{OUT}/{name}.npz', **store)


def summarize(names):
    res = {}
    ref = '/home/claude/work/res/security/eqfar'
    for n in names:
        z = np.load(f'{OUT}/{n}.npz'); files = sorted({k.split('|')[0] for k in z.files})
        zr = np.load(f'{ref}/{n}.npz')
        r = {'clean': float(np.mean([Mx.auc(z[f'{f}|y'], z[f'{f}|clean']) for f in files]))}
        # sanity: Dmax = 9 reproduces the stored C2* scores
        r['max_dev_vs_stored_c2'] = float(max(np.abs(z[f'{f}|adapt9'] - zr[f'{f}|adapt']).max() for f in files))
        for Dm in WIDE:
            r[f'adapt{Dm}'] = float(np.mean([Mx.auc(z[f'{f}|y'], z[f'{f}|adapt{Dm}']) for f in files]))
        if f'{files[0]}|corner9' in z.files:
            for key in [f'corner{Dm}' for Dm in WIDE] + ['cornerinf']:
                r[f'F_{key}'] = float(np.mean([cross_auc(z[f'{f}|{key}'][z[f'{f}|y'] == 1], z[f'{f}|clean'][z[f'{f}|y'] == 0]) for f in files]))
            for Dm in WIDE:   # does the attack beyond the assumed set go below the assumed corner bound?
                viol = [((z[f'{f}|adapt{Dm}'] < z[f'{f}|corner9'] - 1e-6) & (z[f'{f}|y'] == 1)).sum() for f in files]
                nimp = sum(int((z[f'{f}|y'] == 1).sum()) for f in files)
                r[f'viol_pairs{Dm}'] = int(sum(viol)); r[f'viol_frac{Dm}'] = float(sum(viol) / nimp)
                r[f'viol_caps{Dm}'] = int(sum(v > 0 for v in viol))
                # AUC-level: attacked AUC below the assumed certificate F_corner9, per capture
                cap = [Mx.auc(z[f'{f}|y'], z[f'{f}|adapt{Dm}']) < cross_auc(z[f'{f}|corner9'][z[f'{f}|y'] == 1], z[f'{f}|clean'][z[f'{f}|y'] == 0]) - 1e-9 for f in files]
                r[f'auc_below_F9_caps{Dm}'] = int(sum(cap))
        if f'{files[0]}|sc' in zr.files:
            r['F'] = float(np.mean([cross_auc(zr[f'{f}|sc'][zr[f'{f}|y'] == 1], zr[f'{f}|clean'][zr[f'{f}|y'] == 0]) for f in files]))
            # the certified floor holds pair by pair for every Dmax
            r['floor_holds_all'] = bool(all((z[f'{f}|adapt{Dm}'][z[f'{f}|y'] == 1] >= zr[f'{f}|sc'][zr[f'{f}|y'] == 1] - 1e-5).all() for f in files for Dm in WIDE))
        res[n] = r
        print(n, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    json.dump(res, open('/home/claude/work/res/wide_env_v23.json', 'w'), indent=1)


if __name__ == '__main__':
    if sys.argv[1] == 'summary':
        summarize(sys.argv[2].split(','))
    else:
        for n in sys.argv[1].split(','):
            if not os.path.isfile(f'{OUT}/{n}.npz'):
                run(n)
