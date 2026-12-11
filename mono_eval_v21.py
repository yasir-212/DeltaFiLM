"""v21 (review P1-1): evaluate the monotone-in-evidence baselines exactly like DeltaFiLM-C in floor_v5 / eqfar_loco_v8.
Per test capture (P_short, five-seed ensembles): clean scores, C2* scores (run_sec_v4.adaptive: ensemble-level minimum
over the same 83 candidates, same rng), and the certified score at the box corner e_lo of the SAME candidate set
(ensemble mean of monotone networks is monotone, so the corner bound is sound for the ensemble).
Writes res/security/eqfar/<name>.npz (keys y, clean, adapt, sc as for certified detectors) and
res/mono_v21.json with mean per-capture AUCs (clean, C2*, corner floor F_M), the exact-envelope gap and seed-mean
P_mixed AUC. LOCO detection is then computed by eqfar_loco_v8.py.
Usage: python mono_eval_v21.py dfmM3,dfmM5"""
import sys, os, json, copy
import numpy as np, torch
sys.path.insert(0, '/home/claude/work')
torch.set_num_threads(int(os.environ.get('NTH', '2')))
import run_sec_v4 as R
from dfv2 import dataset as DS, data as D, attacks as A, metrics as Mx
from dfv2.train import rel_tensor
OUT = '/home/claude/work/res/security/eqfar'
JS = '/home/claude/work/res/mono_v21.json'


def cross_auc(si, sl):
    L = np.sort(sl); gt = np.searchsorted(L, si, side='left').sum(); ge = np.searchsorted(L, si, side='right').sum()
    return 0.5 * (gt + ge) / (len(si) * len(sl))


@torch.no_grad()
def corner_score(obj, d, cand):
    out = []
    for m, c in obj.models:
        E = torch.from_numpy(cand)
        El = m.lift_e(E)
        elo = El.min(0).values
        ctx = torch.from_numpy(d['ctx'][:, c] if c is not None else d['ctx'])
        rel = rel_tensor(torch.from_numpy(d['xr']), torch.from_numpy(d['xp']))
        out.append(m.score_lifted(rel, ctx[:, 0:2], elo.repeat(len(d['y']), 1)).numpy())
    return np.mean(out, 0)


def run(name):
    obj = R.Neural(name)
    store, per = {}, {'clean': [], 'adapt': [], 'floor': []}
    for s, dc, _ in D.test_files():
        d, v = DS.build_test_file(s, dc, 'short', seed=0)
        rng = np.random.default_rng(1000 * s + dc)
        A.forge_context(d, rng)
        clean = obj.score(d, v)
        cand = R.candidates(d, copy.deepcopy(rng))
        adapt = R.adaptive(obj, d, v, rng)
        sc = corner_score(obj, d, cand)
        y = d['y']
        store[f'{s}_{dc}|y'] = y; store[f'{s}_{dc}|clean'] = clean; store[f'{s}_{dc}|adapt'] = adapt; store[f'{s}_{dc}|sc'] = sc
        per['clean'].append(Mx.auc(y, clean)); per['adapt'].append(Mx.auc(y, adapt))
        per['floor'].append(cross_auc(sc[y == 1], clean[y == 0]))
        assert np.all(sc[y == 1] <= adapt[y == 1] + 1e-5), 'corner bound violated'
        print(name, s, dc, round(per['clean'][-1], 4), round(per['adapt'][-1], 4), round(per['floor'][-1], 4), flush=True)
    np.savez_compressed(f'{OUT}/{name}.npz', **store)
    mixed = []
    ym = {f'{s}_{dc}': DS.build_test_file(s, dc, 'mixed', seed=0)[0]['y'] for s, dc, _ in D.test_files()}
    for seed in range(5):
        z = np.load(f'/home/claude/work/res/scores/HY/{name}_s{seed}.npz')
        mixed.append(np.mean([Mx.auc(ym[k], z[f'mixed|{k}']) for k in ym]))
    r = {k: float(np.mean(v)) for k, v in per.items()}
    r['mixed_seedmean'] = float(np.mean(mixed))
    allr = json.load(open(JS)) if os.path.isfile(JS) else {}
    allr[name] = r; json.dump(allr, open(JS, 'w'), indent=1)
    print(name, r, flush=True)


if __name__ == '__main__':
    for n in sys.argv[1].split(','):
        run(n)
