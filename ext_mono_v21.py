"""v21 (exploratory): zero-shot external evaluation (Arm A, P_mixed) of the monotone baselines dfmM3/dfmM5 with the
frozen ens_score / ens_adaptive of extval/run_extval.py and the same packs. The certified floor of a monotone ensemble
is taken at the box corner of the SAME candidate set that ens_adaptive searches (seed 0, 64 legitimate vectors plus
the -9..9 dB grid). Writes res_ext/zenodo14212401_v21/summary.json (per-stream auc, auc_c2, floor)."""
import hashlib, json, os, pickle, sys
import numpy as np, torch
from sklearn.metrics import roc_auc_score
W = '/home/claude/work'
sys.path.insert(0, W); sys.path.insert(0, f'{W}/extval')
import run_extval as R  # frozen
from dfv2.train import rel_tensor
SRC = f'{W}/res_ext/zenodo14212401'; OUT = f'{W}/res_ext/zenodo14212401_v21'
os.makedirs(OUT, exist_ok=True)


def cands(d, K=64, seed=0):
    rng = np.random.default_rng(seed)
    leg = np.where(d['y'] == 0)[0]
    pick = leg if len(leg) <= K else leg[rng.choice(len(leg), K, replace=False)]
    c = np.stack([d['ctx'][pick, 2] - d['ctx'][pick, 1], d['ctx'][pick, 3], d['ctx'][pick, 4]], 1)
    g = np.arange(-9, 10, 1.0)
    return np.concatenate([c, np.stack([g / 10.0, g / 3.0, np.abs(g) / 3.0], 1)], 0).astype(np.float32)


@torch.no_grad()
def corner(obj, d):
    E = torch.from_numpy(cands(d)); out = []
    for m, c in obj:
        elo = m.lift_e(E).min(0).values
        ctx = torch.from_numpy(d['ctx'][:, c] if c is not None else d['ctx'])
        rel = rel_tensor(torch.from_numpy(d['xr']), torch.from_numpy(d['xp']))
        out.append(m.score_lifted(rel, ctx[:, 0:2], elo.repeat(len(d['y']), 1)).numpy())
    return np.mean(out, 0)


def xauc(si, sl):
    L = np.sort(sl); return 0.5 * (np.searchsorted(L, si, 'left').sum() + np.searchsorted(L, si, 'right').sum()) / (len(si) * len(sl))


caps, groups, counts, packs = pickle.load(open(f'{SRC}/cache/packs.pkl', 'rb'))
allr = {}
for m in sys.argv[1].split(','):
    obj = [R.load_model(m, s) for s in range(5)]
    per = {}
    for name, d in sorted(packs['mixed'].items()):
        s = R.ens_score(obj, d); sa = R.ens_adaptive(obj, d); sc = corner(obj, d); y = d['y']
        assert np.all(sc[y == 1] <= sa[y == 1] + 1e-5)
        per[name] = dict(auc=float(roc_auc_score(y, s)), auc_c2=float(roc_auc_score(y, sa)), floor=float(xauc(sc[y == 1], s[y == 0])))
    allr[m] = dict(per_stream=per, mean={k: float(np.mean([v[k] for v in per.values()])) for k in ('auc', 'auc_c2', 'floor')})
    print(m, allr[m]['mean'], flush=True)
json.dump(allr, open(f'{OUT}/summary.json', 'w'), indent=1)
