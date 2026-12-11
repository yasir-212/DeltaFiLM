"""v26 (round-3 review P2-1/P2-4, exploratory): external rows of the IBP-certified DeltaFiLM. Same frozen pipeline,
packs and candidate set as ext_mono_v23.py (Arm A, P_mixed, zero-shot five-seed ensembles): clean AUC, C2* AUC,
ROC-based detection at an exactly equal 1% FAR (clean and C2*) and the IBP floor over the bounding box of the
same candidates (CSI fixed; and the joint set with the CSI ball eps = 0.01). Writes res_ext/zenodo14212401_v26/summary.json."""
import json, os, pickle, sys
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
W = '/home/claude/work'
sys.path.insert(0, W); sys.path.insert(0, f'{W}/extval')
import run_extval as R  # frozen
import torch
torch.set_num_threads(int(os.environ.get('NTH', '2')))
from dfv2 import ibp as I
SRC = f'{W}/res_ext/zenodo14212401'; OUT = f'{W}/res_ext/zenodo14212401_v26'
os.makedirs(OUT, exist_ok=True)
EPS = 0.01


def cands(d, K=64, seed=0):  # as ext_mono_v23.py
    rng = np.random.default_rng(seed)
    leg = np.where(d['y'] == 0)[0]
    pick = leg if len(leg) <= K else leg[rng.choice(len(leg), K, replace=False)]
    c = np.stack([d['ctx'][pick, 2] - d['ctx'][pick, 1], d['ctx'][pick, 3], d['ctx'][pick, 4]], 1)
    g = np.arange(-9, 10, 1.0)
    return np.concatenate([c, np.stack([g / 10.0, g / 3.0, np.abs(g) / 3.0], 1)], 0).astype(np.float32)


@torch.no_grad()
def ibp_lower(obj, d, eps, bs=2048):
    E = cands(d); lo_e, hi_e = torch.from_numpy(E.min(0)), torch.from_numpy(E.max(0)); out = []
    for m, c in obj:
        m.eval(); res = []
        for i in range(0, len(d['y']), bs):
            sl = slice(i, i + bs); ctx = torch.from_numpy(d['ctx'][sl][:, c]); n = len(ctx)
            _, l, _ = I.joint_bounds(m, torch.from_numpy(d['xr'][sl]), torch.from_numpy(d['xp'][sl]), ctx, eps,
                                     lo_e.repeat(n, 1), hi_e.repeat(n, 1))
            res.append(l.numpy())
        out.append(np.concatenate(res))
    return np.mean(out, 0)


def xauc(si, sl):
    L = np.sort(sl); return 0.5 * (np.searchsorted(L, si, 'left').sum() + np.searchsorted(L, si, 'right').sum()) / (len(si) * len(sl))


def pd_at(y, s, far=0.01):
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.max(tpr[fpr <= far]))


caps, groups, counts, packs = pickle.load(open(f'{SRC}/cache/packs.pkl', 'rb'))
fn = f'{OUT}/summary.json'
allr = json.load(open(fn)) if os.path.isfile(fn) else {}
for m in sys.argv[1].split(','):
    obj = [R.load_model(m, s) for s in range(5)]
    per = {}
    for name, d in sorted(packs['mixed'].items()):
        s = R.ens_score(obj, d); sa = R.ens_adaptive(obj, d); y = d['y']
        sc = ibp_lower(obj, d, 0.0); scj = ibp_lower(obj, d, EPS)
        assert np.all(sc[y == 1] <= sa[y == 1] + 1e-4), 'IBP bound violated'
        per[name] = dict(auc=float(roc_auc_score(y, s)), auc_c2=float(roc_auc_score(y, sa)), floor=float(xauc(sc[y == 1], s[y == 0])),
                         floor_joint=float(xauc(scj[y == 1], s[y == 0])), pd=pd_at(y, s), pd_c2=pd_at(y, sa))
        print(m, name, {k: round(v, 4) for k, v in per[name].items()}, flush=True)
    allr[m] = dict(per_stream=per, mean={k: float(np.mean([v[k] for v in per.values()])) for k in per[next(iter(per))]})
    print(m, allr[m]['mean'], flush=True)
    json.dump(allr, open(fn, 'w'), indent=1)
