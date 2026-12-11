"""v26 (exploratory): external (Arm A, P_mixed) box floors of the IBP-certified detectors when the evidence box also
covers power offsets up to +-30 dB, against the range-free floor of DeltaFiLM-C (two-way interval and Fisher pooling
with the benchmark result in res/ibp_wide_stats_v26.json). -> res/ibp_wide_ext_v26.json"""
import sys, json, os
import numpy as np, torch
sys.path.insert(0, '/home/claude/work'); sys.path.insert(0, '/home/claude/work/extval')
from scipy.stats import chi2
import ext_mono_stats_v21 as S        # DeltaFiLM-C per-stream floors (S.C), twoway()
import run_extval as R
from dfv2 import ibp as I
torch.set_num_threads(int(os.environ.get('NTH', '2')))


def cands(d, Dm, K=64, seed=0):
    rng = np.random.default_rng(seed)
    leg = np.where(d['y'] == 0)[0]
    pick = leg if len(leg) <= K else leg[rng.choice(len(leg), K, replace=False)]
    c = np.stack([d['ctx'][pick, 2] - d['ctx'][pick, 1], d['ctx'][pick, 3], d['ctx'][pick, 4]], 1)
    g = np.arange(-Dm, Dm + 1, 1.0)
    return np.concatenate([c, np.stack([g / 10.0, g / 3.0, np.abs(g) / 3.0], 1)], 0).astype(np.float32)


@torch.no_grad()
def lower(obj, d, E, bs=2048):
    lo_e, hi_e = torch.from_numpy(E.min(0)), torch.from_numpy(E.max(0)); out = []
    for m, c in obj:
        m.eval(); res = []
        for i in range(0, len(d['y']), bs):
            sl = slice(i, i + bs); ctx = torch.from_numpy(d['ctx'][sl][:, c]); n = len(ctx)
            res.append(I.joint_bounds(m, torch.from_numpy(d['xr'][sl]), torch.from_numpy(d['xp'][sl]), ctx, 0.0,
                                      lo_e.repeat(n, 1), hi_e.repeat(n, 1))[1].numpy())
        out.append(np.concatenate(res))
    return np.mean(out, 0)


def xauc(si, sl):
    L = np.sort(sl); return 0.5 * (np.searchsorted(L, si, 'left').sum() + np.searchsorted(L, si, 'right').sum()) / (len(si) * len(sl))


Bw = json.load(open('/home/claude/work/res/ibp_wide_stats_v26.json'))
out = {}
for m in sys.argv[1].split(','):
    obj = [R.load_model(m, s) for s in range(5)]
    per = {}
    for n in S.names:
        d = S.packs['mixed'][n]; y = d['y']; s = R.ens_score(obj, d)
        sc = lower(obj, d, cands(d, 30))
        per[n] = float(xauc(sc[y == 1], s[y == 0]))
    diff = S.twoway(np.array([S.C[n]['floor'] - per[n] for n in S.names]))
    b = Bw[f'{m}|pm30']; pb = b['p'] / 2 if b['mean'] > 0 else 1 - b['p'] / 2
    pf = float(chi2.sf(-2 * (np.log(pb) + np.log(diff['p_one'])), 4))
    out[m] = dict(mean_floor_pm30=float(np.mean(list(per.values()))), per_stream=per, diff=diff, p_bench_one=pb, p_fisher=pf)
    print(m, round(out[m]['mean_floor_pm30'], 4), f"diff {diff['mean']:+.4f} [{diff['ci'][0]:+.4f},{diff['ci'][1]:+.4f}] p1={diff['p_one']:.4f} wins={diff['wins']}/{diff['n']} fisher={pf:.4f}", flush=True)
json.dump(out, open('/home/claude/work/res/ibp_wide_ext_v26.json', 'w'), indent=1, default=float)
