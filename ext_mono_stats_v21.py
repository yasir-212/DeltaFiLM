"""v21: external (Arm A, P_mixed) per-stream comparison DeltaFiLM-C minus monotone baselines (clean AUC, C2* AUC,
certified floor) with the two-way cluster-robust interval of analyses_v16 (station x impostor transmitter), and the
combination of benchmark and external evidence (Fisher, one-sided). -> res/mono_v21_ext_stats.json"""
import sys, json, hashlib, pickle, os
import numpy as np
from scipy.stats import t as tdist, chi2
sys.path.insert(0, '/home/claude/work'); sys.path.insert(0, '/home/claude/work/extval')
import run_extval as R
from sklearn.metrics import roc_auc_score
W = '/home/claude/work'; SRC = f'{W}/res_ext/zenodo14212401'
caps, groups, counts, packs = pickle.load(open(f'{SRC}/cache/packs.pkl', 'rb'))
names = sorted(packs['mixed'].keys())
st = [n.split('|')[1].split('->')[0] for n in names]; im = [n.split('|')[1].split('->')[1] for n in names]


def sc(m, name, kind='s'):
    h = hashlib.sha1(name.encode()).hexdigest()[:12]
    f = f'{SRC}/cache/A_mixed_{h}_{m}_{kind}.npy'
    return np.load(f if os.path.isfile(f) else f'{SRC}/cache/A_mixed_{h}_{m}_s.npy')


def cl_var(e, lab):
    return sum(e[[i for i, l in enumerate(lab) if l == g]].sum() ** 2 for g in set(lab)) / len(e) ** 2


def twoway(d):
    n = len(d); e = d - d.mean()
    v2 = max(cl_var(e, st) + cl_var(e, im) - (e ** 2).sum() / n ** 2, (e ** 2).sum() / n ** 2)
    G = min(len(set(st)), len(set(im))); se = np.sqrt(v2); q = tdist.ppf(0.975, G - 1); t = d.mean() / se
    return dict(mean=float(d.mean()), ci=[float(d.mean() - q * se), float(d.mean() + q * se)], p_one=float(tdist.sf(t, G - 1)),
                p_two=float(2 * tdist.sf(abs(t), G - 1)), wins=int((d > 0).sum()), n=n)


obj = [R.load_model('dfm6c', s) for s in range(5)]
C = {}
for n in names:
    d = packs['mixed'][n]; y = d['y']
    C[n] = dict(auc=roc_auc_score(y, sc('dfm6c', n)), auc_c2=roc_auc_score(y, sc('dfm6c', n, 'sa')), floor=R.ens_cert_floor(obj, d))
Mo = json.load(open(f'{W}/res_ext/zenodo14212401_v21/summary.json'))
out = {}
for m in ('dfmM3', 'dfmM5'):
    out[m] = {k: twoway(np.array([C[n][k] - Mo[m]['per_stream'][n][k] for n in names])) for k in ('auc', 'auc_c2', 'floor')}
    for k, r in out[m].items():
        print(m, k, f"{r['mean']:+.4f} [{r['ci'][0]:+.4f},{r['ci'][1]:+.4f}] p1={r['p_one']:.4f} wins={r['wins']}/{r['n']}")
# Fisher combination with the benchmark (one-sided p = two-sided/2 when the sign favours DeltaFiLM-C)
B = json.load(open(f'{W}/res/mono_v21_stats.json'))
comb = {}
for m in ('dfmM3', 'dfmM5'):
    for k in ('floor', 'adapt'):
        kb, ke = k, ('floor' if k == 'floor' else 'auc_c2')
        pb = B[m][kb]['p'] / 2 if B[m][kb]['mean'] > 0 else 1 - B[m][kb]['p'] / 2
        pe = out[m][ke]['p_one']
        X = -2 * (np.log(pb) + np.log(pe)); comb[f'{m}|{k}'] = dict(p_bench=pb, p_ext=pe, p_fisher=float(chi2.sf(X, 4)))
        print('fisher', m, k, round(pb, 4), round(pe, 4), round(float(chi2.sf(X, 4)), 5))
# benign gain over DeltaFiLM-I: benchmark two-way p = 0.08 (two-sided, +0.0021); external two-way from analyses_v16
A16 = json.load(open(f'{W}/res/analyses_v16.json'))['dfm2i']['auc']
lo, hi = A16['twoway']; G = A16['G']; se = (hi - lo) / (2 * tdist.ppf(0.975, G - 1)); pe = float(tdist.sf(A16['mean'] / se, G - 1))
pb = 0.08 / 2; X = -2 * (np.log(pb) + np.log(pe))
comb['benign_vs_dfm2i'] = dict(p_bench=pb, p_ext=pe, p_fisher=float(chi2.sf(X, 4)), ext_mean=A16['mean'], ext_ci=A16['twoway'])
print('fisher benign', round(pb, 4), round(pe, 4), round(float(chi2.sf(X, 4)), 5))
json.dump(dict(ext=out, combined=comb), open(f'{W}/res/mono_v21_ext_stats.json', 'w'), indent=1)
