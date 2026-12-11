"""v16: dependence-robust intervals for the external comparisons (Arm A, P_mixed). Every stream is an ordered pair
(station transmitter -> impostor transmitter) and transmitters recur across streams and recordings. For the mean
per-stream difference DeltaFiLM-C minus detector we report
  (i) the two-way cluster-robust interval of Cameron, Gelbach and Miller (clusters: station MAC, impostor MAC), and
  (ii) a multi-membership transmitter-cluster interval (each stream belongs to both of its transmitters),
with t quantiles on G-1 (two-way, G = clusters of the smaller dimension) and T-1 (T = transmitters) degrees of freedom.
Both variances are floored at the independence variance. Output: res/analyses_v16.json"""
import sys, json, hashlib, pickle, os
import numpy as np
from scipy.stats import t as tdist
sys.path.insert(0, '/home/claude/work'); sys.path.insert(0, '/home/claude/work/extval')
from sklearn.metrics import roc_auc_score, roc_curve
W = '/home/claude/work'; SRC = f'{W}/res_ext/zenodo14212401'; BL = f'{W}/res_ext/zenodo14212401_bl14'
caps, groups, counts, packs = pickle.load(open(f'{SRC}/cache/packs.pkl', 'rb'))
names = sorted(packs['mixed'].keys())


def sc(m, name, kind='s'):
    d = packs['mixed'][name]
    if m in ('fcn', 'litenp', 'npw_age', 'neuralpred'):
        tag = {'fcn': 'A_fcn', 'litenp': 'A_litenp', 'npw_age': 'A_npw', 'neuralpred': 'A_npred'}[m]
        h = hashlib.sha1(f'{d["file"][0]}|{len(d["y"])}|{float(d["age"].sum()):.6f}'.encode()).hexdigest()[:16]
        return np.load(f'{BL}/cache/{tag}_{h}.npy')
    h = hashlib.sha1(name.encode()).hexdigest()[:12]
    f = f'{SRC}/cache/A_mixed_{h}_{m}_{kind}.npy'
    return np.load(f if os.path.isfile(f) else f'{SRC}/cache/A_mixed_{h}_{m}_s.npy')


def pd_at(y, s, far=0.01):
    fpr, tpr, _ = roc_curve(y, s); return float(np.max(tpr[fpr <= far]))


def metr(m, n):
    y = packs['mixed'][n]['y']; s, sa = sc(m, n), sc(m, n, 'sa')
    return dict(auc=roc_auc_score(y, s), auc_c2=roc_auc_score(y, sa), pd=pd_at(y, s), pd_c2=pd_at(y, sa))


st = [n.split('|')[1].split('->')[0] for n in names]; im = [n.split('|')[1].split('->')[1] for n in names]


def cl_var(e, lab):
    out = 0.0
    for g in set(lab):
        out += e[[i for i, l in enumerate(lab) if l == g]].sum() ** 2
    return out / len(e) ** 2


def intervals(d):
    n = len(d); e = d - d.mean()
    v2 = cl_var(e, st) + cl_var(e, im) - (e ** 2).sum() / n ** 2          # CGM two-way (stream = intersection cell)
    v2 = max(v2, (e ** 2).sum() / n ** 2)
    G = min(len(set(st)), len(set(im)))
    tx = sorted(set(st) | set(im))
    vm = sum(((e[[i for i in range(n) if st[i] == t or im[i] == t]]).sum()) ** 2 for t in tx) / n ** 2 - (e ** 2).sum() / n ** 2
    vm = max(vm, (e ** 2).sum() / n ** 2)
    q2, qm = tdist.ppf(0.975, G - 1), tdist.ppf(0.975, len(tx) - 1)
    return dict(mean=float(d.mean()), twoway=[float(d.mean() - q2 * np.sqrt(v2)), float(d.mean() + q2 * np.sqrt(v2))],
                multi=[float(d.mean() - qm * np.sqrt(vm)), float(d.mean() + qm * np.sqrt(vm))], G=G, T=len(tx))


M = {m: [metr(m, n) for n in names] for m in ['dfm6c', 'pearson', 'npw_age', 'neuralpred', 'litenp', 'fcn', 'cnn', 'dfm2i', 'mlp_ctx']}
OUT = {}
for m in M:
    if m == 'dfm6c':
        continue
    OUT[m] = {k: intervals(np.array([a[k] - b[k] for a, b in zip(M['dfm6c'], M[m])])) for k in ('auc', 'auc_c2', 'pd', 'pd_c2')}
json.dump(OUT, open(f'{W}/res/analyses_v16.json', 'w'), indent=1)
for m, v in OUT.items():
    print(m, {k: (round(x['mean'], 3), [round(y, 3) for y in x['twoway']], [round(y, 3) for y in x['multi']]) for k, x in v.items() if k in ('auc', 'auc_c2')})
print('clusters', OUT['fcn']['auc']['G'], OUT['fcn']['auc']['T'])
