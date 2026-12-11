"""v15 analyses requested in review (all from existing frozen scores; no model, threshold rule or protocol changes).
 A  per-capture evidence gap rho_c = AUC(s^C)_c - F_c and attacked-AUC margin over F (benchmark, P_short, ensembles)
 B  sensitivity of DeltaFiLM-C vs every published detector to the resampling unit on the benchmark
    (capture bootstrap, leave-one-environment-out, per environment, per separation)
 C  external test (Arm A, P_mixed): ROC-based P_D at an exactly equal 1% FAR per stream (clean and C2*), and sensitivity
    to the resampling unit (stream bootstrap, leave-one-recording-out, leave-one-transmitter-out)
 D  closed loop at equal FAR: anchored maintenance, q = 0.5 (references and thresholds do not depend on decisions), one
    pooled threshold per detector at a realized 1% FAR on the station's decided frames, P_D under C2* power forgery
Output: res/analyses_v15.json"""
import sys, json, glob, hashlib, pickle
import numpy as np
sys.path.insert(0, '/home/claude/work'); sys.path.insert(0, '/home/claude/work/extval')
from sklearn.metrics import roc_auc_score, roc_curve
W = '/home/claude/work'
OUT = {}
PUB = ['pearson', 'npw_age', 'neuralpred', 'litenp', 'fcn', 'cnn']
rng = np.random.default_rng(2026)


def auc(y, s):
    return float(roc_auc_score(y, s))


def pd_at(y, s, far=0.01):
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.max(tpr[fpr <= far]))


def boot_ci(v, B=5000):
    v = np.asarray(v); idx = rng.integers(0, len(v), (B, len(v)))
    m = v[idx].mean(1); return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


# ---------------- A: evidence gap per capture
z = np.load(f'{W}/res/security/eqfar/dfm6c.npz'); files = sorted({k.split('|')[0] for k in z.files})
rho, marg = [], []
for f in files:
    y = z[f'{f}|y'].astype(bool); sc, cl, ad = z[f'{f}|sc'], z[f'{f}|clean'], z[f'{f}|adapt']
    F = float(np.mean(sc[y][:, None] > cl[~y][None, :]) + 0.5 * np.mean(sc[y][:, None] == cl[~y][None, :]))
    rho.append(auc(y, sc) - F); marg.append(auc(y, ad) - F)
OUT['A'] = dict(rho_mean=float(np.mean(rho)), rho_median=float(np.median(rho)), rho_max=float(np.max(rho)),
                rho_q90=float(np.percentile(rho, 90)), margin_min=float(np.min(marg)), margin_mean=float(np.mean(marg)),
                n=len(files))
print('A', OUT['A'], flush=True)

# ---------------- B: benchmark sensitivity (per-capture AUC, five-seed ensembles; C2* AUC for DeltaFiLM-C)
import fig_quad_v14 as Q
P = Q.packs('short')
base = {m: {f: auc(P[f]['y'], Q.short_scores(m)[f]) for f in Q.FILES} for m in PUB}
dfc = {f: auc(z[f'{f}|y'], z[f'{f}|adapt']) for f in files}
B = {}
for m in PUB:
    d = np.array([dfc[f] - base[m][f] for f in Q.FILES])
    env = {e: float(np.mean([dfc[f] - base[m][f] for f in Q.FILES if f.startswith(f'{e}_')])) for e in (1, 2, 3, 4)}
    sep = {}
    for f in Q.FILES:
        sep.setdefault(f.split('_')[1], []).append(dfc[f] - base[m][f])
    loeo = [float(np.mean([dfc[f] - base[m][f] for f in Q.FILES if not f.startswith(f'{e}_')])) for e in (1, 2, 3, 4)]
    B[m] = dict(mean=float(d.mean()), ci_capture=boot_ci(d), wins=int((d > 0).sum()), env=env, loeo_min=min(loeo),
                sep_min=float(min(np.mean(v) for v in sep.values())))
OUT['B'] = B
print('B', {m: (round(v['mean'], 4), [round(x, 4) for x in v['ci_capture']], v['wins'], round(v['loeo_min'], 4), round(v['sep_min'], 4)) for m, v in B.items()}, flush=True)

# ---------------- C: external, Arm A, P_mixed
SRC = f'{W}/res_ext/zenodo14212401'; BL = f'{W}/res_ext/zenodo14212401_bl14'
caps, groups, counts, packs = pickle.load(open(f'{SRC}/cache/packs.pkl', 'rb'))
names = sorted(packs['mixed'].keys())


def ext_scores(m, name, kind='s'):
    d = packs['mixed'][name]
    if m in ('fcn', 'litenp', 'npw_age', 'neuralpred'):
        tag = {'fcn': 'A_fcn', 'litenp': 'A_litenp', 'npw_age': 'A_npw', 'neuralpred': 'A_npred'}[m]
        h = hashlib.sha1(f'{d["file"][0]}|{len(d["y"])}|{float(d["age"].sum()):.6f}'.encode()).hexdigest()[:16]
        return np.load(f'{BL}/cache/{tag}_{h}.npy')
    h = hashlib.sha1(name.encode()).hexdigest()[:12]
    f = f'{SRC}/cache/A_mixed_{h}_{m}_{kind}.npy'
    import os
    if kind == 'sa' and not os.path.isfile(f):
        f = f'{SRC}/cache/A_mixed_{h}_{m}_s.npy'          # power-blind: C2* leaves the score unchanged
    return np.load(f)


EXT = ['pearson', 'npw_age', 'neuralpred', 'litenp', 'fcn', 'cnn', 'dfm3_csi', 'dfm2i', 'mlp_ctx', 'mlp_ctx_aca', 'dfm5', 'dfm6c']
per = {m: {n: dict(auc=auc(packs['mixed'][n]['y'], ext_scores(m, n)), auc_c2=auc(packs['mixed'][n]['y'], ext_scores(m, n, 'sa')),
                   pd=pd_at(packs['mixed'][n]['y'], ext_scores(m, n)), pd_c2=pd_at(packs['mixed'][n]['y'], ext_scores(m, n, 'sa')))
           for n in names} for m in EXT}
C = {'per_method': {m: {k: float(np.mean([per[m][n][k] for n in names])) for k in ('auc', 'auc_c2', 'pd', 'pd_c2')} for m in EXT}}
rec = sorted(set(groups[n] for n in names))
tx = sorted(set(sum([n.split('|')[1].split('->') for n in names], [])))
sens = {}
for m in PUB + ['dfm2i', 'mlp_ctx']:
    sens[m] = {}
    for k in ('auc', 'auc_c2', 'pd', 'pd_c2'):
        d = np.array([per['dfm6c'][n][k] - per[m][n][k] for n in names])
        loro = [float(np.mean([per['dfm6c'][n][k] - per[m][n][k] for n in names if groups[n] != g])) for g in rec]
        loto = [float(np.mean([per['dfm6c'][n][k] - per[m][n][k] for n in names if t not in n.split('|')[1].split('->')])) for t in tx
                if any(t not in n.split('|')[1].split('->') for n in names)]
        sens[m][k] = dict(mean=float(d.mean()), ci_stream=boot_ci(d), wins=int((d > 0).sum()), loro=[min(loro), max(loro)],
                          loto=[min(loto), max(loto)])
C['sens'] = sens; C['n_streams'] = len(names); C['n_recordings'] = len(rec); C['n_transmitters'] = len(tx)
OUT['C'] = C
print('C per-method', {m: {k: round(v, 3) for k, v in C['per_method'][m].items()} for m in EXT}, flush=True)
print('C sens', {m: {k: (round(v['mean'], 3), [round(x, 3) for x in v['ci_stream']], v['wins'], [round(x, 3) for x in v['loro']], [round(x, 3) for x in v['loto']]) for k, v in s.items()} for m, s in sens.items()}, flush=True)

# ---------------- D: closed loop at equal FAR (anchored, q = 0.5)
import report_v10 as R10
DOUT = {}
for m in ['dfm6c', 'dfm2i', 'mlp_ctx', 'dfm3_csi', 'cnn', 'fcn', 'litenp', 'neuralpred', 'npw_age', 'pearson']:
    test = R10.load('test', m, 'none', 'v9')
    X = test[('anchored', 0.5, 'h1att')]
    leg = np.concatenate([x['score'][x['dec'] & ~x['mal']] for x in X.values()])
    imp = np.concatenate([x['score'][x['dec'] & x['mal']] for x in X.values()])
    res = {}
    for far in (0.005, 0.01):
        thr = np.quantile(leg, 1 - far)
        res[str(far)] = dict(pd=float(np.mean(imp > thr)), far=float(np.mean(leg > thr)))
    res['auc'] = float(roc_auc_score(np.r_[np.zeros(len(leg)), np.ones(len(imp))], np.r_[leg, imp]))
    res['n_leg'], res['n_imp'] = int(len(leg)), int(len(imp))
    DOUT[m] = res
OUT['D'] = DOUT
print('D', {m: (round(v['0.01']['pd'], 3), round(v['0.005']['pd'], 3), round(v['auc'], 4), v['n_leg'], v['n_imp']) for m, v in DOUT.items()}, flush=True)
json.dump(OUT, open(f'{W}/res/analyses_v15.json', 'w'), indent=1)
print('saved')
