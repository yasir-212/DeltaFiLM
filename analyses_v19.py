"""v19 analyses requested by the deep review (all from existing frozen scores and replays; no model, threshold rule or
protocol changes).
 A  benchmark inference that respects the design: the 28 test captures form a 4 (environment) x 7 (separation) grid with
    one Bob and one Mallory device, so per-capture differences are clustered. Two-way cluster-robust (CGM 2011, CR1)
    standard errors for the mean difference with t(G_min - 1) = t(3) quantiles, plus a wild cluster bootstrap by
    environment (Webb six-point weights, null imposed) and the environment-level sign pattern.
 B  external Arm A: the pre-registered T2 (leave-one-group-out conformal) detection and its realized FAR.
Output: res/analyses_v19.json (section keys A, B)"""
import sys, json, glob, itertools
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
sys.path.insert(0, '/home/claude/work')
W = '/home/claude/work'; SC = f'{W}/res/scores/HY'; EQ = f'{W}/res/security/eqfar'
OUT = {}
Z = np.load(f'{EQ}/dfm6c.npz'); CAPS = sorted({k.split('|')[0] for k in Z.files}, key=lambda c: (int(c.split('_')[0]), int(c.split('_')[1])))
Y = {c: Z[f'{c}|y'].astype(bool) for c in CAPS}
ENV = np.array([int(c.split('_')[0]) for c in CAPS]); SEP = np.array([int(c.split('_')[1]) for c in CAPS])


def auc(y, s):
    return float(roc_auc_score(y, s))


def seed_mean_auc(m):
    fs = sorted(glob.glob(f'{SC}/{m}_s[0-9].npz'))
    return np.array([np.mean([auc(Y[c], np.load(f)[f'short|{c}']) for f in fs]) for c in CAPS])


def ens_auc(m):
    fs = sorted(glob.glob(f'{SC}/{m}_s[0-9].npz'))
    return np.array([auc(Y[c], np.mean([np.load(f)[f'short|{c}'] for f in fs], 0)) for c in CAPS])


def pearson_auc():
    from dfv2 import dataset as DS, classical as C, data as D
    out = {}
    for s, d, _ in D.test_files():
        dd = DS.build_test_file(s, d, 'short', seed=0)[0]; out[f'{s}_{d}'] = auc(dd['y'] == 1, C.pearson(dd))
    return np.array([out[c] for c in CAPS])


def cr_var(u, g):
    """CR1 cluster-robust variance of the mean of u (regression on a constant) for cluster labels g."""
    N = len(u); G = len(np.unique(g))
    s = sum(u[g == k].sum() ** 2 for k in np.unique(g))
    return G / (G - 1) * s / N ** 2


def twoway(d):
    u = d - d.mean(); N = len(d)
    v_env, v_sep = cr_var(u, ENV), cr_var(u, SEP)
    v_cell = N / (N - 1) * (u ** 2).sum() / N ** 2
    v = v_env + v_sep - v_cell
    v = max(v, v_env, v_sep)                      # guard: never below either one-way variance
    df = min(len(np.unique(ENV)), len(np.unique(SEP))) - 1
    se = np.sqrt(v); t = d.mean() / se
    q = stats.t.ppf(0.975, df)
    return dict(mean=float(d.mean()), se=float(se), df=int(df), ci=[float(d.mean() - q * se), float(d.mean() + q * se)],
                p=float(2 * stats.t.sf(abs(t), df)), se_env=float(np.sqrt(v_env)), se_sep=float(np.sqrt(v_sep)))


WEBB = np.array([-np.sqrt(1.5), -1, -np.sqrt(.5), np.sqrt(.5), 1, np.sqrt(1.5)])


def wild_env(d):
    """Wild cluster bootstrap-t by environment, null imposed (H0: mean = 0), all 6^4 Webb weight vectors."""
    envs = np.unique(ENV); N = len(d)
    def tstat(x):
        u = x - x.mean(); return x.mean() / np.sqrt(cr_var(u, ENV))
    t0 = tstat(d); r = d - 0.0                    # restricted residuals under H0 (mean 0)
    ts = []
    for w in itertools.product(WEBB, repeat=len(envs)):
        wv = np.zeros(N)
        for e, we in zip(envs, w):
            wv[ENV == e] = we
        ts.append(tstat(r * wv))
    ts = np.array(ts)
    return float(np.mean(np.abs(ts) >= abs(t0)))


def summarize(d):
    env_means = {int(e): float(d[ENV == e].mean()) for e in np.unique(ENV)}
    return dict(**twoway(d), p_wild_env=wild_env(d), wins=int((d > 0).sum()), env_means=env_means,
                env_all_pos=bool(all(v > 0 for v in env_means.values())))


if __name__ == '__main__':
    A = {}
    dfc_adv = np.array([auc(Y[c], Z[f'{c}|adapt']) for c in CAPS])
    ens = {m: ens_auc(m) for m in ['npw_age', 'neuralpred', 'litenp', 'fcn', 'cnn']}
    ens['pearson'] = pearson_auc()
    A['dfmC_c2_vs_pub_clean'] = {m: summarize(dfc_adv - ens[m]) for m in ['pearson', 'npw_age', 'neuralpred', 'litenp', 'fcn', 'cnn']}
    sm = {m: seed_mean_auc(m) for m in ['dfm5', 'cnn', 'fcn', 'litenp', 'neuralpred', 'dfm6c', 'dfm2i']}
    A['dfm_vs_cnn_clean_seedmean'] = summarize(sm['dfm5'] - sm['cnn'])
    A['dfm_vs_pub_clean_seedmean'] = {m: summarize(sm['dfm5'] - sm[m]) for m in ['cnn', 'fcn', 'litenp', 'neuralpred']}
    # DeltaFiLM-C vs DeltaFiLM-I, clean, ensembles (Table 3 values .9855 vs .9834)
    A['dfmC_vs_dfmI_clean_ens'] = summarize(np.array([auc(Y[c], Z[f'{c}|clean']) for c in CAPS]) - ens_auc('dfm2i'))
    # FiLM role: certified floor F per capture, FiLM vs late and no state
    def floor_pc(name):
        z = np.load(f'{EQ}/{name}.npz'); r = []
        for c in CAPS:
            y = z[f'{c}|y'].astype(bool); sc, cl = z[f'{c}|sc'], z[f'{c}|clean']
            r.append(float(np.mean(sc[y][:, None] > cl[~y][None, :]) + 0.5 * np.mean(sc[y][:, None] == cl[~y][None, :])))
        return np.array(r)
    Fc = floor_pc('dfm6c')
    A['film_floor_vs_late'] = summarize(Fc - floor_pc('dfm6c_late'))
    A['film_floor_vs_nostate'] = summarize(Fc - floor_pc('dfm6c_nofilm'))
    OUT['A'] = A
    for k, v in A.items():
        if 'mean' in v:
            print(k, round(v['mean'], 4), [round(x, 4) for x in v['ci']], 'p', f"{v['p']:.2g}", 'wild', round(v['p_wild_env'], 4), v['wins'], v['env_all_pos'])
        else:
            for m, w in v.items():
                print(k, m, round(w['mean'], 4), [round(x, 4) for x in w['ci']], 'p', f"{w['p']:.2g}", 'wild', round(w['p_wild_env'], 4), w['wins'], w['env_all_pos'])
    # ---------------- B: pre-registered T2 thresholds (external, Arm A, P_mixed)
    rows = []
    for f in [f'{W}/res_ext/zenodo14212401/summary.csv', f'{W}/res_ext/zenodo14212401_bl14/summary.csv']:
        d = pd.read_csv(f); d = d[(d.arm == 'A') & (d.proto == 'mixed')]
        for _, r in d.iterrows():
            rows.append(dict(method=r['method'], pd_t2=r['pd_t2_0.01'], pd_c2_t2=r['pd_c2_t2_0.01'], far_t2=r['far_t2_0.01']))
    OUT['B'] = {r['method']: r for r in rows}
    for r in rows:
        print('T2', r['method'], round(100 * r['pd_t2'], 1), round(100 * r['pd_c2_t2'], 1), round(100 * r['far_t2'], 2))
    json.dump(OUT, open(f'{W}/res/analyses_v19.json', 'w'), indent=1, default=float)
