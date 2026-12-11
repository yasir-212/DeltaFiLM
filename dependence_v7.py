"""v7: dependence-robust finite-sample certificate for DeltaFiLM-C (evaluation only).
(i) Autocorrelation of the certified-detection indicator B = 1[s^C_I > tau] along each capture's impostor frames
(ordered by probe time) -> dependence range m (smallest lag after which |acf| < 0.05 for all larger lags up to 20).
(ii) Janson's (2004) Hoeffding bound for sums of partly dependent variables: eps = sqrt(chi* ln(1/eta) / (2M)),
with chi* <= Delta+1 for the dependency graph that links pairs whose probes lie within m impostor frames of each
other in the same capture (Delta = maximum degree, computed exactly).
(iii) Capture-level cluster bootstrap (captures independent; arbitrary dependence within a capture)."""
import sys, json
import numpy as np
sys.path.insert(0, '/home/claude/work')
from dfv2 import dataset as DS, data as D
EQ = '/home/claude/work/res/security/eqfar'
z = np.load(f'{EQ}/dfm6c.npz')
files = sorted({k.split('|')[0] for k in z.files})
y = np.concatenate([z[f'{f}|y'] for f in files]); S = np.concatenate([z[f'{f}|clean'] for f in files])
ETA = 0.05
out = {}
packs = {}
for s, dc, _ in D.test_files():
    d, v = DS.build_test_file(s, dc, 'short', seed=0)
    packs[f'{s}_{dc}'] = d['prb']
import os
LOCO = os.environ.get('LOCO', '0') == '1'
from eqfar_loco_v8 import conformal_thr
for a in [0.005, 0.01, 0.02, 0.05, 0.1]:
    tau = np.quantile(S[y == 0], 1 - a)
    tau_f = {f: (conformal_thr(np.concatenate([z[f'{g}|clean'][z[f'{g}|y'] == 0] for g in files if g != f]), a) if LOCO else tau) for f in files}
    acfs, B_all, groups, deg_max = [], [], [], 0
    for gi, f in enumerate(files):
        yy = z[f'{f}|y']; sc = z[f'{f}|sc']; prb = packs[f][yy == 1]
        b = (sc[yy == 1] > tau_f[f]).astype(float)
        uniq, inv = np.unique(prb, return_inverse=True)          # impostor frames (sorted by time index)
        bf = np.array([b[inv == u].mean() for u in range(len(uniq))])
        B_all.append(b); groups.append(np.full(len(b), gi))
        x = bf - bf.mean()
        den = (x * x).sum()
        acfs.append([float((x[:-l] * x[l:]).sum() / den) if den > 0 and len(x) > l else 0.0 for l in range(1, 21)])
    acf = np.nanmean(np.array(acfs), 0)
    m = next((l for l in range(1, 21) if np.all(np.abs(acf[l - 1:]) < 0.05)), 20)
    # exact maximum degree of the dependency graph: pairs whose probes are within m impostor frames
    for f in files:
        yy = z[f'{f}|y']; prb = packs[f][yy == 1]
        uniq, inv, cnt = np.unique(prb, return_inverse=True, return_counts=True)
        csum = np.concatenate([[0], np.cumsum(cnt)])
        for u in range(len(uniq)):
            lo, hi = max(0, u - m), min(len(uniq), u + m + 1)
            deg_max = max(deg_max, int(csum[hi] - csum[lo] - 1))
    B = np.concatenate(B_all); G = np.concatenate(groups); M = len(B)
    p = float(B.mean())
    eps_iid = np.sqrt(np.log(1 / ETA) / (2 * M))
    eps_jan = np.sqrt((deg_max + 1) * np.log(1 / ETA) / (2 * M))
    rng = np.random.default_rng(0); bs = []
    for _ in range(4000):
        pick = rng.integers(0, len(files), len(files))
        bs.append(np.concatenate([B[G == g] for g in pick]).mean())
    out[str(a)] = dict(floor=p, M=M, acf=[round(x, 4) for x in acf], m=m, deg_max=deg_max,
                       lcb_iid=p - eps_iid, lcb_janson=p - eps_jan, lcb_cluster_boot=float(np.quantile(bs, ETA)))
    print(a, {k: v for k, v in out[str(a)].items() if k != 'acf'}, 'acf[:6]', out[str(a)]['acf'][:6], flush=True)
json.dump(out, open(f'{EQ}/dependence_v8_loco.json' if LOCO else f'{EQ}/dependence_v7.json', 'w'), indent=1)
