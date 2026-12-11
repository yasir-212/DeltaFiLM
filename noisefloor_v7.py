"""v7: Monte-Carlo estimate of the noise-aware certified floor (Corollary cor:noise) on the 28 test captures (P_short,
five-seed ensembles): for every impostor pair and every power reduction D in {0,-1,...,-15} dB, R=8 independent receiver
noise draws (same emulation as sigattack_v7.noisy_amp: CN noise of the extra variance, int8 I/Q quantization), and
F_nu(tau) = mean over pairs of min_D (fraction of draws with s^C > tau). Thresholds from clean legitimate test scores.
The minimum of finite-sample estimates is biased low, i.e. conservative. Power increases cannot be emulated on recorded
frames (the recorded estimate is kept), so D > 0 is represented by D = 0. Output res/security/sigattack/noisefloor.json"""
import sys, os, json
import numpy as np, torch
sys.path.insert(0, '/home/claude/work')
torch.set_num_threads(int(os.environ.get('NTH', '2')))
import run_sec_v4 as R
from sigattack_v7 import noisy_amp, ALPHAS, OUT
from dfv2 import dataset as DS, data as D, train as T
DS_ = np.arange(0, -16, -1.0)
NR = int(os.environ.get('NR', '8'))


def compute(name):
    obj = R.Neural(name)
    z = np.load(f'/home/claude/work/res/security/eqfar/{name}.npz')
    files = sorted({k.split('|')[0] for k in z.files})
    y = np.concatenate([z[f'{f}|y'] for f in files]); S = np.concatenate([z[f'{f}|clean'] for f in files])
    thr = np.array([np.quantile(S[y == 0], 1 - a) for a in ALPHAS])
    mins, base, curve = [], [], np.zeros((len(DS_), len(ALPHAS)))
    nimp = 0
    for s, dc, _ in D.test_files():
        d, v = DS.build_test_file(s, dc, 'short', seed=0)
        rng = np.random.default_rng(31000 + 1000 * s + dc)
        att = np.where(d['y'] == 1)[0]; n = len(att)
        imp = {k: val[att] for k, val in d.items()}
        p = d['prb'][att]; h = v.cap.csi[p]; snr = v.snr[p].astype(np.float64)
        P = np.zeros((len(DS_), n, len(ALPHAS)))
        for i, Dv in enumerate(DS_):
            reps = 1 if Dv == 0 else NR
            acc = np.zeros((n, len(ALPHAS)))
            for _ in range(reps):
                imp['xp'] = noisy_amp(h, snr, np.full(n, Dv), rng) if Dv < 0 else d['xp'][att]
                sc = np.mean([T.cert_parts(m, imp, c)[0] for m, c in obj.models], 0)
                acc += (sc[:, None] > thr[None, :])
            P[i] = acc / reps
        mins.append(P.min(0)); base.append(P[0]); curve += P.sum(1); nimp += n
        print(name, s, dc, flush=True)
    mins = np.concatenate(mins); base = np.concatenate(base)
    return dict(alphas=ALPHAS, floor=base.mean(0).tolist(), noise_floor=mins.mean(0).tolist(),
                floor_vs_D={str(int(Dv)): (curve[i] / nimp).tolist() for i, Dv in enumerate(DS_)}, n_imp=int(nimp), R=NR)


if __name__ == '__main__':
    f = f'{OUT}/noisefloor.json' if NR == 8 else f'{OUT}/noisefloor_R{NR}.json'
    res = json.load(open(f)) if os.path.isfile(f) else {}
    for n in sys.argv[1].split(','):
        if n not in res:
            res[n] = compute(n); json.dump(res, open(f, 'w'), indent=1)
            print(n, {k: (np.round(v, 4).tolist() if isinstance(v, list) else v) for k, v in res[n].items() if k != 'floor_vs_D'})
