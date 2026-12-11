"""Signal-level emulation of the adaptive power attack (C2*-sig), v7. Evaluation of frozen models only.
Feature-level C2* (run_sec_v4/floor_v5) replaces the impostor's power readings and leaves its CSI untouched. Here a
power change acts on the received SIGNAL: if Mallory lowers its transmit power by D dB (D = physical change needed to
produce the chosen received-power change), RSSI and SNR drop by D and the channel estimate gets the corresponding extra
estimation noise, CN(0, s2 * (10^(D/10) - 1)) per subcarrier with s2 = mean|h|^2 * 10^(-SNR/10) (AGC keeps the CSI
scale), followed by the ESP32's integer I/Q quantization; raising the power cannot remove noise that is already in the
recording, so the estimate is then left unchanged. The amplitude x_j is recomputed from the noisy estimate, so the
attack also reaches power-blind detectors and the CSI term of certified detectors. Candidates: the same 64 legitimate
evidence vectors and 19-point grid as C2*; one noise draw per (pair, candidate).
PHYSICAL variant ('phys'): a transmitter cannot choose the receiver's noise realization. The attacker therefore picks the
candidate that minimizes its EXPECTED score (mean over R=4 noise draws, with full knowledge of the detector and of its own
recorded channel), and the probe is then scored on an independent fresh noise draw at that power. The default variant,
where the attacker keeps the best of 83 noise draws, is an unphysical stress test (noise-selection oracle).
Noise-sensitivity diagnostic ('phys'): certified floor when every impostor lowers its power by a fixed D dB.
Usage: python sigattack_v7.py compute m1,m2,... | phys m1,... | report m1,... | report_phys m1,..."""
import sys, os, json
import numpy as np, torch
sys.path.insert(0, '/home/claude/work')
import run_sec_v4 as R
from dfv2 import dataset as DS, data as D, train as T, attacks as A, features as F, metrics as Mx
torch.set_num_threads(int(os.environ.get("NTH", "2")))
OUT = '/home/claude/work/res/security/sigattack'
os.makedirs(OUT, exist_ok=True)
ALPHAS = [0.005, 0.01, 0.02, 0.05, 0.1]


def noisy_amp(h, snr_db, delta_db, rng):
    """h: (n,51) complex recorded CSI of the impostor probe; delta_db: (n,) received-power change (negative = lower)."""
    out = h.copy()
    low = delta_db < 0
    if low.any():
        p = (np.abs(h[low]) ** 2).mean(1, keepdims=True)
        s2 = p * 10 ** (-snr_db[low, None] / 10.0) * (10 ** (-delta_db[low, None] / 10.0) - 1.0)
        n = rng.normal(size=(low.sum(), h.shape[1], 2)) * np.sqrt(s2[..., None] / 2.0)
        z = h[low] + n[..., 0] + 1j * n[..., 1]
        out[low] = np.clip(np.round(z.real), -128, 127) + 1j * np.clip(np.round(z.imag), -128, 127)
    return F.minmax(np.abs(out))


def attack_rows(d, v, rng):
    att = np.where(d['y'] == 1)[0]
    cand = R.candidates(d, rng)                        # (nc,3): [dSNR/10, dr/3, |dr|/3]
    nc = len(cand)
    big = {k: np.repeat(val[att], nc, 0) for k, val in d.items()}
    cc = np.tile(cand, (len(att), 1))
    big['ctx'][:, 2] = big['ctx'][:, 1] + cc[:, 0]
    big['ctx'][:, 3] = cc[:, 1]
    big['ctx'][:, 4] = cc[:, 2]
    # physical received-power change needed: target dr* minus the impostor's natural dr
    nat_dr = np.repeat(d['ctx'][att, 3] * 3.0, nc)
    delta = cc[:, 1] * 3.0 - nat_dr
    p = np.repeat(d['prb'][att], nc)
    big['xp'] = noisy_amp(v.cap.csi[p], v.snr[p].astype(np.float64), delta, rng)
    return att, nc, big, delta, p


def compute(name):
    blind = name in R.POWER_BLIND
    obj = R.Neural(name)
    cert = hasattr(obj.models[0][0], 'parts')
    store = {}
    for s, dc, _ in D.test_files():
        d, v = DS.build_test_file(s, dc, 'short', seed=0)
        rng = np.random.default_rng(7000 + 1000 * s + dc)
        clean = obj.score(d, v)
        att, nc, big, _, _ = attack_rows(d, v, rng)
        if blind:   # context is ignored: only the noisy CSI matters; the attacker still picks the best power level
            pass
        sig = clean.copy()
        sb = obj.score(big, v).reshape(len(att), nc)
        sig[att] = sb.min(1)
        store[f'{s}_{dc}|y'] = d['y']; store[f'{s}_{dc}|clean'] = clean; store[f'{s}_{dc}|sig'] = sig
        if cert:
            sc_clean = np.mean([T.cert_parts(m, d, c)[0] for m, c in obj.models], 0)
            k = sb.argmin(1)
            pick = np.arange(len(att)) * nc + k
            sub = {kk: vv[pick] for kk, vv in big.items()}
            sc_att = np.mean([T.cert_parts(m, sub, c)[0] for m, c in obj.models], 0)
            store[f'{s}_{dc}|sc'] = sc_clean; store[f'{s}_{dc}|sc_att'] = sc_att
        print(name, s, dc, flush=True)
    np.savez_compressed(f'{OUT}/{name}.npz', **store)


def report(names):
    res = {}
    for n in names:
        z = np.load(f'{OUT}/{n}.npz'); files = sorted({k.split('|')[0] for k in z.files})
        cat = lambda key: np.concatenate([z[f'{f}|{key}'] for f in files])
        y, clean, sig = cat('y'), cat('clean'), cat('sig')
        r = dict(auc_clean=float(np.mean([Mx.auc(z[f'{f}|y'], z[f'{f}|clean']) for f in files])),
                 auc_sig=float(np.mean([Mx.auc(z[f'{f}|y'], z[f'{f}|sig']) for f in files])), clean=[], sig=[])
        L = clean[y == 0]
        for a in ALPHAS:
            t = np.quantile(L, 1 - a)
            r['clean'].append(float((clean[y == 1] > t).mean())); r['sig'].append(float((sig[y == 1] > t).mean()))
        if f'{files[0]}|sc' in z.files:
            sc = cat('sc'); sca = cat('sc_att'); r['floor'] = []
            for a in ALPHAS:
                t = np.quantile(L, 1 - a); r['floor'].append(float((sc[y == 1] > t).mean()))
            r['frac_sc_lowered'] = float((sca < sc[y == 1] - 1e-6).mean())
            r['mean_sc_change'] = float((sca - sc[y == 1]).mean())
            r['viol_vs_floor'] = [float(a - b) for a, b in zip(r['sig'], r['floor'])]
        res[n] = r
        print(n, {k: (np.round(v, 4).tolist() if isinstance(v, list) else round(v, 4)) for k, v in r.items()})
    json.dump(dict(alphas=ALPHAS, res=res), open(f'{OUT}/report.json', 'w'), indent=1)


def compute_phys(name, NR=4, D_FIX=(-3.0, -6.0, -9.0, -12.0)):
    obj = R.Neural(name)
    cert = hasattr(obj.models[0][0], 'parts')
    store = {}
    for s, dc, _ in D.test_files():
        d, v = DS.build_test_file(s, dc, 'short', seed=0)
        rng = np.random.default_rng(9000 + 1000 * s + dc)
        clean = obj.score(d, v)
        att, nc, big, delta, p = attack_rows(d, v, rng)            # noise draw 1 of R
        snr = v.snr[p].astype(np.float64)
        acc = obj.score(big, v)
        for _ in range(NR - 1):
            big['xp'] = noisy_amp(v.cap.csi[p], snr, delta, rng); acc = acc + obj.score(big, v)
        k = (acc / NR).reshape(len(att), nc).argmin(1)
        pick = np.arange(len(att)) * nc + k
        sub = {kk: vv[pick] for kk, vv in big.items()}
        sub['xp'] = noisy_amp(v.cap.csi[p[pick]], snr[pick], delta[pick], rng)   # fresh, independent draw
        phys = clean.copy(); phys[att] = obj.score(sub, v)
        store[f'{s}_{dc}|y'] = d['y']; store[f'{s}_{dc}|clean'] = clean; store[f'{s}_{dc}|phys'] = phys
        store[f'{s}_{dc}|delta'] = delta[pick]
        if cert:
            store[f'{s}_{dc}|sc'] = np.mean([T.cert_parts(m, d, c)[0] for m, c in obj.models], 0)
            store[f'{s}_{dc}|sc_phys'] = np.mean([T.cert_parts(m, sub, c)[0] for m, c in obj.models], 0)
            imp = {kk: vv[att] for kk, vv in d.items()}
            for D_ in D_FIX:
                imp['xp'] = noisy_amp(v.cap.csi[d['prb'][att]], v.snr[d['prb'][att]].astype(np.float64),
                                      np.full(len(att), D_), rng)
                store[f'{s}_{dc}|scD{int(-D_)}'] = np.mean([T.cert_parts(m, imp, c)[0] for m, c in obj.models], 0)
        print('phys', name, s, dc, flush=True)
    np.savez_compressed(f'{OUT}/{name}_phys.npz', **store)


def report_phys(names):
    res = {}
    for n in names:
        z = np.load(f'{OUT}/{n}_phys.npz'); files = sorted({k.split('|')[0] for k in z.files})
        cat = lambda key: np.concatenate([z[f'{f}|{key}'] for f in files])
        y, clean, ph = cat('y'), cat('clean'), cat('phys')
        r = dict(auc_clean=float(np.mean([Mx.auc(z[f'{f}|y'], z[f'{f}|clean']) for f in files])),
                 auc_phys=float(np.mean([Mx.auc(z[f'{f}|y'], z[f'{f}|phys']) for f in files])), clean=[], phys=[],
                 delta_mean=float(cat('delta').mean()), delta_frac_neg=float((cat('delta') < 0).mean()))
        L = clean[y == 0]; thr = [np.quantile(L, 1 - a) for a in ALPHAS]
        r['clean'] = [float((clean[y == 1] > t).mean()) for t in thr]; r['phys'] = [float((ph[y == 1] > t).mean()) for t in thr]
        if f'{files[0]}|sc' in z.files:
            sc = cat('sc')[y == 1]; sp = cat('sc_phys')
            r['floor'] = [float((sc > t).mean()) for t in thr]
            r['floor_under_attack'] = [float((sp > t).mean()) for t in thr]
            r['viol_vs_floor'] = [a - b for a, b in zip(r['phys'], r['floor'])]
            for D_ in (3, 6, 9, 12):
                sD = cat(f'scD{D_}'); r[f'floor_D{D_}'] = [float((sD > t).mean()) for t in thr]
                r[f'mean_sc_change_D{D_}'] = float((sD - sc).mean())
        res[n] = r
        print(n, {k: (np.round(v, 4).tolist() if isinstance(v, list) else round(v, 4)) for k, v in r.items()})
    json.dump(dict(alphas=ALPHAS, res=res), open(f'{OUT}/report_phys.json', 'w'), indent=1)


if __name__ == '__main__':
    if sys.argv[1] == 'phys':
        for n in sys.argv[2].split(','):
            if not os.path.isfile(f'{OUT}/{n}_phys.npz'):
                compute_phys(n)
        sys.exit()
    if sys.argv[1] == 'report_phys':
        report_phys(sys.argv[2].split(',')); sys.exit()
    if sys.argv[1] == 'compute':
        for n in sys.argv[2].split(','):
            if not os.path.isfile(f'{OUT}/{n}.npz'):
                compute(n)
    else:
        report(sys.argv[2].split(','))
