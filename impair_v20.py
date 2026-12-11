"""v20: live-transmitter and live-receiver impairments emulated on the recorded test CSI (Pshort, 28 captures).

Every frame of a capture is re-received through a randomized live front end before pairs are scored:
  - attacker transmitter distortion: Mallory's frames get in-band PA distortion noise at error-vector magnitude EVM
    (relative to the frame's mean channel power);
  - extra channel-estimation error: every frame's SNR is lowered by U(0, EST) dB (complex Gaussian noise);
  - co-channel interference: with probability P_INT a frame gets a noise burst on 6 adjacent subcarriers with
    interference-to-noise ratio U(0, INR) dB;
  - automatic gain control: every frame is scaled by a random gain of U(-G, G) dB and re-quantized to the ESP32's
    8-bit I/Q grid with clipping at +-127, so high gains saturate strong subcarriers.
The reported SNR and RSSI are left unchanged (measured before the AGC). Power-using detectors are then attacked with
C2* exactly as in run_sec_v4 (ensemble-level adaptive minimum). Thresholds: LOCO conformal quantiles of the impaired
clean legitimate scores of the other 27 captures (the AP calibrates in its own environment).
Output: res/security/impair_v20.json
Usage: python impair_v20.py <cond> <m1,m2,...>"""
import sys, os, json
import numpy as np, torch
sys.path.insert(0, '/home/claude/work')
torch.set_num_threads(int(os.environ.get('NTH', '2')))
import run_sec_v4 as R
from dfv2 import dataset as DS, data as D, metrics as Mx, attacks as A, features as FE
from eqfar_loco_v8 import conformal_thr

CONDS = {'live': dict(G=6.0, EST=3.0, P_INT=0.10, INR=10.0, EVM=-25.0),
         'severe': dict(G=10.0, EST=6.0, P_INT=0.25, INR=20.0, EVM=-20.0)}
OUT = '/home/claude/work/res/security/impair_v20.json'


def impaired_amp(v, cfg, rng):
    c = v.cap.csi.astype(np.complex128).copy(); N = len(c)
    cn = lambda shape: (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2.0)
    p = (np.abs(c) ** 2).mean(1); n0 = p * 10 ** (-v.snr.astype(np.float64) / 10.0)
    mal = v.cap.is_mal.astype(bool)
    c[mal] += np.sqrt(p[mal] * 10 ** (cfg['EVM'] / 10.0))[:, None] * cn((mal.sum(), 51))
    Dd = rng.uniform(0, cfg['EST'], N)
    c += np.sqrt(n0 * (10 ** (Dd / 10.0) - 1.0))[:, None] * cn((N, 51))
    hit = np.where(rng.random(N) < cfg['P_INT'])[0]
    for i in hit:
        k0 = rng.integers(0, 46); inr = rng.uniform(0, cfg['INR'])
        c[i, k0:k0 + 6] += np.sqrt(n0[i] * 10 ** (inr / 10.0)) * cn(6)
    g = 10 ** (rng.uniform(-cfg['G'], cfg['G'], N) / 20.0)
    c = c * g[:, None]
    c = np.clip(np.round(c.real), -127, 127) + 1j * np.clip(np.round(c.imag), -127, 127)
    return FE.minmax(np.abs(c))


def run(cond, names):
    cfg = CONDS[cond]
    packs = {}
    for s, dc, _ in D.test_files():
        d, v = DS.build_test_file(s, dc, 'short', seed=0)
        amp = impaired_amp(v, cfg, np.random.default_rng(90000 + 1000 * s + dc))
        d = dict(d); d['xr'] = amp[d['ref']]; d['xp'] = amp[d['prb']]
        packs[f'{s}_{dc}'] = (d, v)
    allr = json.load(open(OUT)) if os.path.isfile(OUT) else {}
    for name in names:
        key = f'{cond}|{name}'
        if key in allr:
            continue
        obj = R.Pearson() if name == 'pearson' else R.Neural(name)
        sc = {}
        for f, (d, v) in packs.items():
            s_, dc_ = map(int, f.split('_'))
            rng = np.random.default_rng(1000 * s_ + dc_)
            A.forge_context(dict(d), rng)
            clean = obj.score(d, v)
            adapt = clean if (name in R.POWER_BLIND or name == 'pearson' or name.startswith(('cnn', 'fcn', 'litenp'))) \
                else R.adaptive(obj, d, v, rng)
            sc[f] = (d['y'], clean, adapt)
        files = sorted(sc)
        auc_c = float(np.mean([Mx.auc(sc[f][0], sc[f][1]) for f in files]))
        auc_a = float(np.mean([Mx.auc(sc[f][0], sc[f][2]) for f in files]))
        det = {'pd_clean': [0, 0], 'pd_adv': [0, 0], 'far': [0, 0]}
        for f in files:
            L = np.concatenate([sc[g][1][sc[g][0] == 0] for g in files if g != f])
            t = conformal_thr(L, 0.01); y = sc[f][0]
            det['pd_clean'][0] += int((sc[f][1][y == 1] > t).sum()); det['pd_clean'][1] += int((y == 1).sum())
            det['pd_adv'][0] += int((sc[f][2][y == 1] > t).sum()); det['pd_adv'][1] += int((y == 1).sum())
            det['far'][0] += int((sc[f][1][y == 0] > t).sum()); det['far'][1] += int((y == 0).sum())
        allr[key] = dict(auc_clean=auc_c, auc_adv=auc_a, **{k: v[0] / v[1] for k, v in det.items()})
        print(key, {k: round(v, 4) for k, v in allr[key].items()}, flush=True)
        json.dump(allr, open(OUT, 'w'), indent=1)


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2].split(','))
