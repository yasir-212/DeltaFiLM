"""v20 (exploratory, added after the v19 test results): certified station-level alerting (Theorem 3(ii)).
Anchored maintenance on the 28 real test streams, same streams, protection masks, causal thresholds, fade gate and k_b
as report_v10 (anchored, q in {1, 0.75, 0.5, 0.25}; seed-0 model, the model the AP replay uses).
For every decided impostor frame j with protected reference i(j) we compute, by interval bound propagation, a sound
lower bound LB_j of min_{a in [5, A_op]} s^C(x_j, a, SNR_i(j)) (ages below 5 ms are clipped to 5 by the model, so this
covers every age the AP decides on). By phi >= 0, S_j >= LB_j for any forged power reading, so B_j = 1[LB_j > tau_j]
is a rejection no power forgery and no timing within the envelope can undo (Theorem 3(i)). The station's own frames
keep their observed decisions (attacker-independent under anchored maintenance). The gated block alert is monotone,
so by Theorem 3(ii) it fires under every such attack no later than on the B-sequence: the certified alert delay below
is an upper bound on the delay under any C2*+C3 attack, for the recorded frame sequence.
'ota' variant (Monte Carlo, not a certificate): each impostor frame additionally takes the worst over-the-air power
step D in {0..-15} dB (noise model of sigattack_v7, one draw per step; the minimum over steps is chosen after the noise
is drawn, which no real transmitter can do), together with the worst age.
Usage: NTH=1 python cert_alert_v20.py dfm6c[,dfm7c_cap]  -> res/security/cert_alert_v20.json"""
import sys, os, json, time
import numpy as np, torch
sys.path.insert(0, '/home/claude/work')
torch.set_num_threads(int(os.environ.get('NTH', '1')))
import stream_v7 as V7
import stream_v10 as V
from dfv2.train import rel_tensor
from dfv2 import features as F
from noisefloor_v8 import pre_film, DGRID
from sigattack_v7 import noisy_amp
from cert_ibp_v9 import weights, ibp_lower, point
OUTF = '/home/claude/work/res/security/cert_alert_v20.json'
KB = {1.0: 1, 0.75: 4, 0.5: 5, 0.25: 7}          # anchored k_b fixed on validation (report_v10.json)
A_OP, W = V.A_OP, float(os.environ.get('CELL', '0.25'))


def cells():
    e = np.arange(5.0, A_OP + 1e-9, W)
    return (torch.tensor(np.log(e[:-1]), dtype=torch.float32), torch.tensor(np.log(e[1:]), dtype=torch.float32))


@torch.no_grad()
def lower_bound(m, P, xr, xp, snr10, lo, hi):
    rel = rel_tensor(torch.from_numpy(xr.astype(np.float32)), torch.from_numpy(xp.astype(np.float32)))
    fe = pre_film(m.csi, rel)
    return ibp_lower(P, fe, torch.from_numpy(snr10.astype(np.float32)), lo, hi).min(1).values.numpy()


def stream_stats(x, kb, onset_t):
    al = V.alert(x, kb)[0]; m = x['mal'].astype(bool)
    d = float(x['t'][np.argmax(al)] - onset_t) / 1e3 if al.any() else float('nan')
    return bool(al.any()), d, float(al[m].mean()) if m.any() else 0.0


def run(name):
    sc = V7.load(name); m = sc.model; P = weights(m); lo, hi = cells()
    res = {q: {k: [] for k in ('alert_obs', 'alert_cert', 'alert_ota', 'd_obs', 'd_cert', 'd_ota', 'cov_cert', 'cov_ota',
                               'rej_obs', 'rej_cert', 'rej_ota', 'dec')} for q in KB}
    chk = []
    for tag, v in V7.streams('test'):
        if os.environ.get('ONLY') and tag not in os.environ['ONLY'].split(','):
            continue
        t0 = time.time(); seed = 1000 * int(tag.split('_')[0]) + int(tag.split('_')[1])
        La = V.LagScores(v, sc, attack=True, rng=np.random.default_rng(11))
        rng = np.random.default_rng(seed + 2020)
        for q in KB:
            prot = V.protect_mask(v, q, seed)
            x = V.replay(v.t_ms, v.cap.is_mal, prot, La.get, 'anchored', attack=True)
            if x is None:
                continue
            n = len(v.t_ms); off = n - len(x['t'])                     # replay output starts after the warm-up
            idx = np.arange(off, n); pidx = np.where(prot)[0]
            ref = pidx[np.searchsorted(pidx, idx, side='left') - 1]   # latest protected frame before j (anchored)
            mal, dec = x['mal'].astype(bool), x['dec'].astype(bool)
            sel = np.where(mal & dec)[0]
            j, r = idx[sel], ref[sel]
            assert np.all(v.t_ms[j] - v.t_ms[r] <= A_OP + 1e-6)
            snr10 = (v.snr[r] / 10.0)
            lb = lower_bound(m, P, v.amp[r], v.amp[j], snr10, lo, hi)
            # soundness check: exact s^C at the recorded age never falls below the bound
            rel = rel_tensor(torch.from_numpy(v.amp[r].astype(np.float32)), torch.from_numpy(v.amp[j].astype(np.float32)))
            la = torch.from_numpy(np.log(np.clip(v.t_ms[j] - v.t_ms[r], 5, 100)).astype(np.float32))
            ex = point(P, pre_film(m.csi, rel), torch.from_numpy(snr10.astype(np.float32)), la).numpy()
            if len(ex):
                chk.append(float((ex - lb).min()))
            lb_ota = lb.copy()
            h, snr = v.cap.csi[j], v.snr[j].astype(np.float64)
            for Dv in DGRID[1:]:
                lb_ota = np.minimum(lb_ota, lower_bound(m, P, v.amp[r], noisy_amp(h, snr, np.full(len(j), Dv), rng), snr10, lo, hi))
            tau = x['tau'][sel]
            onset = x['t'][np.argmax(mal)]
            xc = dict(x); xc['rej'] = x['rej'].copy(); xc['rej'][sel] = lb > tau
            xo = dict(x); xo['rej'] = x['rej'].copy(); xo['rej'][sel] = lb_ota > tau
            R = res[q]; nm = mal.sum()
            for key, xx in (('obs', x), ('cert', xc), ('ota', xo)):
                a, dl, cov = stream_stats(xx, KB[q], onset)
                R['alert_' + key].append(a); R['d_' + key].append(dl)
                if key != 'obs':
                    R['cov_' + key].append(cov)
                R['rej_' + key].append(float((xx['rej'] & mal).sum() / nm))
            R['dec'].append(float(len(sel) / nm))
        print(name, tag, f'{time.time() - t0:.0f}s', {q: (res[q]['alert_cert'][-1], round(res[q]['d_cert'][-1], 2),
              res[q]['alert_ota'][-1], round(res[q]['d_ota'][-1], 2)) for q in KB if res[q]['alert_cert']}, flush=True)
    out = {'soundness_min_gap': float(min(chk)), 'A_op': A_OP, 'cell_ms': W, 'kb': {str(q): k for q, k in KB.items()}}
    for q, R in res.items():
        o = {}
        for key in ('obs', 'cert', 'ota'):
            d = np.array(R['d_' + key]); ok = np.isfinite(d)
            o[key] = dict(alerted=int(np.sum(R['alert_' + key])), n=len(d), delay_med=float(np.median(d[ok])) if ok.any() else None,
                          delay_max=float(np.max(d[ok])) if ok.any() else None, rej_all=float(np.mean(R['rej_' + key])))
            if key != 'obs':
                o[key]['cover'] = float(np.mean(R['cov_' + key]))
        o['decided'] = float(np.mean(R['dec']))
        out[str(q)] = o
        print(name, q, o, flush=True)
    return out


if __name__ == '__main__':
    if os.environ.get('ONLY'):
        OUTF = OUTF.replace('.json', '_test.json')
    allr = json.load(open(OUTF)) if os.path.isfile(OUTF) else {}
    for nm in sys.argv[1].split(','):
        allr[nm] = run(nm); json.dump(allr, open(OUTF, 'w'), indent=1)
