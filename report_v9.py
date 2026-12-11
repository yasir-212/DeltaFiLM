"""v9 operational report from res/security/stream_v9/{val,test}_{name}_{loss}.npz.
k_b rule (fixed before the test replays): smallest k with P(Bin(10, max(q_val, q_nom)) >= k) <= 1e-4 and no alert onset
on the impostor-free validation streams, where q_val is the validation gated block-flag rate and
q_nom = 1 - (1 - alpha)^(10 (1 - q)) the flag rate implied by the per-frame target for the station's unprotected frames.
Usage: python report_v9.py m1,m2,..  -> res/security/stream_v9/report_v9.json"""
import sys, json
import numpy as np
from scipy.stats import binom, chi2
sys.path.insert(0, '/home/claude/work')
import stream_v9 as V
OUT = '/home/claude/work/res/security/stream_v9'
KEYS = ('t', 'mal', 'prot', 'dec', 'rej', 'fb', 'fade', 'cap', 'score', 'age')


def load(kind, name, loss='none'):
    z = np.load(f'{OUT}/{kind}_{name}_{loss}.npz'); runs = {}
    for k in z.files:
        tag, mode, q, r, key = k.split('|')
        runs.setdefault((mode, float(q), r), {}).setdefault(tag, {})[key] = z[k]
    for v in runs.values():
        for x in v.values():
            x['dur_s'] = float(x.pop('dur')[0])
    return runs


def garwood(k, T):
    lo = 0.0 if k == 0 else chi2.ppf(0.025, 2 * k) / 2
    return lo / T, chi2.ppf(0.975, 2 * k + 2) / 2 / T


def choose_kb(val_runs, mode, q, alpha=0.01):
    X = val_runs.get((mode, q, 'h0'), {})
    rates = [V.alert(x, 10)[1] for x in X.values()]
    q_val = float(np.mean(rates)) if rates else 0.0
    q_nom = 1 - (1 - alpha) ** (10 * (1 - q))
    p = max(q_val, q_nom)
    for k in range(1, 11):
        if binom.sf(k - 1, 10, p) <= 1e-4 and all(V.onsets(V.alert(x, k)[0]) == 0 for x in X.values()):
            return k, q_val, q_nom
    return 10, q_val, q_nom


def h0_stats(X, kb):
    far, fmax, fb, on, on_plain, H, ndec = [], 0.0, [], 0, 0, 0.0, 0
    for x in X.values():
        d = x['dec'] & ~x['mal']
        if d.sum():
            far.append(x['rej'][d].mean()); fmax = max(fmax, x['rej'][d].mean())
        u = ~x['prot'] & ~x['mal']
        if u.sum():
            fb.append(x['fb'][u].mean())
        on += V.onsets(V.alert(x, kb)[0]); on_plain += V.onsets(V.alert(x, kb, gated=False)[0])
        H += x['dur_s'] / 3600; ndec += int(d.sum())
    return dict(frame_far=float(np.mean(far)) if far else float('nan'), frame_far_max=float(fmax),
                fallback=float(np.mean(fb)) if fb else float('nan'), false_alerts=int(on), false_alerts_plain=int(on_plain),
                hours=H, per_hour=on / H if H else float('nan'), ci=garwood(on, H) if H else None, legit_decisions=ndec)


def h1_stats(X, kb):
    pd, fbm, capd, dl, cover, alerted = [], [], [], [], [], 0
    for x in X.values():
        m = x['mal'].astype(bool); dm = m & x['dec']
        if dm.sum():
            pd.append(x['rej'][dm].mean())
        if m.sum():
            fbm.append(x['fb'][m].mean())
        dd = x['dec'].astype(bool)
        capd.append(x['cap'][dd].mean() if dd.sum() else 0.0)
        al = V.alert(x, kb)[0]
        if al.any():
            alerted += 1; dl.append(float(x['t'][np.argmax(al)] - x['t'][np.argmax(m)]) / 1e3)
        cover.append(al[m].mean() if m.sum() else 0.0)
    return dict(frame_pd=float(np.mean(pd)), impostor_fallback=float(np.mean(fbm)), captured=float(np.mean(capd)),
                alerted=alerted, n_streams=len(X), delay_med=float(np.median(dl)) if dl else float('nan'),
                delay_max=float(np.max(dl)) if dl else float('nan'), cover=float(np.mean(cover)))


def report(name, loss='none'):
    val = load('val', name); test = load('test', name, loss); out = {}
    for (mode, q, r) in sorted({(k[0], k[1], 'x') for k in test}):
        kb, q_val, q_nom = choose_kb(val, mode, q)
        o = dict(kb=kb, q_val=q_val, q_nom=q_nom, h0=h0_stats(test[(mode, q, 'h0')], kb), h1=h1_stats(test[(mode, q, 'h1')], kb))
        o['h1att'] = h1_stats(test[(mode, q, 'h1att')], kb) if (mode, q, 'h1att') in test else dict(o['h1'], invariant=True)
        out[f'{mode}|{q}'] = o
        h0, ha = o['h0'], o['h1att']
        print(f"{name:9s} {loss:5s} {mode:8s} q={q:<4} kb {kb} | FAR {100*h0['frame_far']:.2f} (max {100*h0['frame_far_max']:.2f}) fb {100*h0['fallback']:.1f} "
              f"FA {h0['false_alerts']} (plain {h0['false_alerts_plain']}) {h0['hours']:.2f}h | PD {100*o['h1']['frame_pd']:.1f} att {100*ha['frame_pd']:.1f} "
              f"impfb {100*ha['impostor_fallback']:.1f} capt {100*ha['captured']:.2f} | alerted {ha['alerted']}/{ha['n_streams']} delay {ha['delay_med']:.2f}/{ha['delay_max']:.2f} cover {100*ha['cover']:.1f}", flush=True)
    return out


if __name__ == '__main__':
    import os
    f = f'{OUT}/report_v9.json'
    allr = json.load(open(f)) if os.path.isfile(f) else {}
    loss = sys.argv[2] if len(sys.argv) > 2 else 'none'
    for n in sys.argv[1].split(','):
        allr[f'{n}|{loss}'] = report(n, loss)
    json.dump(allr, open(f, 'w'), indent=1, default=float)
