"""v10 operational report for v9 (anchored, chain) and v10 (anchor-first) replays.
Impostor-frame outcomes are reported over ALL impostor frames after the warm-up (rejected + accepted + abstained = 100%),
and detection P_D is additionally reported conditionally on a PLA decision. Per-stream means over the 28 test streams.
k_b rule unchanged (report_v9.choose_kb). Usage: python report_v10.py m1,m2,.. [loss] -> res/security/report_v10.json"""
import sys, json, os
import numpy as np
sys.path.insert(0, '/home/claude/work')
import stream_v10 as V
import report_v9 as R9
DIRS = {'v9': '/home/claude/work/res/security/stream_v9', 'v10': '/home/claude/work/res/security/stream_v10'}
OUTF = '/home/claude/work/res/security/report_v10.json'


def load(kind, name, loss, ver):
    f = f'{DIRS[ver]}/{kind}_{name}_{loss}.npz'
    if not os.path.isfile(f):
        return {}
    z = np.load(f); runs = {}
    for k in z.files:
        tag, mode, q, r, key = k.split('|')
        runs.setdefault((mode, float(q), r), {}).setdefault(tag, {})[key] = z[k]
    for v in runs.values():
        for x in v.values():
            x['dur_s'] = float(x.pop('dur')[0])
            if 'cert' not in x:      # v9 files: reconstruct whether a decision used the protected anchor
                cert = np.zeros(len(x['t']), bool); fresh = True
                for j in range(len(x['t'])):
                    if x['prot'][j]:
                        fresh = True; continue
                    if x['dec'][j]:
                        cert[j] = (mode == 'anchored') or fresh
                        if mode == 'chain' and not x['rej'][j]:
                            fresh = False
                x['cert'] = cert
    return runs


def h1(X, kb, mode):
    o = {k: [] for k in ('pd_dec', 'rej', 'acc', 'abst', 'cap', 'cert', 'cover')}; dl = []; alerted = 0
    for x in X.values():
        m = x['mal'].astype(bool); d = x['dec'].astype(bool); n = m.sum()
        if n == 0:
            continue
        o['rej'].append((x['rej'] & m).sum() / n); o['acc'].append((d & m & ~x['rej']).sum() / n); o['abst'].append((x['fb'] & m).sum() / n)
        if (d & m).sum():
            o['pd_dec'].append(x['rej'][d & m].mean())
        o['cap'].append(x['cap'][d].mean() if d.sum() else 0.0)
        o['cert'].append((1.0 if mode == 'anchored' else x['cert'][d].mean()) if d.sum() else 0.0)
        al = V.alert(x, kb)[0]
        if al.any():
            alerted += 1; dl.append(float(x['t'][np.argmax(al)] - x['t'][np.argmax(m)]) / 1e3)
        o['cover'].append(al[m].mean())
    r = {k: float(np.mean(v)) for k, v in o.items()}
    r.update(alerted=alerted, n_streams=len(X), delay_med=float(np.median(dl)) if dl else float('nan'),
             delay_max=float(np.max(dl)) if dl else float('nan'))
    return r


def report(name, loss='none'):
    out = {}
    for ver in ('v9', 'v10'):
        val = load('val', name, 'none', ver); test = load('test', name, loss, ver)
        for (mode, q, _) in sorted({(k[0], k[1], 'x') for k in test}):
            kb, q_val, q_nom = R9.choose_kb(val, mode, q)
            h0 = R9.h0_stats(test[(mode, q, 'h0')], kb)
            hc = h1(test[(mode, q, 'h1')], kb, mode)
            ha = h1(test[(mode, q, 'h1att')], kb, mode) if (mode, q, 'h1att') in test else dict(hc, invariant=True)
            out[f'{mode}|{q}'] = dict(kb=kb, h0=h0, h1=hc, h1att=ha)
            print(f"{name:9s} {loss:5s} {mode:11s} q={q:<4} kb {kb} | FAR {100*h0['frame_far']:.2f} abst {100*h0['fallback']:.1f} FA {h0['false_alerts']} | "
                  f"att: rej {100*ha['rej']:.1f} acc {100*ha['acc']:.1f} abst {100*ha['abst']:.1f} (PDdec {100*ha['pd_dec']:.1f}) cert {100*ha['cert']:.1f} cap {100*ha['cap']:.2f} | "
                  f"clean rej {100*hc['rej']:.1f} | {ha['alerted']}/{ha['n_streams']} {ha['delay_med']:.2f}/{ha['delay_max']:.2f} cov {100*ha['cover']:.1f}", flush=True)
    return out


if __name__ == '__main__':
    allr = json.load(open(OUTF)) if os.path.isfile(OUTF) else {}
    loss = sys.argv[2] if len(sys.argv) > 2 else 'none'
    for n in sys.argv[1].split(','):
        allr[f'{n}|{loss}'] = report(n, loss)
    json.dump(allr, open(OUTF, 'w'), indent=1, default=float)
