"""v20 (exploratory, added after the v19 test results): station-level alerts under channel emulation (C5).
Configurations fixed before any run, identical to the per-frame C5 study (csi_emul_v19/v20): Mallory's frames carry the
amplitude response of Bob's most recent frame sent at least delta before them (latest: delta = 0; d20, d50, d100;
d20_s01: 10% amplitude error; d20_stale: Mallory equalizes with its own previous frame). Power: C2* on top for
power-using detectors (per-frame minimum over the 83 candidates against the AP's current reference).
AP: anchored maintenance, q in {1, 0.75, 0.5}, the same protection masks, causal thresholds, fade gate and validation
k_b as report_v10; seed-0 models (the models of the AP replay). Detectors: Pearson, LiteNP-Net, FCN-, CNN-Siamese,
DeltaFiLM-I, DeltaFiLM-C. Metric: streams alerted (of 28), median/max delay from the first impostor frame, and the share
of impostor frames rejected. Output res/security/c5_alert_v20.json
Usage: NTH=1 python c5_alert_v20.py m1,m2,..."""
import sys, os, json, time, copy
import numpy as np, torch
sys.path.insert(0, '/home/claude/work')
torch.set_num_threads(int(os.environ.get('NTH', '1')))
import stream_v7 as V7
import stream_v10 as V
from dfv2 import features as F
OUTF = '/home/claude/work/res/security/c5_alert_v20_' + os.environ.get('PART', 'x') + '.json'
REP = json.load(open('/home/claude/work/res/security/report_v10.json'))
CFGS = [('latest', 0.0, 0.0, 'genie'), ('d20', 20.0, 0.0, 'genie'), ('d50', 50.0, 0.0, 'genie'), ('d100', 100.0, 0.0, 'genie'),
        ('d20_s01', 20.0, 0.1, 'genie'), ('d20_stale', 20.0, 0.0, 'stale')]
QS = [1.0, 0.75, 0.5]


class Pearson:
    model = None

    def batch(self, view, r, p, age, ctx_override=None):
        r, p = np.atleast_1d(r), np.atleast_1d(p)
        a = view.amp[r] - view.amp[r].mean(1, keepdims=True); b = view.amp[p] - view.amp[p].mean(1, keepdims=True)
        return 1 - (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1) + 1e-12)


def emulate(v, delta, sigma, own, rng):
    w = copy.copy(v); amp = v.amp.copy(); raw = v.amp_raw.astype(np.float64); t = v.t_ms; mal = v.cap.is_mal
    bob, mi = np.where(~mal)[0], np.where(mal)[0]
    for j in mi:
        k = max(np.searchsorted(t[bob], t[j] - delta, side='right') - 1, 0)
        A = raw[bob[k]] * np.clip(1 + sigma * rng.standard_normal(raw.shape[1]), 0.05, None)
        if own == 'stale':
            m = np.searchsorted(t[mi], t[j], side='left') - 1
            rec = raw[j] * A / (raw[mi[m]] + 1e-6) if m >= 0 else A
        else:
            rec = A
        amp[j] = F.minmax(rec[None, :])[0]
    w.amp = amp
    return w


def run(name):
    sc = Pearson() if name == 'pearson' else V7.load(name)
    blind = name == 'pearson' or V7.CFG[name].get('ctx') is None or name == 'dfm2i'
    res = {c[0]: {q: dict(al=[], d=[], rej=[]) for q in QS} for c in CFGS}
    for tag, v in V7.streams('test'):
        if os.environ.get('ONLY') and tag not in os.environ['ONLY'].split(','):
            continue
        t0 = time.time(); seed = 1000 * int(tag.split('_')[0]) + int(tag.split('_')[1])
        for ci, (cn, delta, sigma, own) in enumerate(CFGS):
            w = emulate(v, delta, sigma, own, np.random.default_rng(seed + 31 * ci))
            La = V.LagScores(w, sc, attack=True, rng=np.random.default_rng(11), blind=blind)
            for q in QS:
                kb = REP[f'{name}|none'][f'anchored|{q}']['kb']
                x = V.replay(w.t_ms, w.cap.is_mal, V.protect_mask(w, q, seed), La.get, 'anchored', attack=True)
                if x is None:
                    continue
                m = x['mal'].astype(bool); al = V.alert(x, kb)[0]
                R = res[cn][q]; R['al'].append(bool(al.any()))
                R['d'].append(float(x['t'][np.argmax(al)] - x['t'][np.argmax(m)]) / 1e3 if al.any() else float('nan'))
                R['rej'].append(float((x['rej'] & m).sum() / max(m.sum(), 1)))
        print(name, tag, f'{time.time() - t0:.0f}s', {c: (int(np.sum(res[c][0.5]['al'])), round(float(np.mean(res[c][0.5]['rej'])), 3)) for c in res}, flush=True)
    out = {'per_stream': {cn: {str(q): R for q, R in Rq.items()} for cn, Rq in res.items()}}
    for cn, Rq in res.items():
        for q, R in Rq.items():
            d = np.array(R['d']); ok = np.isfinite(d)
            out[f'{cn}|{q}'] = dict(alerted=int(np.sum(R['al'])), n=len(d), rej=float(np.mean(R['rej'])),
                                    delay_med=float(np.median(d[ok])) if ok.any() else None, delay_max=float(np.max(d[ok])) if ok.any() else None)
    print(name, json.dumps(out), flush=True)
    return out


if __name__ == '__main__':
    for nm in sys.argv[1].split(','):
        allr = json.load(open(OUTF)) if os.path.isfile(OUTF) else {}
        allr[nm] = run(nm); json.dump(allr, open(OUTF, 'w'), indent=1)
