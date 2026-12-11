"""v8: timing-aware certified floor (capabilities C2*+C3). An impostor that also controls WHEN it transmits chooses the
reference age a seen by the detector (the AP compares with its current reference; the impostor picks its send time).
The CSI term s^C(x, n) depends on the evidence-free state n = (log a, SNR_ref); SNR_ref is the reference's and is not
attacker-controlled, the age is. For every impostor pair we evaluate s^C on its recorded probe for every feasible age in
A = {5, 6, ..., 15} ms (active station) or up to 100 ms (the operating envelope; ages are clipped to [5,100] ms) and take the minimum: F_T(tau) = mean_I 1[min_a s^C(x_I, a, SNR_I) > tau]  (Theorem 2 with
n split into a controlled and an uncontrolled part). Thresholds: LOCO conformal (eqfar_loco_v8). Short protocol.
Output res/security/eqfar/timing_v8.json"""
import sys, os, json
import numpy as np, torch
sys.path.insert(0, '/home/claude/work')
torch.set_num_threads(int(os.environ.get('NTH', '2')))
import run_sec_v4 as R
from dfv2 import dataset as DS, data as D, train as T
from eqfar_loco_v8 import conformal_thr, ALPHAS
OUT = '/home/claude/work/res/security/eqfar'
AGES = {'15': np.arange(5, 16, 1.0), '100': np.concatenate([np.arange(5, 16, 1.0), np.arange(20, 101, 10.0)])}  # ages are clipped to [5, 100] ms by design


def run(name):
    obj = R.Neural(name)
    z = np.load(f'{OUT}/{name}.npz'); files = sorted({k.split('|')[0] for k in z.files})
    res = {}
    for tag, ages in AGES.items():
        mins = {}
        for s, dc, _ in D.test_files():
            d, v = DS.build_test_file(s, dc, 'short', seed=0)
            att = np.where(d['y'] == 1)[0]; imp = {k: val[att] for k, val in d.items()}
            sc = []
            for a in ages:
                imp['ctx'] = d['ctx'][att].copy(); imp['ctx'][:, 0] = np.log(a)
                sc.append(np.mean([T.cert_parts(m, imp, c)[0] for m, c in obj.models], 0))
            mins[f'{s}_{dc}'] = np.min(sc, 0)
        out = []
        for i, a_ in enumerate(ALPHAS):
            hit = n = 0
            for f in files:
                L = np.concatenate([z[f'{g}|clean'][z[f'{g}|y'] == 0] for g in files if g != f])
                t = conformal_thr(L, a_); hit += int((mins[f] > t).sum()); n += len(mins[f])
            out.append(hit / n)
        res[tag] = out
        print(name, 'ages', tag, 'timing+power floor', np.round(out, 4), flush=True)
    return res


if __name__ == '__main__':
    f = f'{OUT}/timing_v8.json'
    allr = json.load(open(f)) if os.path.isfile(f) else {}
    for n in sys.argv[1].split(','):
        allr[n] = run(n); json.dump(allr, open(f, 'w'), indent=1)
