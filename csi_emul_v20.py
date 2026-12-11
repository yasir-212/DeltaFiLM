"""v19 review item D4: a CSI-EMULATING impostor (capability C5, outside every certificate), emulated on the 28 real test
captures (P_short). Design fixed before any score was computed:
  Mallory pre-equalizes each frame per subcarrier so that the AP receives an amplitude response
      |H_M(t_j)| * A_B / |H^_M|,
  where A_B = |H_B(t_b)| * (1 + sigma * n_k), n_k ~ N(0,1) i.i.d., is Mallory's knowledge of Bob's channel at the AP, taken
  from Bob's most recent recorded frame b with t_b <= t_j - delta, and |H^_M| is Mallory's knowledge of its own channel:
     own='genie' : exact (|H^_M| = |H_M(t_j)|), so the AP receives A_B;
     own='stale' : Mallory's own previous recorded frame (about one beacon interval old, reciprocity from AP frames).
  Configurations: latest (delta=0, i.e. Bob's newest channel before the impostor frame, sigma=0), delta in {20, 50, 100} ms
  (sigma=0), delta=20 ms with sigma=0.1, and delta=20 ms with own='stale'.
  Power: C2* on top. Power-blind detectors ignore it. For DeltaFiLM-C the attacked score is bounded below by its CSI term,
  so we report the C2* worst case through s^C (Theorem 2; exact when min phi = 0).
  Metrics: mean per-capture AUC and pooled P_D at 1% FAR with LOCO thresholds from the clean legitimate scores (legitimate
  pairs are untouched), five-seed ensembles (three for FCN-Siamese), as in Table 4.
Output: res/security/csi_emul_v20.json"""
import os, sys, json, glob, zlib
import numpy as np, torch
sys.path.insert(0, '/home/claude/work')
torch.set_num_threads(int(os.environ.get('NTH', '1')))
from sklearn.metrics import roc_auc_score
from dfv2 import dataset as DS, data as D, features as F, classical as C, train as T
import run_security as RS
W = '/home/claude/work'
CFGS = [('latest', 0.0, 0.0, 'genie'), ('d20', 20.0, 0.0, 'genie'), ('d50', 50.0, 0.0, 'genie'), ('d100', 100.0, 0.0, 'genie'),
        ('d20_s01', 20.0, 0.1, 'genie'), ('d20_stale', 20.0, 0.0, 'stale')]
DET = sys.argv[1].split(',') if len(sys.argv) > 1 else ['pearson', 'litenp', 'fcn', 'cnn', 'dfm2i', 'dfm6c']


def emulate(d, v, delta, sigma, own, rng):
    d = {k: x.copy() for k, x in d.items()}
    t = v.t_ms; raw = v.amp_raw.astype(np.float64); mal = v.cap.is_mal
    bob_idx = np.where(~mal)[0]; mal_idx = np.where(mal)[0]
    att = np.where(d['y'] == 1)[0]
    for r in att:
        j = d['prb'][r]
        k = np.searchsorted(t[bob_idx], t[j] - delta, side='right') - 1
        if k < 0:
            k = 0
        A = raw[bob_idx[k]] * np.clip(1 + sigma * rng.standard_normal(raw.shape[1]), 0.05, None)
        if own == 'stale':
            m = np.searchsorted(t[mal_idx], t[j], side='left') - 1
            rec = raw[j] * A / (raw[mal_idx[m]] + 1e-6) if m >= 0 else A
        else:
            rec = A
        d['xp'][r] = F.minmax(rec[None, :])[0]
    return d


class Det:
    def __init__(self, name):
        self.name = name
        if name != 'pearson':
            n = 3 if name == 'fcn' else 5
            self.models = [RS.load_model(name, s) for s in range(n)]

    def score(self, d):
        if self.name == 'pearson':
            return C.pearson(d)
        if self.name.startswith(('dfm6c', 'dfm7c')):              # CSI term: C2* worst case (Theorem 2)
            return np.mean([T.cert_parts(m, d, c)[0] for m, c in self.models], 0)
        return np.mean([T.predict(m, d, c) for m, c in self.models], 0)

    def clean_full(self, d):
        if self.name == 'pearson':
            return C.pearson(d)
        return np.mean([T.predict(m, d, c) for m, c in self.models], 0)


def conformal_thr(L, a):
    n = len(L); k = int(np.ceil((n + 1) * (1 - a)))
    return np.inf if k > n else np.sort(L)[k - 1]


if __name__ == '__main__':
    out = f'{W}/res/security/csi_emul_v20.json'
    res = json.load(open(out)) if os.path.isfile(out) else {}
    packs = {f'{s}_{dc}': DS.build_test_file(s, dc, 'short', seed=0) for s, dc, _ in D.test_files()}
    caps = sorted(packs)
    for name in DET:
        if name in res:
            continue
        det = Det(name); legit, clean_att, att_sc, ys = {}, {}, {}, {}
        for c in caps:
            d, v = packs[c]; y = d['y'] == 1; ys[c] = y
            full = det.clean_full(d); legit[c] = full[~y]
            clean_att[c] = det.score(d)[y]                      # no emulation (C2* worst case for DeltaFiLM-C)
            for tag, delta, sigma, own in CFGS:
                de = emulate(d, v, delta, sigma, own, np.random.default_rng(zlib.crc32(f'{c}|{tag}'.encode())))
                att_sc.setdefault(tag, {})[c] = det.score({k: x[y] for k, x in de.items()})
        r = {}
        for tag in ['none'] + [c_[0] for c_ in CFGS]:
            A = clean_att if tag == 'none' else att_sc[tag]
            aucs = [roc_auc_score(np.r_[np.zeros(len(legit[c])), np.ones(len(A[c]))], np.r_[legit[c], A[c]]) for c in caps]
            det_, tot = 0, 0
            for c in caps:
                L = np.concatenate([legit[g] for g in caps if g != c]); thr = conformal_thr(L, 0.01)
                det_ += int((A[c] > thr).sum()); tot += len(A[c])
            r[tag] = dict(auc=float(np.mean(aucs)), pd=det_ / tot)
        res[name] = r
        print(name, {k: (round(x['auc'], 4), round(100 * x['pd'], 1)) for k, x in r.items()}, flush=True)
        json.dump(res, open(out, 'w'), indent=1)
