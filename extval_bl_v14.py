"""v14 addition (after the pre-registered run): the published CSI-only baselines on the external ESP32-S2 data, through the
FROZEN evaluate()/summarise() of extval/run_extval.py, the same packs (cache/packs.pkl), the same group split and the same
Arm-B training split (cache/trainB.pkl). Results go to res_ext/zenodo14212401_bl14 so that the pre-registered files stay
untouched.
  Arm A (zero-shot): FCN-Siamese (3 seeds), LiteNP-Net (5), NP age-whitened (fitted on HY), NeuralPred (5 seeds, L=2).
  Arm B (re-trained, 3 seeds as in the protocol): FCN-Siamese and LiteNP-Net with train_ext (frozen recipe), NP refitted
  on the external training pairs, NeuralPred re-trained with its own recipe (run_pred.train_forecaster) on the external
  training streams. All four are power-blind, so AUC under C2* equals the clean AUC.
Usage: python extval_bl_v14.py [budget_s]   (resumable: per-seed checkpoints and per-stream score caches)"""
import hashlib
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch

W = '/home/claude/work'
sys.path.insert(0, W)
sys.path.insert(0, f'{W}/extval')
import run_extval as R  # noqa: E402  (frozen)
from dfv2 import features as F, classical as C, predbase as PB, train as T  # noqa: E402
import baselines_v14 as B  # noqa: E402
import run_pred as RP  # noqa: E402

T0 = time.time()
BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 520
SRC = f'{W}/res_ext/zenodo14212401'
OUT = f'{W}/res_ext/zenodo14212401_bl14'
CK = f'{OUT}/ckpt_B'
CACHE = f'{OUT}/cache'
os.makedirs(CK, exist_ok=True)
os.makedirs(CACHE, exist_ok=True)
NEW = ['fcn', 'litenp', 'npw_age', 'neuralpred']
R.LABEL.update({'fcn': 'FCN-Siamese', 'litenp': 'LiteNP-Net', 'npw_age': 'NP, age-whitened', 'neuralpred': 'NeuralPred'})
R.POWER_FREE |= set(NEW)
R.METHODS = NEW + ['dfm6c']        # Wilcoxon tests of DeltaFiLM-C against each added baseline (dfm6c scores from cache)


class Pack:
    """score(d) object; dispatched by the patched ens_score."""
    def __init__(self, fn, tag):
        self.fn, self.tag = fn, tag


_orig_score = R.ens_score


def ens_score(o, d):
    if isinstance(o, Pack):
        nm = d['file'][0]
        h = hashlib.sha1(f'{nm}|{len(d["y"])}|{float(d["age"].sum()):.6f}'.encode()).hexdigest()[:16]
        f = f'{CACHE}/{o.tag}_{h}.npy'
        if os.path.isfile(f):
            return np.load(f)
        s = np.asarray(o.fn(d), np.float64)
        np.save(f, s)
        return s
    if isinstance(o, tuple) and o[0] == 'cached':
        return o[1](d, 's')
    return _orig_score(o, d)


_orig_adapt, _orig_floor = R.ens_adaptive, R.ens_cert_floor


def ens_adaptive(o, d, *a, **k):
    if isinstance(o, tuple) and o[0] == 'cached':
        return o[1](d, 'sa')
    return _orig_adapt(o, d, *a, **k)


def ens_cert_floor(o, d):
    if isinstance(o, tuple):
        return np.nan
    return _orig_floor(o, d)


R.ens_score, R.ens_adaptive, R.ens_cert_floor = ens_score, ens_adaptive, ens_cert_floor


def neural_set(m, seeds, ck=R.CK):
    ms = [R.load_model(m, s, ck=ck) for s in seeds if os.path.isfile(os.path.join(ck, f'{m}_s{s}.pt'))]
    return lambda d: np.mean([T.predict(mm, d, c) for mm, c in ms], 0)


def out_of_time():
    return time.time() - T0 > BUDGET


def main():
    caps, groups, counts, packs = pickle.load(open(f'{SRC}/cache/packs.pkl', 'rb'))
    RP.views.update({c.name: F.PacketView(c) for c in caps})        # NeuralPred needs the stream history
    sp = R.split_groups(groups.values())
    # ---------------- Arm A
    npw = B.NPW()
    npred = B.NeuralPred()
    A = {'fcn': Pack(neural_set('fcn', range(3)), 'A_fcn'), 'litenp': Pack(neural_set('litenp', range(5)), 'A_litenp'),
         'npw_age': Pack(npw.score, 'A_npw'), 'neuralpred': Pack(npred.score, 'A_npred')}
    for proto in ('mixed', 'short'):
        for name, d in packs[proto].items():
            for n, o in A.items():
                if out_of_time():
                    print('PARTIAL'); return
                ens_score(o, d)
            print('A', proto, name[:50], f'{time.time() - T0:.0f}s', flush=True)
    # ---------------- Arm B
    tr, vs = pickle.load(open(f'{SRC}/cache/trainB.pkl', 'rb'))
    for n in ('fcn', 'litenp'):
        for s in range(3):
            if not os.path.isfile(f'{CK}/{n}_s{s}.pt'):
                if out_of_time():
                    print('PARTIAL before training', n, s); return
                t1 = time.time(); R.train_ext(n, tr, vs, s, CK); print('trained', n, s, f'{time.time() - t1:.0f}s', flush=True)
    trc = {c.name: F.PacketView(c) for c in caps if groups[c.name] in sp['train']}
    for s in range(3):
        f = f'{CK}/neuralpred_s{s}.pkl'
        if not os.path.isfile(f):
            if out_of_time():
                print('PARTIAL before NeuralPred training', s); return
            keep = RP.views
            RP.views = trc
            model, sig, best = RP.train_forecaster(2, s)
            RP.views = keep
            pickle.dump((model.state_dict(), sig), open(f, 'wb'))
            print('trained neuralpred', s, flush=True)
    nb = B.NeuralPred.__new__(B.NeuralPred)
    nb.RP, nb.models, nb.ms = RP, [(B._NoParts(), None)], []
    for s in range(3):
        st, sig = pickle.load(open(f'{CK}/neuralpred_s{s}.pkl', 'rb'))
        m = PB.Forecaster(2); m.load_state_dict(st); m.eval(); nb.ms.append((m, sig))
    npwB = C.WhitenedNP(age_bins=[15, 25, 35, 50, 75]).fit(tr)
    Bm = {'fcn': Pack(neural_set('fcn', range(3), CK), 'B_fcn'), 'litenp': Pack(neural_set('litenp', range(3), CK), 'B_litenp'),
          'npw_age': Pack(npwB.score, 'B_npw'), 'neuralpred': Pack(nb.score, 'B_npred')}
    test = {k: v for k, v in packs['mixed'].items() if groups[k] in sp['test']}
    for name, d in test.items():
        for n, o in Bm.items():
            if out_of_time():
                print('PARTIAL'); return
            ens_score(o, d)
    # ---------------- DeltaFiLM-C from the pre-registered cache (for the paired tests only)
    def dfm(tag, proto):
        def f(d, kind):
            nm = next(k for k, v in packs[proto].items() if v is d)
            h = hashlib.sha1(nm.encode()).hexdigest()[:12]
            return np.load(f'{SRC}/cache/{tag}_{proto}_{h}_dfm6c_{kind}.npy')
        return f
    rows = []
    for proto in ('mixed', 'short'):
        mA = dict(A, dfm6c=('cached', dfm('A', proto)))
        thr = {n: {far: R.Mx.threshold_for_far(ens_score(o, sub), far) for far in R.FARS}
               for n, o in A.items() for sub in [_vs_sub(proto)]}
        thr['dfm6c'] = pickle.load(open(f'{SRC}/cache/t1_{proto}.pkl', 'rb'))['dfm6c']
        rows += R.evaluate(mA, packs[proto], groups, 'A', proto, thr)
        if proto == 'mixed':
            rows += R.evaluate(dict(Bm, dfm6c=('cached', dfm('B', proto))), test, groups, 'B', proto)
    df = pd.DataFrame(rows)
    df.to_csv(f'{OUT}/streams.csv', index=False)
    R.summarise(df, OUT)
    print('DONE', f'{time.time() - T0:.0f}s')


_VSC = {}


def _vs_sub(proto):
    if proto not in _VSC:
        vs = R.DS.build_train_val('HY', seed=0)[2]
        hi = 15 if proto == 'short' else 100.01
        m = (vs['y'] == 0) & (vs['age'] < hi)
        _VSC[proto] = {k: v[m] for k, v in vs.items()}
    return _VSC[proto]


if __name__ == '__main__':
    torch.set_num_threads(int(os.environ.get('NTH', '1')))
    main()
