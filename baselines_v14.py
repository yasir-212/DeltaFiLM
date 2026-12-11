"""v14: score adapters so that the published CSI-only baselines run through the SAME attack, signal-level, closed-loop
and external-validation code as the learned detectors (fair comparison, frozen models, no re-tuning).
  NPW        : NP detector with age-whitened per-subcarrier variances [6] (fitted on the HY training pairs, as in run_classical.py)
  NeuralPred : neural channel predictor [14,15] (5 seeds, L=2 as selected on validation in run_pred.py; sigma re-derived
               from the identical validation residuals of each saved model)
  Pearson    : training-free correlation [7]
All three ignore the attacker-controlled power evidence (power-blind)."""
import sys
import numpy as np
import torch
sys.path.insert(0, '/home/claude/work')
from dfv2 import classical as C, dataset as DS, predbase as PB  # noqa: E402

_TR = {}


def train_pairs():
    if 'tr' not in _TR:
        _TR['tr'] = DS.build_train_val('HY', seed=0)[0]
    return _TR['tr']


class _NoParts:
    pass


class NPW:
    """score(d, v): v ignored (closed-form on the pair amplitudes and age)."""
    def __init__(self):
        self.m = C.WhitenedNP(age_bins=[15, 25, 35, 50, 75]).fit(train_pairs())
        self.models = [(_NoParts(), None)]

    def score(self, d, v=None):
        return self.m.score(d)


class PearsonS:
    def __init__(self):
        self.models = [(_NoParts(), None)]

    def score(self, d, v=None):
        return C.pearson(d)


class NeuralPred:
    L = 2

    def __init__(self, seeds=range(5)):
        import run_pred as RP   # builds the training-capture views used for validation residuals
        self.RP = RP
        va = [PB.forecaster_inputs(v, r, p, self.L) + (v.amp[p].astype(np.float32),) for v, r, p in RP.legit_train_pairs(0.75, 1.0)]
        cat = lambda i: torch.from_numpy(np.concatenate([z[i] for z in va]))
        Xv, Av, av, Yv = (cat(i) for i in range(4))
        self.ms = []
        for s in seeds:
            m = PB.Forecaster(self.L)
            m.load_state_dict(torch.load(f'/home/claude/work/res/ckpt/HY/neuralpred_s{s}.pt'))
            m.eval()
            with torch.no_grad():
                sig = (Yv - m(Xv, Av, av)).std(0).numpy() + 1e-3
            self.ms.append((m, sig))
        self.models = [(_NoParts(), None)]

    @torch.no_grad()
    def _one(self, v, ref, prb, xp):
        X, A, a = PB.forecaster_inputs(v, ref, prb, self.L)
        X, A, a = torch.from_numpy(X), torch.from_numpy(A), torch.from_numpy(a)
        return np.mean([PB.score(m(X, A, a).numpy(), xp, 'wnp', sig) for m, sig in self.ms], 0)

    def score(self, d, v=None):
        if v is not None:
            return self._one(v, d['ref'], d['prb'], d['xp'])
        s = np.zeros(len(d['y']))
        for idx, vv in self.RP.pack_views(d):
            s[idx] = self._one(vv, d['ref'][idx], d['prb'][idx], d['xp'][idx])
        return s


class StreamAdapter:
    """dfv2.stream.StreamScorer interface (batch(view, r, p, age, ctx_override)) for a pack-level scorer."""
    def __init__(self, obj):
        self.obj = obj

    def batch(self, view, r, p, age, ctx_override=None):
        r, p = np.atleast_1d(r), np.atleast_1d(p)
        d = {'xr': view.amp[r], 'xp': view.amp[p], 'ref': r, 'prb': p, 'age': np.atleast_1d(age).astype(np.float64),
             'y': np.zeros(len(r))}
        return np.asarray(self.obj.score(d, view), np.float64)


def make(name):
    return {'npw_age': NPW, 'neuralpred': NeuralPred, 'pearson': PearsonS}[name]()
