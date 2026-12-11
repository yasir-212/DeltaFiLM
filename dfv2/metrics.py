"""Metrics. Convention: label 1 = attack (impostor probe), score larger = more suspicious.
FAR  = false-alarm rate  = P(reject | legitimate)
PD   = detection rate    = P(reject | attack);  MDR = 1 - PD = attacker acceptance.
'ROC-derived' operating points use the test ROC itself (oracle threshold) and are labelled as such.
'Calibrated' operating points use a threshold fixed beforehand on legitimate validation pairs only.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve


def auc(y, s):
    return float(roc_auc_score(y, s))


def eer(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[i] + fnr[i]) / 2)


def pd_at_far_roc(y, s, far):
    """ROC-derived (oracle) detection rate at the largest FAR <= far."""
    fpr, tpr, _ = roc_curve(y, s)
    ok = fpr <= far + 1e-12
    return float(tpr[ok].max()) if ok.any() else 0.0


def threshold_for_far(legit_scores, far):
    return float(np.quantile(legit_scores, 1 - far, method='higher'))


def rates_at_threshold(y, s, thr):
    y = np.asarray(y)
    rej = s > thr
    return float(rej[y == 0].mean()), float(rej[y == 1].mean())  # achieved FAR, PD


def per_file_table(y, s, files):
    out = {}
    for f in np.unique(files):
        m = files == f
        out[f] = dict(auc=auc(y[m], s[m]), eer=eer(y[m], s[m]), n=int(m.sum()), n_att=int(y[m].sum()))
    return out


def cluster_bootstrap_mean(values, n_boot=10000, seed=0):
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    b = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(1)
    return float(v.mean()), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def paired_test(a, b, n_boot=10000, seed=0):
    """Per-file paired comparison a vs b: mean diff, 95% cluster-bootstrap CI, Wilcoxon signed-rank p (two-sided),
    and win count."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    m, lo, hi = cluster_bootstrap_mean(d, n_boot, seed)
    try:
        p = float(stats.wilcoxon(a, b, zero_method='wilcox', alternative='two-sided').pvalue)
    except ValueError:
        p = 1.0
    return dict(diff=m, lo=lo, hi=hi, p=p, wins=int((d > 0).sum()), n=len(d))


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for r, i in enumerate(order):
        running = max(running, (len(p) - r) * p[i])
        adj[i] = min(1.0, running)
    return adj
