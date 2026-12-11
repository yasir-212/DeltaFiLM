"""Security evaluation on the 28 test captures (frozen models, thresholds calibrated on legitimate validation pairs).
Usage: python run_security.py [attacks|hardware|closedloop]"""
import json, os, sys, time
import numpy as np
import pandas as pd
sys.path.insert(0, '/home/claude/work')
import torch
torch.set_num_threads(int(__import__("os").environ.get("NTH", "2")))
import lightgbm as lgb
from dfv2 import dataset as DS, data as D, models as M, train as T, attacks as A, metrics as Mx, closedloop as CL, classical as C

REG = 'HY'
CFG = json.load(open('/home/claude/work/final_config.json'))
CK = f'/home/claude/work/res/ckpt/{REG}'
OUT = '/home/claude/work/res/security'
os.makedirs(OUT, exist_ok=True)
FARS = [0.01, 0.05, 0.10]
tr, va, vs = DS.build_train_val(REG, seed=0)


def load_model(m, seed):
    spec = CFG['methods'][m]
    kw = dict(spec.get('kw', {}))
    if spec['arch'] in ('deltafilm', 'mlp', 'certfilm', 'certmlp') and spec.get('ctx') is not None:
        kw['cdim'] = len(spec['ctx'])
    model = M.build(spec['arch'], **kw)
    model.load_state_dict(torch.load(f'{CK}/{m}_s{seed}.pt'))
    model.eval()
    return model, spec.get('ctx')


def gbdt(seed=0):
    clf = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=31, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.8, reg_lambda=1.0, random_state=seed, n_jobs=2, verbose=-1)
    clf.fit(tr['hc'], tr['y'], eval_set=[(vs['hc'], vs['y'])], eval_metric='auc',
            callbacks=[lgb.early_stopping(100, verbose=False)])
    return clf


def hc_from(d, view):
    """Recompute handcrafted features after an attack modified xp / ctx (keeps GBDT consistent with the attack)."""
    from dfv2 import features as F
    v2 = F.PacketView.__new__(F.PacketView)
    v2.cap, v2.amp_raw, v2.cs, v2.snr, v2.rssi, v2.t_ms = view.cap, view.amp_raw, view.cs, view.snr.copy(), view.rssi.copy(), view.t_ms
    v2.amp = view.amp
    hc = F.handcrafted(view, d['ref'], d['prb'], d['age'])
    # overwrite amplitude-derived columns using the (possibly attacked) xr/xp
    xr, xp = d['xr'], d['xp']
    dd = xp - xr
    a, b = xr - xr.mean(1, keepdims=True), xp - xp.mean(1, keepdims=True)
    hc[:, 0] = 1 - (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1) + 1e-12)
    hc[:, 2], hc[:, 3], hc[:, 4], hc[:, 5] = np.abs(dd).mean(1), (dd ** 2).mean(1), np.abs(dd).max(1), dd.std(1)
    hc[:, 6] = np.abs(np.diff(dd, axis=1)).mean(1)
    for bi, band in enumerate(np.array_split(np.arange(51), 8)):
        hc[:, 12 + bi] = np.abs(dd[:, band]).mean(1)
    if 'pgain' in d:  # spectral shaping also changes the raw-amplitude and phase-coherence features
        g = d['pgain']
        ar, ap = view.amp_raw[d['ref']], view.amp_raw[d['prb']] * g
        lr = np.log(ar + 1) - np.log(ap + 1)
        lr = lr - lr.mean(1, keepdims=True)
        hc[:, 7], hc[:, 8] = lr.std(1), np.abs(lr).max(1)
        cr, cp = view.cs[d['ref']], view.cs[d['prb']] * g
        cp = cp / np.sqrt((np.abs(cp) ** 2).mean(1, keepdims=True) + 1e-12)
        hc[:, 1] = np.abs((cp * np.conj(cr)).mean(1))
    hc[:, 10] = d['ctx'][:, 1] * 10
    hc[:, 11] = d['ctx'][:, 2] * 10
    hc[:, 20] = d['ctx'][:, 3] * 3
    return hc


SCORER_METHODS = ['dfm', 'dfm_csi', 'mlp_ctx', 'cnn']
N_SEEDS, ATTACKS, EXTRA = 5, None, True
ATK_OUT, HW_OUT = 'attacks.csv', 'hardware.csv'


def gbdt_aca(seed=0):
    import lightgbm as lgb2
    b = lgb2.Booster(model_file=f'/home/claude/work/res/ckpt/HY/gbdt_ctx_aca_s{seed}.txt')

    class W:
        def predict_proba(self, X):
            p = b.predict(X)
            return np.stack([1 - p, p], 1)
    return W()


def scorers():
    out = {}
    for m in SCORER_METHODS:
        out[m] = [load_model(m, s) for s in range(N_SEEDS) if os.path.isfile(f'{CK}/{m}_s{s}.pt')]
    return out


def score(name, obj, d, view=None):
    if name == 'pearson':
        return C.pearson(d)
    if name.startswith('gbdt_ctx'):
        return obj.predict_proba(hc_from(d, view))[:, 1]
    return np.mean([T.predict(m, d, ctx) for m, ctx in obj], 0)


def calib(name, obj, proto='short'):
    m = (vs['y'] == 0) & (vs['age'] < (15 if proto == 'short' else 100.01))
    sub = {k: v[m] for k, v in vs.items()}
    if name.startswith('gbdt_ctx'):
        s = obj.predict_proba(sub['hc'])[:, 1]
    else:
        s = score(name, obj, sub)
    return {far: Mx.threshold_for_far(s, far) for far in FARS}


def run_attacks():
    S = scorers()
    if EXTRA:
        S['pearson'] = None
        S['gbdt_ctx'] = gbdt(0)
    if EXTRA and os.path.isfile('/home/claude/work/res/ckpt/HY/gbdt_ctx_aca_s0.txt'):
        S['gbdt_ctx_aca'] = gbdt_aca(0)
    rng = np.random.default_rng(0)
    packs = {}
    for s, d_cm, _ in D.test_files():
        packs[(s, d_cm)] = DS.build_test_file(s, d_cm, 'short', seed=0)
    rows = []
    for name, obj in S.items():
        thr = calib(name, obj)
        WINDOWS = [(5, 7), (7, 9), (9, 11), (11, 13), (13, 15)]
        atks = ['clean', 'power', 'shape0.5', 'shape1', 'power+shape1', 'nearfield', 'selfident'] + \
               [f'timing_{lo}' for lo, _ in WINDOWS] + [f'joint_{lo}' for lo, _ in WINDOWS]
        if ATTACKS:
            atks = ATTACKS
        for atk in atks:
            Y, Sc, aucs = [], [], []
            for (s, d_cm), (d, v) in packs.items():
                if (atk == 'nearfield' or atk.startswith('joint')) and d_cm != 3:
                    continue
                dd = d
                if atk in ('power', 'power+shape1') or atk.startswith('joint'):
                    dd = A.forge_context(dd, rng)
                if atk in ('shape0.5',):
                    dd = A.spectral_shaping(dd, v, 0.5)
                if atk in ('shape1', 'power+shape1') or atk.startswith('joint'):
                    dd = A.spectral_shaping(dd, v, 1.0)
                if atk == 'selfident':
                    dd = A.self_identical(dd)
                sc = score(name, obj, dd, v)
                keep = np.ones(len(sc), bool)
                if atk.startswith('timing') or atk.startswith('joint'):
                    lo = float(atk.split('_')[1])
                    keep = (dd['y'] == 0) | ((dd['age'] >= lo) & (dd['age'] < lo + 2.0))
                y = dd['y'][keep]
                if y.sum() < 5:
                    continue
                aucs.append(Mx.auc(y, sc[keep]))
                Y.append(y); Sc.append(sc[keep])
            Y, Sc = np.concatenate(Y), np.concatenate(Sc)
            row = dict(method=name, attack=atk, auc=float(np.mean(aucs)), n_files=len(aucs))
            for far in FARS:
                f, pd_ = Mx.rates_at_threshold(Y, Sc, thr[far])
                row[f'pd{int(far*100)}'], row[f'far{int(far*100)}'] = pd_, f
            rows.append(row)
            print(row, flush=True)
    pd.DataFrame(rows).to_csv(f'{OUT}/{ATK_OUT}', index=False)


def run_hardware():
    S = scorers()
    S['pearson'] = None
    rng = np.random.default_rng(1)
    packs = {(s, d_cm): DS.build_test_file(s, d_cm, 'short', seed=0) for s, d_cm, _ in D.test_files()}
    rows = []
    for name, obj in S.items():
        thr = calib(name, obj)
        for kind, levels in [('none', [0]), ('ripple', [0.1, 0.2, 0.3]), ('iq', [0.05, 0.1]), ('quant', [2.0, 4.0])]:
            for lv in levels:
                aucs, Y, Sc = [], [], []
                for (s, d_cm), (d, v) in packs.items():
                    dd = d if kind == 'none' else A.receiver_shift(d, v, kind, lv, rng)
                    sc = score(name, obj, dd, v)
                    aucs.append(Mx.auc(dd['y'], sc)); Y.append(dd['y']); Sc.append(sc)
                Y, Sc = np.concatenate(Y), np.concatenate(Sc)
                f5, p5 = Mx.rates_at_threshold(Y, Sc, thr[0.05])
                rows.append(dict(method=name, kind=kind, level=lv, auc=float(np.mean(aucs)), pd5=p5, far5=f5))
                print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(f'{OUT}/{HW_OUT}', index=False)


POLICIES = ['oracle', 'naive', 'guarded']


def run_closedloop():
    model, ctx = load_model('dfm', 0)
    csi_model, csi_ctx = load_model('dfm_csi', 0)
    defs = {'dfm': (CL.Scorer(model, ctx), [(model, ctx)]), 'dfm_csi': (CL.Scorer(csi_model, csi_ctx), [(csi_model, csi_ctx)]),
            'pearson': (CL.Scorer(kind='pearson'), None)}
    rows = []
    for name, (sc, obj) in defs.items():
        m = (vs['y'] == 0) & (vs['age'] < 15)
        sub = {k: v[m] for k, v in vs.items()}
        legit = C.pearson(sub) if name == 'pearson' else score(name, obj, sub)
        tau_upd = float(np.quantile(legit, 0.5))
        for far in [0.01, 0.05]:
            tau = Mx.threshold_for_far(legit, far)
            for pol in POLICIES:
                t0 = time.time()
                for s, d_cm, _ in D.test_files():
                    v = __import__('dfv2.features', fromlist=['x']).PacketView(D.test_capture(s, d_cm))
                    r = CL.simulate(v, sc, tau, tau_upd, pol)
                    rows.append(dict(method=name, far_target=far, policy=pol, scen=s, dist=d_cm, **r))
                print(name, far, pol, f'{time.time() - t0:.0f}s', flush=True)
                pd.DataFrame(rows).to_csv(f'{OUT}/{CL_OUT}', index=False)


def run_closedloop_agethr():
    """Follow-up: same policies with an age-dependent threshold calibrated on legitimate validation pairs."""
    rows = []
    for name in ['dfm', 'dfm_csi']:
        model, ctx = load_model(name, 0)
        sc = CL.Scorer(model, ctx)
        m = vs['y'] == 0
        sub = {k: v[m] for k, v in vs.items()}
        legit = score(name, [(model, ctx)], sub)
        tau = CL.AgeThreshold(legit, sub['age'], 0.01)
        for pol in ['naive', 'confirm']:
            t0 = time.time()
            for s, d_cm, _ in D.test_files():
                v = __import__('dfv2.features', fromlist=['x']).PacketView(D.test_capture(s, d_cm))
                r = CL.simulate(v, sc, tau, None, pol)
                rows.append(dict(method=name, far_target=0.01, policy=pol + '+age-thr', scen=s, dist=d_cm, **r))
            print(name, pol, f'{time.time() - t0:.0f}s', flush=True)
            pd.DataFrame(rows).to_csv(f'{OUT}/closedloop_agethr.csv', index=False)


def run_closedloop_v3():
    """Closed loop for the v3 detectors, with the age-aware policy whose parameters were selected on validation streams."""
    rows = []
    for name in ['dfm4', 'dfm3_csi', 'mlp_ctx_aca']:
        model, ctx = load_model(name, 0)
        sc = CL.Scorer(model, ctx)
        m = vs['y'] == 0
        sub = {k: v[m] for k, v in vs.items()}
        legit = score(name, [(model, ctx)], sub)
        tau = CL.AgeThreshold(legit, sub['age'], 0.01)
        sel = json.load(open('/home/claude/work/res/policy_selected_dfm4.json'))
        tup = CL.AgeThreshold(legit, sub['age'], 1 - sel['q_u'])
        short = (sub['age'] < 15)
        tau_flat = Mx.threshold_for_far(legit[short], 0.01)
        tau_med = float(np.quantile(legit[short], 0.5))  # guarded: update only on high-confidence frames
        for pol, ta, tu, kw in [('oracle', tau_flat, None, {}), ('naive', tau_flat, None, {}),
                                ('guarded', tau_flat, tau_med, {}), ('confirm', tau_flat, None, {}),
                                ('aware', tau, tup, dict(L_lock=int(sel['L'])))]:
            t0 = time.time()
            for s_, d_cm, _ in D.test_files():
                v = __import__('dfv2.features', fromlist=['x']).PacketView(D.test_capture(s_, d_cm))
                r = CL.simulate(v, sc, ta, tu, pol, **kw)
                rows.append(dict(method=name, far_target=0.01, policy=pol, scen=s_, dist=d_cm, **r))
            print(name, pol, f'{time.time() - t0:.0f}s', flush=True)
            pd.DataFrame(rows).to_csv(f'{OUT}/closedloop_v3.csv', index=False)


def run_closedloop_v4(names):
    """Closed loop (v4): each detector uses the age-aware policy parameters selected for IT on validation streams."""
    out = f'{OUT}/closedloop_v4.csv'
    rows = pd.read_csv(out).to_dict('records') if os.path.isfile(out) else []
    done = {(r['method'], r['policy']) for r in rows}
    for name in names:
        model, ctx = load_model(name, 0)
        sc = CL.Scorer(model, ctx)
        m = vs['y'] == 0
        sub = {k: v[m] for k, v in vs.items()}
        legit = score(name, [(model, ctx)], sub)
        tau = CL.AgeThreshold(legit, sub['age'], 0.01)
        sel = json.load(open(f'/home/claude/work/res/policy_selected_{name}.json'))
        tup = CL.AgeThreshold(legit, sub['age'], 1 - sel['q_u'])
        short = (sub['age'] < 15)
        tau_flat = Mx.threshold_for_far(legit[short], 0.01)
        tau_med = float(np.quantile(legit[short], 0.5))
        for pol, ta, tu, kw in [('oracle', tau_flat, None, {}), ('naive', tau_flat, None, {}),
                                ('guarded', tau_flat, tau_med, {}), ('confirm', tau_flat, None, {}),
                                ('aware', tau, tup, dict(L_lock=int(sel['L'])))]:
            if (name, pol) in done:
                continue
            t0 = time.time()
            for s_, d_cm, _ in D.test_files():
                v = __import__('dfv2.features', fromlist=['x']).PacketView(D.test_capture(s_, d_cm))
                r = CL.simulate(v, sc, ta, tu, pol, **kw)
                rows.append(dict(method=name, far_target=0.01, policy=pol, scen=s_, dist=d_cm, q_u=sel['q_u'], L=sel['L'], **r))
            print(name, pol, f'{time.time() - t0:.0f}s', flush=True)
            pd.DataFrame(rows).to_csv(out, index=False)


CL_OUT = 'closedloop.csv'
if __name__ == '__main__':
    if sys.argv[1] in ('attacks_v3', 'hardware_v3'):
        SCORER_METHODS = ['dfm4', 'dfm4_noaca', 'dfm3_csi', 'mlp_ctx_aca', 'mlp_ctx', 'cnn']
        ATK_OUT, HW_OUT = 'attacks_v3.csv', 'hardware_v3.csv'
        (run_attacks if sys.argv[1] == 'attacks_v3' else run_hardware)()
    elif sys.argv[1] == 'ablation_power':
        SCORER_METHODS = ['dfm4', 'dfm3', 'dfm4_noaca', 'dfm3_csi', 'dfm4_concat', 'dfm4_film', 'dfm4_norel', 'dfm4_diff',
                          'dfm4_nodense', 'dfm4_std']
        N_SEEDS, ATTACKS, ATK_OUT, EXTRA = 3, ['clean', 'power'], 'ablation_power.csv', False
        run_attacks()
    elif sys.argv[1] == 'closedloop_v3':
        run_closedloop_v3()
    elif sys.argv[1] == 'closedloop_v4':
        run_closedloop_v4(sys.argv[2].split(','))
    elif sys.argv[1] == 'agethr':
        run_closedloop_agethr()
    elif sys.argv[1] == 'confirm':
        POLICIES, CL_OUT = ['confirm'], 'closedloop_confirm.csv'
        run_closedloop()
    else:
        {'attacks': run_attacks, 'hardware': run_hardware, 'closedloop': run_closedloop}[sys.argv[1]]()
