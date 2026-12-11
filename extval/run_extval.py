"""Pre-registered external validation runner (extval/PROTOCOL.md).

  python run_extval.py --data <root of the external CSV files> --tag <name> [--arms A,B]
  python run_extval.py --selftest

Arm A applies the frozen HY checkpoints unchanged; Arm B re-trains the frozen recipes on external train groups.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
sys.path.insert(0, WORK)
sys.path.insert(0, HERE)
import torch  # noqa: E402

torch.set_num_threads(int(os.environ.get('NTH', '4')))
from scipy.stats import wilcoxon  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from dfv2 import classical as C, dataset as DS, features as F, metrics as Mx, models as M, pairs as P, train as T  # noqa: E402
import load_multitx as L  # noqa: E402

CFG = json.load(open(os.path.join(WORK, 'final_config.json')))
CK = os.path.join(WORK, 'res', 'ckpt', 'HY')
METHODS = ['pearson', 'cnn', 'dfm3_csi', 'mlp_ctx', 'mlp_ctx_aca', 'dfm5', 'dfm2i', 'dfm6c']
LABEL = {'pearson': 'Pearson', 'cnn': 'CNN-Siamese', 'dfm3_csi': 'DeltaFiLM-CSI', 'mlp_ctx': 'Pair-MLP+ctx',
         'mlp_ctx_aca': 'Pair-MLP+ctx (ACA)', 'dfm5': 'DeltaFiLM (ACA)', 'dfm2i': 'DeltaFiLM-I', 'dfm6c': 'DeltaFiLM-C'}
POWER_FREE = {'pearson', 'cnn', 'dfm3_csi', 'dfm2i'}  # scores do not depend on attacker-controlled power evidence
PROTOS = {'mixed': (5.0, 100.0, 12), 'short': (5.0, 15.0, 12), 'wide': (5.0, 400.0, 40)}
FARS = (0.01, 0.05)
CAP, MIN_PAIRS = 5000, 50


# ----------------------------------------------------------------------------------------------- models
def load_model(m, seed, ck=CK):
    spec = CFG['methods'][m]
    kw = dict(spec.get('kw', {}))
    if spec['arch'] in ('deltafilm', 'mlp', 'certfilm', 'certmlp') and spec.get('ctx') is not None:
        kw['cdim'] = len(spec['ctx'])
    model = M.build(spec['arch'], **kw)
    model.load_state_dict(torch.load(os.path.join(ck, f'{m}_s{seed}.pt')))
    model.eval()
    return model, spec.get('ctx')


def ens_score(obj, d):
    if obj is None:
        return C.pearson(d)
    return np.mean([T.predict(m, d, c) for m, c in obj], 0)


@torch.no_grad()
def ens_adaptive(obj, d, K=64, seed=0, chunk=400):
    """C2*: per impostor row, the power evidence minimising the ENSEMBLE score (K legit candidates + -9..9 dB grid)."""
    s = ens_score(obj, d).copy()
    if obj is None:
        return s
    rng = np.random.default_rng(seed)
    leg, att = np.where(d['y'] == 0)[0], np.where(d['y'] == 1)[0]
    if len(leg) == 0 or len(att) == 0:
        return s
    pick = leg if len(leg) <= K else leg[rng.choice(len(leg), K, replace=False)]
    cand = np.stack([d['ctx'][pick, 2] - d['ctx'][pick, 1], d['ctx'][pick, 3], d['ctx'][pick, 4]], 1)
    g = np.arange(-9, 10, 1.0)
    cand = np.concatenate([cand, np.stack([g / 10.0, g / 3.0, np.abs(g) / 3.0], 1)], 0).astype(np.float32)
    nc = len(cand)
    for i0 in range(0, len(att), chunk):
        rows = att[i0:i0 + chunk]
        big = {k: np.repeat(d[k][rows], nc, 0) for k in ('xr', 'xp', 'ctx', 'y')}
        c = big['ctx']
        cc = np.tile(cand, (len(rows), 1))
        c[:, 2] = c[:, 1] + cc[:, 0]
        c[:, 3] = cc[:, 1]
        c[:, 4] = cc[:, 2]
        s[rows] = ens_score(obj, big).reshape(len(rows), nc).min(1)
    return s


def ens_cert_floor(obj, d):
    sc, ph = zip(*[T.cert_parts(m, d, c) for m, c in obj])
    sc, S = np.mean(sc, 0), np.mean(sc, 0) + np.mean(ph, 0)
    I, Lg = sc[d['y'] == 1], np.sort(S[d['y'] == 0])
    gt = np.searchsorted(Lg, I, side='left').sum()
    ge = np.searchsorted(Lg, I, side='right').sum()
    return 0.5 * (gt + ge) / (len(I) * len(Lg))


# ----------------------------------------------------------------------------------------------- data
def build_packs(caps, proto):
    gmin, gmax, K = PROTOS[proto]
    out = {}
    for cap in caps:
        v = F.PacketView(cap)
        pr = P.gap_matched(cap, gmin, gmax, K, seed=0, max_per_class=CAP)
        if (pr['y'] == 1).sum() < MIN_PAIRS or (pr['y'] == 0).sum() < MIN_PAIRS:
            continue
        out[cap.name] = DS._pack(v, pr, 0, cap.name)
    return out


def split_groups(groups):
    g = sorted(set(groups))
    n = len(g)
    if n < 3:
        return None
    perm = [g[i] for i in np.random.default_rng(0).permutation(n)]
    nt, nv = max(1, round(0.2 * n)), max(1, round(0.2 * n))
    return {'test': set(perm[:nt]), 'val': set(perm[nt:nt + nv]), 'train': set(perm[nt + nv:])}


def build_train_val_ext(caps, seed=0, ratio=2.0, lag_ms=(1000.0, 5000.0), max_pos=12000):
    """External analogue of dfv2.dataset.build_train_val(regime='HY') over a list of merged streams."""
    tr, va_real, va_sur = [], [], []
    for si, cap in enumerate(caps):
        v = F.PacketView(cap)
        mtr, mva = P.time_block_mask(cap, 0.0, 0.75), P.time_block_mask(cap, 0.75, 1.0)
        pr = P.gap_matched(cap, DS.AGE_MIN, DS.AGE_MAX, DS.K_REF, seed=seed, ratio=1.0, probe_mask=mva, ref_mask=mva)
        va_real.append(DS._pack(v, pr, si % 100, cap.name))
        pr = P.gap_matched(cap, DS.AGE_MIN, DS.AGE_MAX, DS.K_REF, seed=seed, ratio=ratio, probe_mask=mtr, ref_mask=mtr)
        tr.append(DS._pack(v, pr, si % 100, cap.name))
        pos = P.legit_pairs(cap, DS.AGE_MIN, DS.AGE_MAX, DS.K_REF, mask=mtr)
        rng = np.random.default_rng(seed + si)
        if len(pos['y']) > max_pos:
            k = np.sort(rng.choice(len(pos['y']), max_pos, replace=False))
            pos = {kk: vv[k] for kk, vv in pos.items()}
        if len(pos['y']):
            neg = P.surrogate_pairs(cap, len(pos['y']), lag_ms, age_pool=pos['age_ms'], seed=seed + si, mask=mtr)
            tr.append(DS._pack(v, P.concat(pos, neg), si % 100, cap.name))
        posv = P.legit_pairs(cap, DS.AGE_MIN, DS.AGE_MAX, DS.K_REF, mask=mva)
        if len(posv['y']) > 3000:
            k = np.sort(np.random.default_rng(seed + 100 + si).choice(len(posv['y']), 3000, replace=False))
            posv = {kk: vv[k] for kk, vv in posv.items()}
        if len(posv['y']):
            negv = P.surrogate_pairs(cap, len(posv['y']), lag_ms, age_pool=posv['age_ms'], seed=seed + 200 + si, mask=mva)
            va_sur.append(DS._pack(v, P.concat(posv, negv), si % 100, cap.name))
    return DS.cat(tr), DS.cat(va_real), DS.cat(va_sur)


def train_ext(m, tr, sel, seed, ck):
    spec = dict(CFG['methods'][m])
    if os.environ.get('EXTVAL_SMOKE'):  # pipeline smoke test only; never used for reported numbers
        spec.update(epochs=1, max_steps=3, patience=1)
    model, info = T.fit(spec['arch'], spec.get('kw', {}), tr, sel, ctx_cols=spec.get('ctx'), seed=seed,
                        lr=spec.get('lr', 1e-3), loss=spec.get('loss', 'bce'), noise=spec.get('noise', 0.0),
                        epochs=spec.get('epochs', 40), patience=spec.get('patience', 6),
                        max_steps_per_epoch=spec.get('max_steps'), forge_p=spec.get('forge_p', 0.0),
                        robust_select=spec.get('robust', False), forge_worst=spec.get('worst', 0),
                        aux_csi=spec.get('aux', 0.0))
    os.makedirs(ck, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(ck, f'{m}_s{seed}.pt'))
    return model, spec.get('ctx')


# ----------------------------------------------------------------------------------------------- evaluation
_VS = {}


def transferred_thresholds(models, proto):
    """T1: the paper's thresholds (legitimate surrogate-validation pairs of the ORIGINAL training captures)."""
    if 'vs' not in _VS:
        _VS['vs'] = DS.build_train_val('HY', seed=0)[2]
    vs = _VS['vs']
    hi = 15 if proto == 'short' else (100.01 if proto == 'mixed' else 400.01)
    m = (vs['y'] == 0) & (vs['age'] < hi)
    sub = {k: v[m] for k, v in vs.items()}
    return {n: {far: Mx.threshold_for_far(ens_score(o, sub), far) for far in FARS} for n, o in models.items()}


def evaluate(models, packs, groups, arm, proto, thr_t1=None):
    rows, legit = [], {}
    scores = {}
    for name, d in packs.items():
        for n, o in models.items():
            s = ens_score(o, d)
            sa = s if n in POWER_FREE else ens_adaptive(o, d)
            scores[(name, n)] = (s, sa)
            legit.setdefault(n, []).append((groups[name], s[d['y'] == 0]))
    for name, d in packs.items():
        y = d['y']
        for n, o in models.items():
            s, sa = scores[(name, n)]
            other = np.concatenate([x for g, x in legit[n] if g != groups[name]] or [np.zeros(0)])
            r = dict(arm=arm, proto=proto, stream=name, group=groups[name], method=n, n_leg=int((y == 0).sum()),
                     n_imp=int((y == 1).sum()), auc=roc_auc_score(y, s), auc_c2=roc_auc_score(y, sa))
            for far in FARS:
                if len(other):
                    t2 = Mx.threshold_for_far(other, far)
                    r[f'pd_t2_{far}'] = float((s[y == 1] > t2).mean())
                    r[f'pd_c2_t2_{far}'] = float((sa[y == 1] > t2).mean())
                    r[f'far_t2_{far}'] = float((s[y == 0] > t2).mean())
                if thr_t1 is not None:
                    t1 = thr_t1[n][far]
                    r[f'pd_t1_{far}'] = float((s[y == 1] > t1).mean())
                    r[f'far_t1_{far}'] = float((s[y == 0] > t1).mean())
            if n == 'dfm6c':
                r['cert_floor'] = ens_cert_floor(o, d)
            rows.append(r)
    return rows


def boot_ci(df, col, B=10000):
    g = df.groupby('group')[col].apply(list)
    keys = list(g.index)
    rng = np.random.default_rng(0)
    vals = []
    for _ in range(B):
        pick = rng.choice(len(keys), len(keys), replace=True)
        vals.append(np.mean(np.concatenate([g[keys[i]] for i in pick])))
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def summarise(df, out):
    summ, tests = [], {}
    for (arm, proto), dd in df.groupby(['arm', 'proto']):
        for n, dm in dd.groupby('method'):
            r = dict(arm=arm, proto=proto, method=LABEL[n], streams=len(dm))
            for col in [c for c in dm.columns if c.startswith(('auc', 'pd_', 'far_', 'cert'))]:
                if dm[col].notna().all():
                    r[col] = dm[col].mean()
                    if col in ('auc', 'auc_c2', 'cert_floor', 'pd_t2_0.01'):
                        r[col + '_ci'] = boot_ci(dm, col)
            summ.append(r)
        piv = {c: dd.pivot_table(index='stream', columns='method', values=c) for c in ('auc', 'auc_c2')}
        res, ps = {}, []
        for c in ('auc', 'auc_c2'):
            for n in METHODS:
                if n == 'dfm6c' or n not in piv[c].columns or 'dfm6c' not in piv[c].columns:
                    continue
                a, b = piv[c]['dfm6c'], piv[c][n]
                try:
                    p = float(wilcoxon(a, b).pvalue)
                except ValueError:
                    p = 1.0
                res[f'{c}|dfm6c_vs_{n}'] = dict(diff=float((a - b).mean()), p=p, wins=int((a > b).sum()), n=len(a))
                ps.append((f'{c}|dfm6c_vs_{n}', p))
        for c in ('auc', 'auc_c2'):  # Holm over the seven comparisons of each metric
            fam = sorted([(k, p) for k, p in ps if k.startswith(c + '|')], key=lambda x: x[1])
            m = len(fam)
            run = 0.0
            for i, (k, p) in enumerate(fam):
                run = max(run, min(1.0, (m - i) * p))
                res[k]['p_holm'] = run
        hyp = {}
        sm = {x['method']: x for x in summ if x['arm'] == arm and x['proto'] == proto}
        if 'DeltaFiLM-C' in sm:
            c = sm['DeltaFiLM-C']
            hyp['H1'] = bool(all(c['auc_c2'] > sm[LABEL[n]]['auc_c2'] for n in ('mlp_ctx', 'mlp_ctx_aca', 'dfm5') if LABEL[n] in sm))
            hyp['H2'] = bool(all(c.get('cert_floor', 0) > sm[LABEL[n]]['auc'] for n in ('cnn', 'pearson') if LABEL[n] in sm))
            hyp['H3'] = bool(c['auc'] >= sm['DeltaFiLM-I']['auc'] - 0.01) if 'DeltaFiLM-I' in sm else None
        tests[f'{arm}|{proto}'] = dict(wilcoxon=res, hypotheses=hyp)
    pd.DataFrame(summ).to_csv(os.path.join(out, 'summary.csv'), index=False)
    json.dump(tests, open(os.path.join(out, 'tests.json'), 'w'), indent=1)
    return summ, tests


def main(root, tag, arms):
    out = os.path.join(WORK, 'res_ext', tag)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    recs, counts = L.load_recordings(root)
    caps, groups = [], {}
    for r in recs:
        for c in L.streams(r):
            caps.append(c)
            groups[c.name] = r['group']
    counts = dict(counts, streams=len(caps), groups=len(set(groups.values())))
    print('counts', counts, flush=True)
    sp = split_groups(groups.values())
    rows = []
    models = {n: (None if n == 'pearson' else [load_model(n, k) for k in range(5)]) for n in METHODS}
    for proto in ('mixed', 'short'):
        packs = build_packs(caps, proto)
        counts[f'pairs_{proto}'] = {k: [int((v['y'] == 0).sum()), int((v['y'] == 1).sum())] for k, v in packs.items()}
        if proto == 'mixed':
            low = [c for c in caps if c.name not in packs]
            if low:
                packs.update(build_packs(low, 'wide'))
        if 'A' in arms:
            thr = transferred_thresholds(models, proto)
            rows += evaluate(models, packs, groups, 'A', proto, thr)
            if sp is not None:
                rows += evaluate(models, {k: v for k, v in packs.items() if groups[k] in sp['test']}, groups, 'A_test', proto, thr)
        if 'B' in arms and sp is not None and proto == 'mixed':
            trc = [c for c in caps if groups[c.name] in sp['train']]
            vac = [c for c in caps if groups[c.name] in sp['val']]
            tr, _, _ = build_train_val_ext(trc)
            _, va_real, vs = build_train_val_ext(vac)
            mb = {'pearson': None}
            for n in METHODS[1:]:
                mb[n] = [train_ext(n, tr, vs, s, os.path.join(out, 'ckpt_B')) for s in range(3)]
            rows += evaluate(mb, {k: v for k, v in packs.items() if groups[k] in sp['test']}, groups, 'B', proto)
        pd.DataFrame(rows).to_csv(os.path.join(out, 'streams.csv'), index=False)
    counts['arm_B'] = 'run' if (sp is not None and 'B' in arms) else 'not run (fewer than 3 groups)' if sp is None else 'not requested'
    counts['split'] = {k: sorted(v) for k, v in sp.items()} if sp else None
    json.dump(counts, open(os.path.join(out, 'counts.json'), 'w'), indent=1, default=str)
    summarise(pd.DataFrame(rows), out)
    if not os.path.isfile(os.path.join(out, 'deviations.md')):
        open(os.path.join(out, 'deviations.md'), 'w').write('')
    print(f'done in {time.time() - t0:.0f}s ->', out)


# ----------------------------------------------------------------------------------------------- self-test
def selftest():
    """Loader/stream identity check on two ORIGINAL test captures rewritten in a generic CSV schema."""
    import csv
    import tempfile
    from dfv2 import data as D
    tmp = tempfile.mkdtemp()
    ok = True
    for s, dcm in ((2, 12), (4, 36)):
        src = os.path.join(D.TEST_DIR, f'scenario{s}_{dcm}cm.csv')
        ref = D.load_capture(src, dedup=False)
        sub = os.path.join(tmp, f'room{s}')
        os.makedirs(sub, exist_ok=True)
        with open(src, encoding='utf-8', errors='replace') as fh, open(os.path.join(sub, 'rec.csv'), 'w', newline='') as fo:
            w = csv.writer(fo)
            w.writerow(['mac', 'local_timestamp', 'rssi', 'noise_floor', 'csi_data'])
            for line in fh:
                p = line.rstrip('\r\n').split(',')
                if len(p) < 28 or p[2] not in (D.BOB, D.MAL) or D._parse_csi(p[26]) is None:
                    continue
                w.writerow([p[2], p[19], p[4], p[15], p[26]])
        recs, cnt = L.load_recordings(tmp if s == 4 else sub, dedup=False)
        rec = [r for r in recs if r['name'].startswith(f'room{s}') or len(recs) == 1][0]
        tb, cb, rb, nb = rec['tx'][D.BOB]
        eq = (np.array_equal(cb, ref.csi[~ref.is_mal]) and np.allclose(tb, ref.t_us[~ref.is_mal])
              and np.array_equal(rb, ref.rssi[~ref.is_mal]) and np.array_equal(nb, ref.noise[~ref.is_mal]))
        st = [c for c in L.streams(rec) if c.name.endswith(f'{D.BOB}->{D.MAL}')][0]
        lo, hi = max(ref.t_us[~ref.is_mal][0], ref.t_us[ref.is_mal][0]), min(ref.t_us[~ref.is_mal][-1], ref.t_us[ref.is_mal][-1])
        keep = (ref.t_us >= lo) & (ref.t_us <= hi)
        o = np.argsort(ref.t_us[keep], kind='stable')
        refc = D.Capture('ref', ref.is_mal[keep][o], ref.t_us[keep][o], ref.csi[keep][o], ref.rssi[keep][o], ref.noise[keep][o], {})
        pa = build_packs([st], 'mixed')[st.name]
        pb = build_packs([refc], 'mixed')['ref']
        models = {n: (None if n == 'pearson' else [load_model(n, k) for k in range(5)]) for n in ('pearson', 'dfm2i', 'dfm6c')}
        same = all(np.isclose(roc_auc_score(pa['y'], ens_score(o_, pa)), roc_auc_score(pb['y'], ens_score(o_, pb)))
                   for o_ in models.values())
        groups_found = sorted({r['group'] for r in recs})
        print(f'S{s} {dcm}cm: arrays identical={eq}, AUC identical={same}, groups={groups_found}, counts={dict(cnt)}')
        ok &= eq and same
    print('SELFTEST', 'PASS' if ok else 'FAIL')
    return ok


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data')
    ap.add_argument('--tag', default='multitx')
    ap.add_argument('--arms', default='A,B')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    main(a.data, a.tag, a.arms.split(','))
