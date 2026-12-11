"""v26 (round-3 review P2-5, round-4 P2-1/P2-2): one command that recomputes every cell of Tables 4, 5, 6 and 9 of the
manuscript from the shipped per-frame scores and compares it with the typeset table.

    python3 recompute_tables_v26.py            # prints each recomputed table and its deviation from the paper

Inputs (all shipped in the package; no dataset, no training, no GPU):
  res/scores/HY/<detector>_s<seed>.npz   per-seed scores of every test pair ('short|<capture>', 'mixed|<capture>')
  res/repro_v26/labels.npz               labels of both protocols (export_labels_v26.py)
  res/security/eqfar/<detector>.npz      five-seed ensemble scores per capture: clean, under C2* ('adapt') and the
                                         certified lower score ('sc'), as written by floor_v5.py / mono_eval_v21.py /
                                         ibp_eval_v26.py
  res/security/sigattack/<detector>_phys.npz   ensemble scores under the signal-level attack (sigattack_v7.py)
  res/security/sigattack/timing_bounds_v26.npz per-pair continuous-age lower bounds (cert_ibp_v9.py, SAVE=1)
  res/security/sigattack/noisefloor_v8.json, cert_ibp_v9.json   Monte-Carlo over-the-air rows of Table 9 (their
                                         per-draw counts are not shipped; these four rows are read, not recomputed)
  res/ckpt/HY/<detector>_s0.pt           parameter counts only
Rounding follows the paper. A cell 'agrees' if it is equal after rounding; the script prints every disagreement."""
import json, os, re, sys
import numpy as np
W = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, W)
from sklearn.metrics import roc_auc_score, roc_curve
PAPER = os.environ.get('PAPER', f'{W}/paper_v19/tables')
LAB = np.load(f'{W}/res/repro_v26/labels.npz')
CAPS = sorted({k.split('|')[1] for k in LAB.files})   # string order, as in every evaluation script
SC = f'{W}/res/scores/HY'; EQ = f'{W}/res/security/eqfar'; SG = f'{W}/res/security/sigattack'


def auc(y, s):
    return float(roc_auc_score(y, s))


def eer(y, s):
    fpr, tpr, _ = roc_curve(y, s); fnr = 1 - tpr; i = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[i] + fnr[i]) / 2)


def conformal_thr(L, a):
    n = len(L); k = int(np.ceil((n + 1) * (1 - a)))
    return np.inf if k > n else np.sort(L)[k - 1]


def cross_auc(si, sl):
    L = np.sort(sl); gt = np.searchsorted(L, si, side='left').sum(); ge = np.searchsorted(L, si, side='right').sum()
    return 0.5 * (gt + ge) / (len(si) * len(sl))


def seeds(name):
    fs = sorted(f for f in os.listdir(SC) if re.fullmatch(rf'{re.escape(name)}_s\d+\.npz', f))
    return [np.load(f'{SC}/{f}') for f in fs]


def loco(clean, y, extra=(), alphas=(0.005, 0.01)):
    """Pooled LOCO detection: threshold of capture c = conformal quantile of the clean legitimate scores of the
    other captures. extra: further score dicts (attacked, certified) evaluated at the same thresholds."""
    out = {a: [0, 0] + [0] * len(extra) for a in alphas}
    for c in CAPS:
        L = np.concatenate([clean[g][y[g] == 0] for g in CAPS if g != c])
        for a in alphas:
            t = conformal_thr(L, a); imp = y[c] == 1
            out[a][0] += int((clean[c][imp] > t).sum()); out[a][1] += int(imp.sum())
            for j, e in enumerate(extra):
                out[a][2 + j] += int((e[c][imp] > t).sum())
    return {a: [v[0] / v[1]] + [x / v[1] for x in v[2:]] for a, v in out.items()}


def params(name):
    import torch
    f = f'{W}/res/ckpt/HY/{name}_s0.pt'
    if not os.path.isfile(f):
        return 0
    sd = torch.load(f, map_location='cpu')
    return int(sum(v.numel() for k, v in sd.items() if 'running_' not in k and 'num_batches' not in k))


def ens_eq(name):
    z = np.load(f'{EQ}/{name}.npz')
    return {k: {c: z[f'{c}|{k}'] for c in CAPS} for k in ('y', 'clean', 'adapt', 'sc') if f'{CAPS[0]}|{k}' in z.files}


# ------------------------------------------------------------------------------------------------ Table 4
T4 = [('Pearson', 'pearson'), ('NP, age-whitened', 'npw_age'), ('NeuralPred', 'neuralpred'), ('LiteNP-Net~', 'litenp'),
      ('LiteNP-Net, tuned', 'litenp_tuned'), ('CNN-Siamese~', 'cnn'), ('CNN-Siamese, tuned', 'cnn_tuned'),
      ('FCN-Siamese~', 'fcn'), ('FCN-Siamese, tuned', 'fcn_tuned'), ('Pair-MLP (CSI)', 'mlp'), ('DeltaFiLM-CSI', 'dfm3_csi'),
      ('Pair-MLP+ctx, conventional', 'mlp_ctx'), ('Pair-MLP+ctx, ACA', 'mlp_ctx_aca'), ('Pair-MLP+ctx, adv', 'mlp_ctx_adv'),
      ('\\textbf{DeltaFiLM}', 'dfm5'), ('DeltaFiLM-I', 'dfm2i'), ('\\textbf{Pair-MLP-C}', 'mlp6c'), ('\\textbf{DeltaFiLM-C}', 'dfm6c')]


def table4():
    ys = {c: LAB[f'short|{c}'] for c in CAPS}; ym = {c: LAB[f'mixed|{c}'] for c in CAPS}
    rows = {}
    for lab, m in T4:
        zs = seeds(m); per = []
        for z in zs:
            a = np.array([auc(ys[c], z[f'short|{c}']) for c in CAPS])
            q = np.array([auc(ys[c], z[f'short|{c}']) for c in CAPS if c.endswith('_3')])
            e = np.array([eer(ys[c], z[f'short|{c}']) for c in CAPS])
            x = np.mean([auc(ym[c], z[f'mixed|{c}']) for c in CAPS])
            per.append((a.mean(), a.min(), q.mean(), e.mean(), x))
        per = np.array(per)
        ens = {c: np.mean([z[f'short|{c}'] for z in zs], 0) for c in CAPS}
        pd_ = loco(ens, ys)
        rows[lab] = [per[:, 0].mean(), per[:, 0].std() if len(zs) > 1 else None, per[:, 1].mean(), per[:, 2].mean(),
                     100 * per[:, 3].mean(), 100 * pd_[0.005][0], 100 * pd_[0.01][0], per[:, 4].mean(), params(m)]
    fmt = lambda v, nd: (f'{v:.{nd}f}').lstrip('0') if v < 1 else f'{v:.{nd}f}'
    out = {}
    for lab, r in rows.items():
        out[lab] = [fmt(r[0], 4), None if r[1] is None else f'{r[1]:.4f}'.lstrip('0'), fmt(r[2], 3), fmt(r[3], 3),
                    f'{r[4]:.1f}', f'{r[5]:.1f}', f'{r[6]:.1f}', fmt(r[7], 4), f'{r[8]:,}']
    return out


def parse_list(path):
    out = []
    for line in open(path):
        if '&' not in line or line.lstrip().startswith(('Detector', '&', 'Target')):
            continue
        out.append([c.strip() for c in line.strip().rstrip('\\').split('&')][1:])
    return out


def parse_rows(path):
    rows = {}
    for line in open(path):
        if '&' not in line or line.lstrip().startswith(('Detector', '&', 'Target')):
            continue
        cells = [c.strip() for c in line.strip().rstrip('\\').split('&')]
        rows[cells[0]] = cells[1:]
    return rows


def clean_cell(c):
    c = re.sub(r'\\textbf\{([^}]*)\}', r'\1', c)
    return c.replace('$\\pm$', '±').replace('{,}', ',').strip()


def compare4(new):
    ref = parse_rows(f'{PAPER}/main_v19.tex'); bad = 0; n = 0
    for lab, cells in new.items():
        key = next(k for k in ref if k.startswith(lab) or lab in k)
        r = [clean_cell(c) for c in ref[key]]
        rmean, rsd = (r[0].split('±') + [None])[:2]
        got = [cells[0]] + ([cells[1]] if rsd else []) + cells[2:]
        want = [rmean] + ([rsd] if rsd else []) + r[1:]
        for g, w_ in zip(got, want):
            n += 1
            if g != w_:
                bad += 1; print(f'  Table 4 {key[:28]:28s}: recomputed {g} paper {w_}')
        print(f'{key[:34]:34s}', ' '.join(f'{c:>8s}' for c in got))
    print(f'Table 4: {n - bad}/{n} cells agree')


# ------------------------------------------------------------------------------------------------ Table 5
T5 = [('DeltaFiLM-CSI', 'dfm3_csi'), ('DeltaFiLM-I', 'dfm2i'), ('DeltaFiLM, conv.', 'dfm5_noaca'), ('DeltaFiLM', 'dfm5'),
      ('DeltaFiLM-C', 'dfm6c'), ('DeltaFiLM-C, late (ablation)', 'dfm6c_late'), ('DeltaFiLM-C, no state (ablation)', 'dfm6c_nofilm'),
      ('DeltaFiLM-M (alt.\\ cert.)', 'dfmM3'), ('DeltaFiLM-IBP (alt.\\ cert.)', 'dfmB'), ('DeltaFiLM-IBP, box (alt.\\ cert.)', 'dfmBe')]


def table5():
    ym = {c: LAB[f'mixed|{c}'] for c in CAPS}; out = {}
    for lab, m in T5:
        if not os.path.isfile(f'{EQ}/{m}.npz'):
            continue
        E = ens_eq(m); y = E['y']; zs = seeds(m)
        clean = np.mean([auc(y[c], E['clean'][c]) for c in CAPS])
        mixed = np.mean([np.mean([auc(ym[c], z[f'mixed|{c}']) for c in CAPS]) for z in zs])
        c2 = np.mean([auc(y[c], E['adapt'][c]) for c in CAPS])
        sg = None
        if os.path.isfile(f'{SG}/{m}_phys.npz'):
            P = np.load(f'{SG}/{m}_phys.npz'); sg = np.mean([auc(P[f'{c}|y'], P[f'{c}|phys']) for c in CAPS])
        F = np.mean([cross_auc(E['sc'][c][y[c] == 1], E['clean'][c][y[c] == 0]) for c in CAPS]) if 'sc' in E else None
        pd_ = loco(E['clean'], y, [E['adapt']])[0.01]
        f4 = lambda v: '--' if v is None else f'{v:.4f}'.lstrip('0')
        out[lab] = [f4(clean), f4(mixed), f4(c2), f4(sg), f'{100 * pd_[0]:.1f}', f'{100 * pd_[1]:.1f}', f4(F)]
    return out


def compare5(new):
    ref = parse_rows(f'{PAPER}/fusion_v26.tex' if os.path.isfile(f'{PAPER}/fusion_v26.tex') else f'{PAPER}/fusion_v21.tex')
    ref = {clean_cell(k): v for k, v in ref.items()}
    bad = n = 0
    for lab, cells in new.items():
        if lab not in ref:
            print(f'{lab:24s}', ' '.join(f'{c:>7s}' for c in cells), '(not in the typeset table)'); continue
        want = [clean_cell(c) for c in ref[lab][3:]]
        for g, w_ in zip(cells, want):
            n += 1
            if g != w_:
                bad += 1; print(f'  Table 5 {lab}: recomputed {g} paper {w_}')
        print(f'{lab:24s}', ' '.join(f'{c:>7s}' for c in cells))
    print(f'Table 5: {n - bad}/{n} cells agree')


# ------------------------------------------------------------------------------------------------ Table 6
# Certified AUC floors against C2* as the attacker's power range grows. The +-9 dB column (the evidence set E) is
# recomputed from the shipped per-pair certified scores. Wider ranges, the joint and CSI-ball-only IBP bounds and the
# external column are read from the saved runs (wide_env_v23.py, ibp_wide_v26.py, ibp_eval_v26.py, ext_*), whose
# per-pair bounds are not shipped, except the external floor of DeltaFiLM-C, recomputed from extval/streams.csv.
T6 = [('DeltaFiLM-C', 'dfm6c'), ('DeltaFiLM-M', 'dfmM3'), ('DeltaFiLM-IBP, box only', 'dfmBe'),
      ('DeltaFiLM-IBP, CSI + box', 'dfmB'), ('CSI ball and box', 'dfmB:joint'), ('CSI ball only', 'dfmB:ball')]


def table6():
    import csv
    j = lambda f: json.load(open(f'{W}/{f}')) if os.path.isfile(f'{W}/{f}') else {}
    W23, W26, I26 = j('res/wide_env_v23.json'), j('res/ibp_wide_v26.json'), j('res/ibp_v26.json')
    X23, X26 = j('res_ext/zenodo14212401_v23/summary.json'), j('res_ext/zenodo14212401_v26/summary.json')
    xmean = lambda S, m, k: (float(np.mean([v[k] for v in S[m]['per_stream'].values()]))
                             if m in S and 'per_stream' in S[m] else None)
    f4 = lambda v: '--' if v is None else ('none' if v == 'none' else f'{v:.4f}'.lstrip('0'))
    f3 = lambda v: '--' if v is None else f'{v:.3f}'.lstrip('0')
    out = {}
    for lab, key in T6:
        m, part = (key.split(':') + [None])[:2]
        if part is None:
            E = ens_eq(m); y = E['y']
            F9 = float(np.mean([cross_auc(E['sc'][c][y[c] == 1], E['clean'][c][y[c] == 0]) for c in CAPS]))
        if m == 'dfm6c':
            r = [x for x in csv.DictReader(open(f'{W}/res_ext/zenodo14212401/streams.csv'))
                 if x['arm'] == 'A' and x['proto'] == 'mixed' and x['method'] == 'dfm6c']
            ext = float(np.mean([float(x['cert_floor']) for x in r]))
            out[lab] = [f4(F9), f4(F9), f4(F9), f4(F9), f3(ext)]        # range-free: the same floor at every range
        elif m == 'dfmM3':
            w = W23.get(m, {})
            out[lab] = [f4(F9), f4(w.get('F_corner30')), f4(w.get('F_corner60')), f4(w.get('F_cornerinf')), f3(xmean(X23, m, 'floor'))]
        elif part is None:
            w = W26.get(m, {})
            out[lab] = [f4(F9), f4(w.get('F_pm30')), f4(w.get('F_pm60')), 'none', f3(xmean(X26, m, 'floor'))]
        elif part == 'joint':
            out[lab] = [f4(I26.get(m, {}).get('FJ')), '--', '--', 'none', f3(xmean(X26, m, 'floor_joint'))]
        else:
            out[lab] = [f4(I26.get(m, {}).get('FX')), '--', '--', '--', '--']
    return out


def compare6(new):
    f = f'{PAPER}/range_v26.tex'
    if not os.path.isfile(f):
        print('range_v26.tex not found'); return
    rows = [l for l in open(f).read().split('\\midrule')[1].split('\\bottomrule')[0].split('\\\\') if '&' in l]
    bad = n = 0
    for (lab, cells), row in zip(new.items(), rows):
        want = [clean_cell(c) for c in row.split('&')[2:]]
        for g, w_ in zip(cells, want):
            n += 1
            if g != w_:
                bad += 1; print(f'  Table 6 {lab}: recomputed {g} paper {w_}')
        print(f'{lab:26s}', ' '.join(f'{c:>7s}' for c in cells))
    print(f'Table 6: {n - bad}/{n} cells agree')


# ------------------------------------------------------------------------------------------------ Table 9
ALPHAS = [0.005, 0.01, 0.02, 0.05, 0.1]


def table8():
    E = ens_eq('dfm6c'); y = E['y']
    per = {}
    for c in CAPS:
        L = np.concatenate([E['clean'][g][y[g] == 0] for g in CAPS if g != c]); imp = y[c] == 1
        per[c] = [(int(imp.sum()), int((E['adapt'][c][imp] > t).sum()), int((E['sc'][c][imp] > t).sum()))
                  for t in (conformal_thr(L, a) for a in ALPHAS)]
    agg = lambda fs, i, j: sum(per[f][i][j] for f in fs) / sum(per[f][i][0] for f in fs)
    rows = {'measured detection under C2': [agg(CAPS, i, 1) for i in range(5)],
            'certified floor': [agg(CAPS, i, 2) for i in range(5)]}
    # one-sided 95% capture-bootstrap bound (2000 resamples, as eqfar_loco_v8.py: same generator and draw order)
    rng = np.random.default_rng(0); lcb = []
    for i in range(5):
        draws = [list(rng.choice(CAPS, len(CAPS))) for _ in range(2000)]
        lcb.append(float(np.quantile([agg(fs, i, 2) for fs in draws], 0.05)))
    rows['one-sided 95% bound, capture bootstrap'] = lcb
    tb = f'{SG}/timing_bounds_v26.npz'
    if os.path.isfile(tb):
        Tz = np.load(tb); T = {}
        for c in CAPS:
            L = np.concatenate([E['clean'][g][y[g] == 0] for g in CAPS if g != c])
            T[c] = Tz[c][:, None] > np.array([conformal_thr(L, a) for a in ALPHAS])[None, :]
        rows['timing, certified'] = np.concatenate([T[c] for c in CAPS]).mean(0).tolist()
        rng = np.random.default_rng(0); boots = []
        for _ in range(2000):
            fs = rng.choice(CAPS, len(CAPS)); boots.append(np.concatenate([T[c] for c in fs]).mean(0))
        rows['timing bound'] = np.quantile(np.array(boots), 0.05, axis=0).tolist()
    nf = json.load(open(f'{SG}/noisefloor_v8.json'))['dfm6c']; cj = json.load(open(f'{SG}/cert_ibp_v9.json'))['dfm6c|joint|A20|W1']
    mc = nf['mc_estimate'][0]   # tag 'fixed': measured ages
    rows['over-the-air power (measured ages), Monte-Carlo [read]'] = mc
    rows['over-the-air certified (95%): MC minus McDiarmid 0.5 points'] = [v - 0.005 for v in mc]
    rows['timing and over-the-air power, Monte-Carlo [read]'] = cj['mc_estimate']
    rows['timing and over-the-air certified (95%): MC minus 0.5 points'] = [v - 0.005 for v in cj['mc_estimate']]
    return {k: [f'{100 * v:.1f}' for v in vals] for k, vals in rows.items()}


def compare8(new):
    ref = [[clean_cell(c) for c in r] for r in parse_list(f'{PAPER}/cert_v8.tex')]
    ref = ref if 'timing, certified' in new else ref[:3] + ref[5:]
    bad = n = 0
    for (lab, cells), want in zip(new.items(), ref):
        for g, w_ in zip(cells, want):
            n += 1
            if g != w_:
                bad += 1; print(f'  Table 9 {lab}: recomputed {g} paper {w_}')
        print(f'{lab[:52]:52s}', ' '.join(f'{c:>5s}' for c in cells))
    print(f'Table 9: {n - bad}/{n} cells agree')


if __name__ == '__main__':
    print('== Table 4 (main comparison)'); compare4(table4())
    print('\n== Table 5 (fusion rule)'); compare5(table5())
    print('\n== Table 6 (certified floors against the power range)'); compare6(table6())
    print('\n== Table 9 (certificates)'); compare8(table8())
