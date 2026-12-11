"""v4 LaTeX tables, generated from result files only (no hand-typed numbers). Usage: python tables_v4.py"""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/work')

T = '/home/claude/work/res/tables/HY'
SEC = '/home/claude/work/res/security'
OUT = '/home/claude/work/paper/tables'
SUP = '/home/claude/work/paper/supp_tables'
os.makedirs(OUT, exist_ok=True); os.makedirs(SUP, exist_ok=True)
NAME = {'dfm5': r'\textbf{DeltaFiLM (ours)}', 'dfm6c': r'\textbf{DeltaFiLM-C (ours)}', 'mlp6c': r'\textbf{Pair-MLP-C (ours)}',
        'dfm5c': 'DeltaFiLM-C, no aux.\\ loss', 'dfm3_csi': 'DeltaFiLM-CSI (ours)',
        'mlp_ctx_adv': 'Pair-MLP+ctx, adv.\\ ACA (ours)', 'mlp_ctx_aca': 'Pair-MLP+ctx, ACA (ours)', 'mlp_ctx': 'Pair-MLP+ctx',
        'gbdt_ctx_aca': 'GBDT+ctx, ACA (ours)', 'gbdt_ctx': 'GBDT+ctx~\\cite{ke2017lightgbm}',
        'gbdt_csi': 'GBDT (CSI)~\\cite{ke2017lightgbm}', 'mlp': 'Pair-MLP (CSI)',
        'cnn': 'CNN-Siamese~\\cite{guo2025synthetic}', 'fcn': 'FCN-Siamese~\\cite{zhang2025sliding}',
        'litenp': 'LiteNP-Net~\\cite{guo2026litenp}', 'pearson': 'Pearson~\\cite{liu2018finegrained}',
        'euclid': 'NP (Euclidean)~\\cite{xiao2008timevariant}', 'npw': 'NP (whitened)', 'npw_age': 'NP (age-whitened)',
        'linpred': 'LinPred~\\cite{guo2026consecutive,cheng2026apeg}', 'neuralpred': 'NeuralPred~\\cite{guo2026consecutive,cheng2026apeg}'}
GROUPS = [('Training-free statistics', ['pearson', 'euclid', 'npw', 'npw_age']),
          ('Channel-prediction PLA (reference-aging compensation)', ['linpred', 'neuralpred']),
          ('Learned, CSI only', ['litenp', 'cnn', 'fcn', 'mlp', 'gbdt_csi', 'dfm3_csi']),
          ('Learned, CSI + context, conventional training', ['gbdt_ctx', 'mlp_ctx']),
          ('Proposed capability-aware training (ACA: random forging; adv.\\ ACA: Algorithm~2)', ['gbdt_ctx_aca', 'mlp_ctx_aca', 'mlp_ctx_adv', 'dfm5']),
          ('Proposed certified fusion (adv.\\ ACA + auxiliary CSI loss)', ['dfm6c', 'mlp6c'])]
P0 = json.load(open('/home/claude/work/res/params.json'))
PARAMS = {**P0, 'pearson': 0, 'euclid': 0, 'npw': 0, 'npw_age': 0, 'linpred': 0}


def f3(x):
    return f'{x:.3f}'.lstrip('0') if abs(x) < 1 else f'{x:.3f}'


def f4(x):
    return f'{x:.4f}'.lstrip('0') if abs(x) < 1 else f'{x:.4f}'


def pct(x):
    return f'{100 * x:.1f}'


def best_mask(vals, higher=True, nd=4):
    v = np.round(np.array(vals, float), nd)
    b = np.nanmax(v) if higher else np.nanmin(v)
    return [x == b for x in v]


def B(s, flag):
    return r'\textbf{%s}' % s if flag else s


def main_table():
    df = pd.read_csv(f'{T}/main_short_seeds.csv').set_index('method')
    present = [m for _, ms in GROUPS for m in ms if m in df.index]
    bm = {k: dict(zip(present, best_mask([df.loc[m, k] for m in present], hi, nd)))
          for k, hi, nd in [('auc', True, 4), ('auc_min', True, 3), ('auc_q', True, 3), ('eer', False, 3), ('pd1', True, 3),
                            ('pd5', True, 3), ('pdroc1', True, 3)]}
    L = [r'\begin{tabular}{l c c c c c c c r}', r'\toprule',
         r' & \multicolumn{3}{c}{AUC} & EER & \multicolumn{2}{c}{$P_D$\,(\%) / achieved FAR\,(\%)} & ROC-der. & \\',
         r'\cmidrule(lr){2-4}\cmidrule(lr){6-7}',
         r'Method & mean$\pm$sd & min & $0.25\lambda_0$ & (\%) & target 1\% & target 5\% & $P_D$@1\% & Params\\', r'\midrule']
    for g, ms in GROUPS:
        ms = [m for m in ms if m in df.index]
        L.append(r'\multicolumn{9}{l}{\emph{%s}}\\' % g)
        for m in ms:
            r = df.loc[m]
            sd = f'$\\pm${r.auc_sd:.4f}'.replace('0.', '.') if r.n_seeds > 1 else ''
            L.append(' & '.join([NAME[m], B(f4(r.auc), bm['auc'][m]) + sd, B(f3(r.auc_min), bm['auc_min'][m]),
                                 B(f3(r.auc_q), bm['auc_q'][m]), B(pct(r.eer), bm['eer'][m]),
                                 B(pct(r.pd1), bm['pd1'][m]) + f' / {pct(r.far1)}', B(pct(r.pd5), bm['pd5'][m]) + f' / {pct(r.far5)}',
                                 B(pct(r.pdroc1), bm['pdroc1'][m]), f'{PARAMS.get(m, 0):,}']) + r'\\')
        L.append(r'\midrule')
    L[-1] = r'\bottomrule'
    L.append(r'\end{tabular}')
    open(f'{OUT}/main.tex', 'w').write('\n'.join(L))


def compact_table():
    e = pd.read_csv(f'{T}/main_short_ensemble.csv').set_index('method')
    s = pd.read_csv(f'{T}/main_short_seeds.csv').set_index('method')
    x = pd.read_csv(f'{T}/main_mixed_seeds.csv').set_index('method')
    lg = pd.read_csv(f'{T}/main_legacy_seeds.csv').set_index('method')
    rows = ['cnn', 'fcn', 'neuralpred', 'dfm3_csi', 'mlp_ctx', 'gbdt_ctx_aca', 'mlp_ctx_aca', 'mlp_ctx_adv', 'dfm5', 'dfm6c', 'mlp6c']
    rows = [m for m in rows if m in s.index]
    bm = {}
    for key, src, hi in [('eauc', e, True), ('epd', e, True), ('spd1', s, True), ('sfar5', s, False), ('xauc', x, True), ('lauc', lg, True)]:
        col = {'eauc': 'auc', 'epd': 'pd1', 'spd1': 'pdS1', 'sfar5': 'farS5', 'xauc': 'auc', 'lauc': 'auc'}[key]
        vals = [src.loc[m, col] if m in src.index else np.nan for m in rows]
        if key == 'sfar5':
            vals = [abs(v - 0.05) for v in vals]
        bm[key] = dict(zip(rows, best_mask(vals, hi, 4)))
    L = [r'\begin{tabular}{l cc cc c c}', r'\toprule',
         r' & \multicolumn{2}{c}{Ensemble ($\Pshort$)} & \multicolumn{2}{c}{Session calibration ($\Pshort$)} & $\Pmixed$ & $\Pleg$\\',
         r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}',
         r'Method & AUC & $P_D$/FAR @1\% & $P_D$/FAR @1\% & $P_D$/FAR @5\% & AUC & AUC\\', r'\midrule']
    for m in rows:
        ee = e.loc[m] if m in e.index else None
        ss, xx = s.loc[m], x.loc[m]
        lv = f3(lg.loc[m, 'auc']) if m in lg.index else '--'
        L.append(' & '.join([NAME[m], B(f4(ee.auc), bm['eauc'][m]) if ee is not None else '--',
                             (B(pct(ee.pd1), bm['epd'][m]) + f'/{pct(ee.far1)}') if ee is not None else '--',
                             B(pct(ss.pdS1), bm['spd1'][m]) + f'/{pct(ss.farS1)}',
                             f'{pct(ss.pdS5)}/' + B(pct(ss.farS5), bm['sfar5'][m]),
                             B(f4(xx.auc), bm['xauc'][m]), B(lv, bm['lauc'][m]) if lv != '--' else lv]) + r'\\')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{OUT}/compact.tex', 'w').write('\n'.join(L))


SEC_ROWS = ['pearson', 'cnn', 'dfm3_csi', 'gbdt_ctx', 'mlp_ctx', 'dfm5_noaca', 'gbdt_ctx_aca', 'mlp_ctx_aca', 'dfm5_randaca',
            'mlp_ctx_adv', 'dfm5', 'dfm5c', 'dfm6c', 'mlp6c']
SEC_NAME = {**NAME, 'dfm5_noaca': 'DeltaFiLM, std.\\ training (abl.)', 'dfm5_randaca': 'DeltaFiLM, ACA (abl.)', 'dfm5c': 'DeltaFiLM-C, no aux.\\ loss (abl.)',
            'gbdt_ctx': 'GBDT+ctx', 'mlp_ctx': 'Pair-MLP+ctx', 'mlp_ctx_aca': 'Pair-MLP+ctx, ACA', 'gbdt_ctx_aca': 'GBDT+ctx, ACA',
            'mlp_ctx_adv': 'Pair-MLP+ctx, adv.\\ ACA', 'dfm5': 'DeltaFiLM', 'dfm6c': 'DeltaFiLM-C', 'mlp6c': 'Pair-MLP-C'}


def attack_table():
    d = pd.read_csv(f'{SEC}/attacks_v4.csv')
    cols = [('clean', 'clean'), ('power_rand', 'C2'), ('power_adapt', 'C2$^\\star$'), ('shape1', 'C4'),
            ('adapt+shape1', 'C2$^\\star$+C4'), ('nearfield', 'C1'), ('timing', 'C3$^\\dagger$'), ('joint', 'C1--C4$^\\dagger$')]
    vals = {}
    for m in SEC_ROWS:
        r = d[d.method == m].set_index('attack')
        if len(r) == 0:
            continue
        for a, _ in cols:
            if a in ('timing', 'joint'):
                rr = r[r.index.str.startswith(a + '_')].sort_values('pd5').iloc[0]
                vals[(m, a)] = (rr.auc, rr.pd5, int(rr.name.split('_')[1]))
            else:
                vals[(m, a)] = (r.loc[a, 'auc'], r.loc[a, 'pd5'], None)
    rows = [m for m in SEC_ROWS if (m, 'clean') in vals]
    best = {a: max(round(vals[(m, a)][0], 3) for m in rows) for a, _ in cols}
    L = [r'\begin{tabular}{l ' + 'c' * len(cols) + '}', r'\toprule',
         'Detector & ' + ' & '.join(c for _, c in cols) + r'\\', r'\midrule']
    for m in rows:
        cells = []
        for a, _ in cols:
            auc, p5, w = vals[(m, a)]
            s = f3(auc)
            s = r'\textbf{%s}' % s if round(auc, 3) == best[a] else s
            cells.append(f'{s} ({pct(p5)})' + (f'$^{{{w}}}$' if w is not None else ''))
        L.append(SEC_NAME[m] + ' & ' + ' & '.join(cells) + r'\\')
        if m in ('dfm3_csi', 'dfm5_noaca', 'dfm5_randaca', 'dfm5'):
            L.append(r'\midrule')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{OUT}/attacks.tex', 'w').write('\n'.join(L))


ABL = [('dfm5', 'full model (adv.\\ ACA)'), ('dfm6c', 'certified fusion (-C)'), ('dfm5c', '-C without aux.\\ loss'),
       ('dfm5_randaca', 'random forging'), ('dfm5_noaca', 'no forging (std.)'),
       ('dfm5_nofilm', 'FiLM off ($\\alpha\\equiv0$)'), ('dfm5_concat', 'context concatenated'),
       ('dfm5_nodense', 'no dense branch'), ('dfm5_diff', 'distance-only embed.'),
       ('dfm5_norel', 'no relational branch'), ('dfm3_csi', 'no context (-CSI)')]


def ablation_table():
    s = pd.read_csv(f'{T}/abl4_short_seeds.csv').set_index('method')
    x = pd.read_csv(f'{T}/abl4_mixed_seeds.csv').set_index('method')
    pt = pd.read_csv(f'{T}/paired_abl4_short_dfm5.csv').set_index('method')
    adv = pd.read_csv(f'{SEC}/attacks_v4.csv')
    ab = pd.read_csv(f'{SEC}/ablation_adapt_v4.csv') if os.path.isfile(f'{SEC}/ablation_adapt_v4.csv') else None
    L = [r'\begin{tabular}{l c c c c r}', r'\toprule',
         r'Variant & $\Pshort$ AUC & $\Delta$ (wins) & $\Pmixed$ & C2$^\star$ & Params\\', r'\midrule']
    for m, lab in ABL:
        if m not in s.index:
            continue
        if m in pt.index:
            r = pt.loc[m]
            star = '$^{*}$' if r['p_holm'] < 0.05 else ''
            dl = f"${-r['diff']:+.4f}${star} ({int(r['wins'])})"
        else:
            dl = '--'
        ca = '--'
        rr = adv[(adv.method == m) & (adv.attack == 'power_adapt')]
        if len(rr):
            ca = f3(rr.auc.values[0])
        elif ab is not None and ((ab.method == m)).any():
            ca = f3(ab[ab.method == m].auc.values[0])
        par = PARAMS.get(m, PARAMS.get('dfm5', 0))
        L.append(f"{lab} & {f4(s.loc[m].auc)}$\\pm${s.loc[m].auc_sd:.4f} & {dl} & {f4(x.loc[m].auc)} & {ca} & {par:,}\\\\".replace('$\\pm$0.', '$\\pm$.'))
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{OUT}/ablation.tex', 'w').write('\n'.join(L))


def closedloop_table():
    d = pd.read_csv(f'{SEC}/closedloop_v4.csv')
    g = d.groupby(['method', 'policy']).agg(FAR=('FAR', 'mean'), PD=('PD', 'mean'), cap=('captures', 'sum'), nmal=('n_mal', 'sum'),
                                            fcap=('frac_captured', 'mean'), re=('reanchor_per_s', 'mean')).reset_index()
    g.to_csv(f'{SEC}/closedloop_v4_summary.csv', index=False)
    POL = [('oracle', 'oracle (genie)'), ('naive', 'naive'), ('guarded', 'guarded'), ('confirm', 'confirm-2'), ('aware', 'age-aware')]
    L = [r'\begin{tabular}{l l c c r c c}', r'\toprule',
         r'Detector & Policy & FAR (\%) & $P_D$ (\%) & Captures & Captured (\%) & Re-anch./s\\', r'\midrule']
    for m in ['dfm3_csi', 'mlp_ctx_adv', 'dfm5', 'dfm6c', 'mlp6c']:
        first = True
        for pol, lab in POL:
            r = g[(g.method == m) & (g.policy == pol)]
            if len(r) == 0:
                continue
            r = r.iloc[0]
            L.append(f'{NAME[m] if first else ""} & {lab} & {pct(r.FAR)} & {pct(r.PD)} & {int(r.cap)} & {pct(r.fcap)} & {r.re:.2f}\\\\')
            first = False
        L.append(r'\midrule')
    L[-1] = r'\bottomrule'
    L.append(r'\end{tabular}')
    open(f'{OUT}/closedloop.tex', 'w').write('\n'.join(L))


def hardware_table():
    d = pd.concat([pd.read_csv(f'{SEC}/hardware_v4.csv')] + ([pd.read_csv(f'{SEC}/hardware_v5.csv')] if os.path.isfile(f'{SEC}/hardware_v5.csv') else []))
    conds = [('none', 0.0, 'none'), ('ripple', 0.1, 'ripple .1'), ('ripple', 0.3, 'ripple .3'), ('iq', 0.1, 'IQ .1'),
             ('quant', 4.0, 'quant.\\ 4')]
    rows = ['pearson', 'cnn', 'dfm3_csi', 'mlp_ctx_aca', 'mlp_ctx_adv', 'dfm5', 'dfm6c', 'mlp6c']
    best = {c: max(round(d[(d.method == m) & (d.kind == c[0]) & np.isclose(d.level, c[1])].auc.iloc[0], 3)
                   for m in rows if ((d.method == m)).any()) for c in [(k, l) for k, l, _ in conds]}
    L = [r'\begin{tabular}{l ' + 'c' * len(conds) + '}', r'\toprule', 'Detector & ' + ' & '.join(c[2] for c in conds) + r'\\', r'\midrule']
    for m in rows:
        if not (d.method == m).any():
            continue
        cells = []
        for k, lv, _ in conds:
            r = d[(d.method == m) & (d.kind == k) & np.isclose(d.level, lv)].iloc[0]
            a = f3(r.auc); a = r'\textbf{%s}' % a if round(r.auc, 3) == best[(k, lv)] else a
            cells.append(f'{a} ({pct(r.far5)}/{pct(r.farS5)})')
        L.append(f'{NAME[m]} & ' + ' & '.join(cells) + r'\\')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{SUP}/hardware.tex', 'w').write('\n'.join(L))


def transfer_table():
    d = pd.read_csv('/home/claude/work/res/loeo_v4.csv').groupby(['method', 'heldout'])[['auc_short', 'auc_mixed']].mean().reset_index()
    rows = ['pearson', 'cnn', 'dfm3_csi', 'gbdt_ctx', 'mlp_ctx_adv', 'dfm5', 'dfm6c', 'mlp6c']
    L = [r'\begin{tabular}{l cccc c}', r'\toprule', r'Held-out environment & S1 & S2 & S3 & S4 & mean\\', r'\midrule']
    vals = {}
    for m in rows:
        r = d[d.method == m].set_index('heldout')
        if len(r) == 4:
            vals[m] = [r.loc[h, 'auc_short'] for h in (1, 2, 3, 4)]
    best = [max(round(v[i], 3) for v in vals.values()) for i in range(4)]
    bmean = max(round(np.mean(v), 3) for v in vals.values())
    for m, v in vals.items():
        cells = [(r'\textbf{%s}' % f3(a) if round(a, 3) == best[i] else f3(a)) for i, a in enumerate(v)]
        mv = f3(np.mean(v)); mv = r'\textbf{%s}' % mv if round(np.mean(v), 3) == bmean else mv
        L.append(f'{NAME[m]} & ' + ' & '.join(cells) + f' & {mv}\\\\')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{SUP}/loeo.tex', 'w').write('\n'.join(L))


def ag_table():
    p = '/home/claude/work/res/tables/AG/main_short_seeds.csv'
    if not os.path.isfile(p):
        return
    s = pd.read_csv(p).set_index('method')
    x = pd.read_csv('/home/claude/work/res/tables/AG/main_mixed_seeds.csv').set_index('method')
    rows = [m for m in ['pearson', 'npw', 'gbdt_ctx', 'gbdt_ctx_aca', 'mlp_ctx_aca', 'mlp_ctx_adv', 'dfm5'] if m in s.index]
    ba = dict(zip(rows, best_mask([s.loc[m, 'auc'] for m in rows]))); bx = dict(zip(rows, best_mask([x.loc[m, 'auc'] for m in rows])))
    L = [r'\begin{tabular}{l c c c}', r'\toprule', r'Detector (AG training) & $\Pshort$ AUC & $P_D$/FAR @5\% & $\Pmixed$ AUC\\', r'\midrule']
    for m in rows:
        r = s.loc[m]
        L.append(f'{NAME[m]} & {B(f4(r.auc), ba[m])} & {pct(r.pd5)}/{pct(r.far5)} & {B(f4(x.loc[m].auc), bx[m])}\\\\')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{SUP}/ag.tex', 'w').write('\n'.join(L))


def cost_table():
    c = json.load(open('/home/claude/work/res/cost_final.json'))
    rows = [('litenp', 'LiteNP-Net'), ('cnn', 'CNN-Siamese'), ('fcn', 'FCN-Siamese'), ('mlp_ctx_adv', 'Pair-MLP+ctx (adv.\\ ACA)'),
            ('dfm3_csi', 'DeltaFiLM-CSI'), ('dfm5', 'DeltaFiLM'), ('dfm6c', 'DeltaFiLM-C'), ('mlp6c', 'Pair-MLP-C')]
    L = [r'\begin{tabular}{l r r r r}', r'\toprule', r'Model & Params & MACs & Eager ($\mu$s) & ONNX ($\mu$s)\\', r'\midrule']
    for m, lab in rows:
        if m in c:
            r = c[m]
            L.append(f"{lab} & {r['params']:,} & {r['macs']:,} & {r['eager_us']:.0f} & {r['onnx_us']:.0f}\\\\")
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{OUT}/cost.tex', 'w').write('\n'.join(L))


if __name__ == '__main__':
    for fn in [main_table, compact_table, attack_table, ablation_table, closedloop_table, hardware_table, transfer_table, ag_table, cost_table]:
        try:
            fn(); print('ok', fn.__name__)
        except Exception as e:
            print('skip', fn.__name__, repr(e))


def paired_table():
    s = pd.read_csv(f'{T}/paired_short_dfm5.csv').set_index('method')
    x = pd.read_csv(f'{T}/paired_mixed_dfm5.csv').set_index('method')
    def pv(p):
        return r'$<10^{-4}$' if p < 1e-4 else (r'$<10^{-3}$' if p < 1e-3 else f'{p:.3f}')
    L = [r'\begin{tabular}{l c c c c c c}', r'\toprule',
         r' & \multicolumn{3}{c}{$\Pshort$} & \multicolumn{3}{c}{$\Pmixed$}\\', r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',
         r'Comparator & $\Delta$AUC [95\% CI] & wins & $p_{\rm Holm}$ & $\Delta$AUC [95\% CI] & wins & $p_{\rm Holm}$\\', r'\midrule']
    for m in s.index:
        a, b = s.loc[m], x.loc[m]
        L.append(f"{NAME.get(m, m)} & ${a['diff']:+.4f}$ [${a.lo:+.4f}$, ${a.hi:+.4f}$] & {int(a.wins)}/28 & {pv(a.p_holm)} & "
                 f"${b['diff']:+.4f}$ [${b.lo:+.4f}$, ${b.hi:+.4f}$] & {int(b.wins)}/28 & {pv(b.p_holm)}\\\\")
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{SUP}/paired.tex', 'w').write('\n'.join(L))


def val_table():
    cap = pd.read_csv('/home/claude/work/res/val_v4_cap.csv').groupby('variant')[['val_clean', 'val_adaptive', 'params']].mean()
    sh = {}
    for line in open('/home/claude/work/logs/val_cap_short.log'):
        p = line.split()
        if len(p) == 4:
            sh.setdefault(p[0], []).append((float(p[2]), float(p[3])))
    rows = [('dfm4_adv', 'DeltaFiLM, adversarial ACA (selected)'), ('dfm4_r', 'DeltaFiLM, random ACA'),
            ('dfm_adv_d256', 'DeltaFiLM, dense branch 256'), ('dfm_adv_d512', 'DeltaFiLM, dense branch 512'),
            ('cert_adv', 'DeltaFiLM-C, adversarial ACA (selected)'), ('cert_adv_d512', 'DeltaFiLM-C, dense branch 512'),
            ('mlp_h128', 'Pair-MLP+ctx, 128-64'), ('mlp_h256', 'Pair-MLP+ctx, 256-128'),
            ('mlp_h512', 'Pair-MLP+ctx, 512-256'), ('mlp_h3', 'Pair-MLP+ctx, 256-256-128 (selected)')]
    L = [r'\begin{tabular}{l r c c c c c}', r'\toprule',
         r' & & \multicolumn{2}{c}{$\Pmixed$-val.} & \multicolumn{2}{c}{$\Pshort$-val.} & \\', r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}',
         r'Design option (adversarial ACA unless stated) & Params & clean & C2$^\star$ & clean & C2$^\star$ & balanced\\', r'\midrule']
    for k, lab in rows:
        if k not in cap.index:
            continue
        r = cap.loc[k]
        if k in sh:
            sc, sa = np.mean([a for a, _ in sh[k]]), np.mean([b for _, b in sh[k]])
            bal = np.mean([r.val_clean, r.val_adaptive, sc, sa])
            ss = f'{f4(sc)} & {f4(sa)} & {f4(bal)}'
        else:
            ss = '-- & -- & --'
        L.append(f'{lab} & {int(r.params):,} & {f4(r.val_clean)} & {f4(r.val_adaptive)} & {ss}\\\\')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{SUP}/validation.tex', 'w').write('\n'.join(L))


if __name__ == '__main__':
    for fn in [paired_table, val_table]:
        try:
            fn(); print('ok', fn.__name__)
        except Exception as e:
            print('skip', fn.__name__, repr(e))


def floor_table():
    d = json.load(open('/home/claude/work/res/security/floor_v4.json'))
    a = d['alphas']; c = d['dfm5c']
    L = [r'\begin{tabular}{c c c c c c c c}', r'\toprule',
         r'Target $\alpha$ & FAR (C) & $P_D$ clean & $P_D$ C2$^\star$ & certified floor & $\delta$ & $P_D$ C2$^\star$, DeltaFiLM & $P_D$ C2$^\star$, Pair-MLP+ctx (adv.)\\',
         r'(\%) & (\%) & (\%) & (\%) & (\%) & (pp) & (FAR \%) & (FAR \%)\\', r'\midrule']
    for k, al in enumerate(a):
        L.append(f"{100*al:.1f} & {pct(c['far'][k])} & {pct(c['clean'][k])} & {pct(c['adapt'][k])} & {pct(c['floor'][k])} & "
                 f"{100*c['delta'][k]:.1f} & {pct(d['dfm5']['adapt'][k])} ({pct(d['dfm5']['far'][k])}) & "
                 f"{pct(d['mlp_ctx_adv']['adapt'][k])} ({pct(d['mlp_ctx_adv']['far'][k])})\\\\")
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{SUP}/floor.tex', 'w').write('\n'.join(L))


if __name__ == '__main__':
    for fn in [floor_table]:
        try:
            fn(); print('ok', fn.__name__)
        except Exception as e:
            print('skip', fn.__name__, repr(e))


def eqfar_table():
    r = json.load(open('/home/claude/work/res/security/eqfar/report.json'))
    al = r['alphas']; R_ = r['res']
    import numpy as _np
    z = _np.load('/home/claude/work/res/security/eqfar/dfm6c.npz'); files = sorted({k.split('|')[0] for k in z.files})
    y = _np.concatenate([z[f'{f}|y'] for f in files]); S = _np.concatenate([z[f'{f}|clean'] for f in files])
    sc = _np.concatenate([z[f'{f}|sc'] for f in files])
    cols = [('dfm6c', 'floor', 'DeltaFiLM-C, certified floor'), ('dfm6c', 'adapt', 'DeltaFiLM-C'), ('mlp6c', 'adapt', 'Pair-MLP-C'),
            ('dfm5c', 'adapt', 'DeltaFiLM-C, no aux.\\ loss'), ('dfm5', 'adapt', 'DeltaFiLM'),
            ('mlp_ctx_adv', 'adapt', 'Pair-MLP+ctx, adv.\\ ACA'), ('dfm3_csi', 'adapt', 'DeltaFiLM-CSI (power-blind)')]
    L = [r'\begin{tabular}{l ' + 'c' * len(al) + '}', r'\toprule',
         'Detection rate (\\%) at FAR & ' + ' & '.join(f'{100*a:g}\\%' for a in al) + r'\\', r'\midrule']
    for m, k, lab in cols:
        L.append(lab + ' & ' + ' & '.join(f'{100*v:.1f}' for v in R_[m][k]) + r'\\')
        if m == 'dfm6c' and k == 'floor':
            L.append(r'\midrule')
    dl = []
    for a in al:
        t = _np.quantile(S[y == 0], 1 - a); Lm = y == 0
        dl.append(100 * float(((sc[Lm] <= t) & (S[Lm] > t)).mean()))
    L.append(r'\midrule')
    L.append('$\\delta$ of DeltaFiLM-C (pp) & ' + ' & '.join(f'{v:.2f}' for v in dl) + r'\\')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{SUP}/eqfar.tex', 'w').write('\n'.join(L))


def val5_table():
    d = pd.read_csv('/home/claude/work/res/val_v5.csv').groupby('variant').mean(numeric_only=True)
    rows = [('dfm3_csi', 'DeltaFiLM-CSI (reference)'), ('dfm5', 'DeltaFiLM (reference)'), ('mlp_ctx_adv', 'Pair-MLP+ctx, adv.\\ ACA (reference)'),
            ('cert_adv', 'DeltaFiLM-C, no aux.\\ loss (v4)'), ('cert_aux_cs', 'DeltaFiLM-C, aux.\\ loss (selected)'),
            ('certmlp_aux_cs', 'Pair-MLP-C, aux.\\ loss (selected)')]
    L = [r'\begin{tabular}{l ccc ccc c}', r'\toprule',
         r' & \multicolumn{3}{c}{$\Pmixed$-val.} & \multicolumn{3}{c}{$\Pshort$-val.} & \\', r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',
         r'Variant & clean & C2$^\star$ & cert.\ floor & clean & C2$^\star$ & cert.\ floor & criterion\\', r'\midrule']
    for k, lab in rows:
        r = d.loc[k]
        cert = not _isnan(r.mix_floor)
        fl = lambda v: f4(v) if not _isnan(v) else '--'
        crit = f4(np.mean([r.mix_clean, r.mix_floor, r.short_clean, r.short_floor])) if cert else '--'
        L.append(f'{lab} & {f4(r.mix_clean)} & {f4(r.mix_adapt)} & {fl(r.mix_floor)} & {f4(r.short_clean)} & {f4(r.short_adapt)} & {fl(r.short_floor)} & {crit}\\\\')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{SUP}/validation5.tex', 'w').write('\n'.join(L))


def _isnan(v):
    try:
        return bool(np.isnan(v))
    except TypeError:
        return False


if __name__ == '__main__':
    for fn in [eqfar_table, val5_table]:
        try:
            fn(); print('ok', fn.__name__)
        except Exception as e:
            print('skip', fn.__name__, repr(e))
