"""Generate LaTeX tables from result CSVs (no hand-typed numbers). Usage: python tables.py"""
import json, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, '/home/claude/work')

T = '/home/claude/work/res/tables/HY'
OUT = '/home/claude/work/paper/tables'
os.makedirs(OUT, exist_ok=True)
NAME = {'dfm4': r'\textbf{DeltaFiLM (ours)}', 'dfm3_csi': 'DeltaFiLM-CSI (ours)', 'mlp_ctx_aca': 'Pair-MLP+ctx',
        'gbdt_ctx_aca': 'GBDT+ctx~\\cite{ke2017lightgbm}', 'dfm4_noaca': 'DeltaFiLM',
        'gbdt_ctx': 'GBDT+ctx~\\cite{ke2017lightgbm}',
        'gbdt_csi': 'GBDT (CSI)~\\cite{ke2017lightgbm}', 'mlp_ctx': 'Pair-MLP+ctx', 'mlp': 'Pair-MLP (CSI)',
        'cnn': 'CNN-Siamese~\\cite{guo2025synthetic}', 'fcn': 'FCN-Siamese~\\cite{zhang2025sliding}',
        'litenp': 'LiteNP-Net~\\cite{guo2026litenp}', 'pearson': 'Pearson~\\cite{liu2018finegrained}',
        'euclid': 'NP (Euclidean)~\\cite{xiao2008timevariant}', 'npw': 'NP (whitened)', 'npw_age': 'NP (age-whitened)'}
GROUPS = [('Training-free', ['pearson', 'euclid', 'npw', 'npw_age']),
          ('Learned, CSI only', ['litenp', 'cnn', 'fcn', 'mlp', 'gbdt_csi', 'dfm3_csi']),
          ('Learned, CSI + context, standard training', ['gbdt_ctx', 'mlp_ctx', 'dfm4_noaca']),
          ('Learned, CSI + context, capability-aware training (Sec.~\\ref{sec:aca})', ['gbdt_ctx_aca', 'mlp_ctx_aca', 'dfm4'])]
PARAMS = json.load(open('/home/claude/work/res/params.json')) if os.path.isfile('/home/claude/work/res/params.json') else {}


def label(m, suf=''):
    if m == 'dfm4' and suf.strip() == '(ACA)':
        return r'\textbf{DeltaFiLM (ours, ACA)}'
    return f'{NAME[m]}{suf}'


def f3(x):
    return f'{x:.3f}'.lstrip('0') if x < 1 else f'{x:.3f}'


def pct(x):
    return f'{100 * x:.1f}'


def bold_best(vals, higher=True):
    v = np.array(vals, float)
    b = np.nanmax(v) if higher else np.nanmin(v)
    return [abs(x - b) < 1e-9 for x in v]


def main_table(proto='short', mode='seeds'):
    df = pd.read_csv(f'{T}/main_{proto}_{mode}.csv').set_index('method')
    present = [m for _, ms in GROUPS for m in ms if m in df.index]
    best_auc = bold_best([df.loc[m, 'auc'] for m in present])
    best_pd1 = bold_best([df.loc[m, 'pd1'] for m in present])
    best_pd5 = bold_best([df.loc[m, 'pd5'] for m in present])
    best_roc = bold_best([df.loc[m, 'pdroc1'] for m in present])
    bmap = {m: (a, b, c, d) for m, a, b, c, d in zip(present, best_auc, best_pd1, best_pd5, best_roc)}
    L = [r'\begin{tabular}{l c c c c c c c r}', r'\toprule',
         r' & \multicolumn{3}{c}{AUC} & EER & \multicolumn{2}{c}{$P_D$\,(\%) / achieved FAR\,(\%)} & ROC-der. & \\',
         r'\cmidrule(lr){2-4}\cmidrule(lr){6-7}',
         r'Method & mean$\pm$sd & min & $0.25\lambda_0$ & (\%) & target 1\% & target 5\% & $P_D$@1\% & Params\\', r'\midrule']
    for g, ms in GROUPS:
        ms = [m for m in ms if m in df.index]
        if not ms:
            continue
        L.append(r'\multicolumn{9}{l}{\emph{%s}}\\' % g)
        for m in ms:
            r = df.loc[m]
            ba, b1, b5, br = bmap[m]
            auc = f"{f3(r.auc)}$\\pm${r.auc_sd:.3f}".replace('0.', '.') if r.n_seeds > 1 else f3(r.auc)
            auc = r'\textbf{%s}' % auc if ba else auc
            pd1 = (r'\textbf{%s}' if b1 else '%s') % pct(r.pd1) + f' / {pct(r.far1)}'
            pd5 = (r'\textbf{%s}' if b5 else '%s') % pct(r.pd5) + f' / {pct(r.far5)}'
            roc = (r'\textbf{%s}' if br else '%s') % pct(r.pdroc1)
            p = PARAMS.get(m, '--')
            p = f'{p:,}' if isinstance(p, int) else p
            L.append(f'{NAME[m]} & {auc} & {f3(r.auc_min)} & {f3(r.auc_q)} & {pct(r.eer)} & {pd1} & {pd5} & {roc} & {p}\\\\')
        L.append(r'\midrule')
    L[-1] = r'\bottomrule'
    L.append(r'\end{tabular}')
    open(f'{OUT}/main_{proto}_{mode}.tex', 'w').write('\n'.join(L))


def compact_table():
    """mixed + legacy + ensembles + session calibration."""
    rows = []
    for m in [m for _, ms in GROUPS for m in ms]:
        try:
            s = pd.read_csv(f'{T}/main_short_seeds.csv').set_index('method').loc[m]
            se = pd.read_csv(f'{T}/main_short_ensemble.csv').set_index('method').loc[m]
            x = pd.read_csv(f'{T}/main_mixed_seeds.csv').set_index('method').loc[m]
            l = pd.read_csv(f'{T}/main_legacy_seeds.csv').set_index('method').loc[m]
        except KeyError:
            continue
        rows.append((m, se.auc, se.pdroc1, s.pdS1, s.farS1, x.auc, x.pd5, x.far5, l.auc))
    cols = list(zip(*rows))
    best = [bold_best(cols[i]) for i in range(1, 9)]
    L = [r'\begin{tabular}{l cc cc ccc c}', r'\toprule',
         r' & \multicolumn{2}{c}{$\Pshort$, 5-seed ens.} & \multicolumn{2}{c}{$\Pshort$, session cal.} & \multicolumn{3}{c}{$\Pmixed$} & $\Pleg$\\',
         r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-8}\cmidrule(lr){9-9}',
         r'Method & AUC & $P_D$@1\%$^\dagger$ & $P_D$ & FAR & AUC & $P_D$ & FAR & AUC\\',
         r' & & & \multicolumn{2}{c}{target 1\%} & & \multicolumn{2}{c}{target 5\%} & \\', r'\midrule']
    for i, r in enumerate(rows):
        m = r[0]
        vals = [f3(r[1]), pct(r[2]), pct(r[3]), pct(r[4]), f3(r[5]), pct(r[6]), pct(r[7]), f3(r[8])]
        for j, bi in zip(range(8), [0, 1, 2, None, 4, 5, None, 7]):
            if bi is not None and best[bi][i]:
                vals[j] = r'\textbf{%s}' % vals[j]
        suf = ' (std.)' if m in ('gbdt_ctx', 'mlp_ctx', 'dfm4_noaca') else (' (ACA)' if m in ('gbdt_ctx_aca', 'mlp_ctx_aca', 'dfm4') else '')
        L.append(f'{label(m, suf)} & ' + ' & '.join(vals) + r'\\')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{OUT}/compact.tex', 'w').write('\n'.join(L))




SEC = '/home/claude/work/res/security'
ATK_COLS = [('clean', 'none'), ('power', 'C2'), ('shape1', 'C4'), ('power+shape1', 'C2+C4'), ('timing', 'C3 (adaptive)'),
            ('nearfield', 'C1'), ('joint', 'C1--C4')]
SEC_METHODS = [('pearson', ''), ('cnn', ''), ('dfm3_csi', ''), ('gbdt_ctx', ' (std.)'), ('mlp_ctx', ' (std.)'), ('dfm4_noaca', ' (std.)'),
               ('gbdt_ctx_aca', ' (ACA)'), ('mlp_ctx_aca', ' (ACA)'), ('dfm4', ' (ACA)')]


def attack_table():
    d = pd.read_csv(f'{SEC}/attacks_v3.csv') if os.path.isfile(f'{SEC}/attacks_v3.csv') else pd.read_csv(f'{SEC}/attacks.csv')
    L = [r'\begin{tabular}{l ' + 'c' * len(ATK_COLS) + '}', r'\toprule',
         'Capability & ' + ' & '.join(c for _, c in ATK_COLS) + r'\\',
         'Method & ' + ' & '.join({'clean': 'clean', 'power': 'power match', 'shape1': 'spectral shape',
                                   'power+shape1': 'power+shape', 'timing': 'best age window', 'nearfield': '$0.25\\lambda_0$',
                                   'joint': 'joint'}[a] for a, _ in ATK_COLS) + r'\\', r'\midrule']
    best = {}
    for a, _ in ATK_COLS:
        vals = []
        for m, _s in SEC_METHODS:
            if a in ('timing', 'joint'):
                r = d[(d.method == m) & (d.attack.str.startswith(a + '_'))].sort_values('pd5').iloc[:1]
            else:
                r = d[(d.method == m) & (d.attack == a)]
            vals.append(round(float(r.auc.iloc[0]), 3) if len(r) else -1)
        best[a] = max(vals)
    for m, suf in SEC_METHODS:
        cells = []
        for a, _ in ATK_COLS:
            if a in ('timing', 'joint'):  # adaptive: the attacker picks the age window that minimises P_D@5%
                r = d[(d.method == m) & (d.attack.str.startswith(a + '_'))]
                r = r.sort_values('pd5').iloc[:1]
            else:
                r = d[(d.method == m) & (d.attack == a)]
            if len(r) == 0:
                cells.append('--'); continue
            r = r.iloc[0]
            win = f"$^{{{int(r.attack.split('_')[1])}}}$" if '_' in r.attack else ''
            au = f3(r.auc)
            au = r'\textbf{%s}' % au if round(float(r.auc), 3) == best[a] else au
            cells.append(f'{au} ({pct(r.pd5)}){win}')
        L.append(f'{label(m, suf)} & ' + ' & '.join(cells) + r'\\')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{OUT}/attacks.tex', 'w').write('\n'.join(L))


def hardware_table():
    d = pd.read_csv(f'{SEC}/hardware_v31.csv')
    conds = [('none', 0.0, 'none'), ('ripple', 0.1, 'ripple .1'), ('ripple', 0.3, 'ripple .3'), ('iq', 0.1, 'IQ .1'),
             ('quant', 4.0, 'quant.\\ 4')]
    L = [r'\begin{tabular}{l ' + 'c' * len(conds) + '}', r'\toprule',
         'Method & ' + ' & '.join(c[2] for c in conds) + r'\\', r'\midrule']
    for m in ['pearson', 'cnn', 'dfm3_csi', 'mlp_ctx_aca', 'dfm4']:
        cells = []
        for k, lv, _ in conds:
            r = d[(d.method == m) & (d.kind == k) & (np.isclose(d.level, lv))].iloc[0]
            cells.append(f'{f3(r.auc)} ({pct(r.far5)}/{pct(r.farS5)})')
        suf = ' (ACA)' if m in ('mlp_ctx_aca',) else ''
        L.append(f'{label(m, suf)} & ' + ' & '.join(cells) + r'\\')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{OUT}/hardware.tex', 'w').write('\n'.join(L))


def closedloop_table():
    d = pd.read_csv(f'{SEC}/closedloop_v3.csv')
    g = d.groupby(['method', 'far_target', 'policy']).agg(FAR=('FAR', 'mean'), PD=('PD', 'mean'), cap=('captures', 'sum'),
                                                          nmal=('n_mal', 'sum'), fcap=('frac_captured', 'mean'),
                                                          re=('reanchor_per_s', 'mean')).reset_index()
    g.to_csv(f'{SEC}/closedloop_v3_summary.csv', index=False)
    POL = [('oracle', 'oracle (genie)'), ('naive', 'naive'), ('guarded', 'guarded'), ('confirm', 'confirm-2'),
           ('aware', 'age-aware (prop.)')]
    L = [r'\begin{tabular}{l l c c r c c}', r'\toprule',
         r'Detector & Policy & FAR (\%) & $P_D$ (\%) & Captures & Captured (\%) & Re-anch./s\\', r'\midrule']
    for m in ['dfm3_csi', 'mlp_ctx_aca', 'dfm4']:
        first = True
        for pol, lab in POL:
            r = g[(g.method == m) & (np.isclose(g.far_target, 0.01)) & (g.policy == pol)]
            if len(r) == 0:
                continue
            r = r.iloc[0]
            L.append(f'{NAME[m] if first else ""} & {lab} & {pct(r.FAR)} & {pct(r.PD)} & {int(r.cap)} & {pct(r.fcap)} & {r.re:.2f}\\\\')
            first = False
        L.append(r'\midrule')
    L[-1] = r'\bottomrule'
    L.append(r'\end{tabular}')
    open(f'{OUT}/closedloop.tex', 'w').write('\n'.join(L))


ABL_ROWS = [('dfm4', 'full model'), ('dfm3', 'FiLM disabled ($\\alpha\\equiv 0$)'), ('dfm4_concat', 'context by concatenation'),
            ('dfm4_film', 'FiLM on all context, no evidence path'), ('dfm3_csi', 'no context'),
            ('dfm4_noaca', 'standard training (no forging)'), ('dfm4_nodense', 'no dense pair branch'),
            ('dfm4_norel', 'no relational branch'), ('dfm4_diff', 'distance-only embedding'),
            ('dfm4_std', 'standard convolutions')]
EFFECTIVE_PARAMS = {'dfm3': 54948}  # dfm3 checkpoints carry 11,217 FiLM parameters that never left zero (inactive)


def ablation_table():
    s = pd.read_csv(f'{T}/abl_short_seeds.csv').set_index('method')
    x = pd.read_csv(f'{T}/abl_mixed_seeds.csv').set_index('method')
    pt = pd.read_csv(f'{T}/paired_abl_short_dfm4.csv').set_index('method')
    atk = pd.read_csv(f'{SEC}/ablation_power.csv') if os.path.isfile(f'{SEC}/ablation_power.csv') else None
    L = [r'\begin{tabular}{l c c c c r}', r'\toprule',
         r'Variant & $\Pshort$ AUC & $\Delta$AUC (full better) & $\Pmixed$ AUC & power-matched$^\ddagger$ & Params\\', r'\midrule']
    for m, lab in ABL_ROWS:
        if m not in s.index:
            continue
        pm = '--'
        if atk is not None and ((atk.method == m) & (atk.attack == 'power')).any():
            pm = f3(atk[(atk.method == m) & (atk.attack == 'power')].auc.values[0])
        if m in pt.index:
            r = pt.loc[m]
            star = '$^{*}$' if r['p_holm'] < 0.05 else ''
            dl = f"${-r['diff']:+.4f}${star} ({int(r['wins'])}/28)"  # wins = captures on which the full model is better
        else:
            dl = '--'
        par = EFFECTIVE_PARAMS.get(m, PARAMS.get(m, 0))
        L.append(f'{lab} & {f3(s.loc[m].auc)}$\\pm${s.loc[m].auc_sd:.3f} & {dl} & {f3(x.loc[m].auc)}$\\pm${x.loc[m].auc_sd:.3f} & {pm} & {par:,}\\\\'.replace('$\\pm$0.', '$\\pm$.'))
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{OUT}/ablation.tex', 'w').write('\n'.join(L))


def transfer_table():
    d = pd.read_csv('/home/claude/work/res/loeo.csv').groupby(['method', 'heldout'])[['auc_short', 'auc_mixed']].mean().reset_index()
    L = [r'\begin{tabular}{l cccc c}', r'\toprule', r'Held-out env. & S1 & S2 & S3 & S4 & mean\\', r'\midrule']
    for m in ['pearson', 'cnn', 'dfm3_csi', 'gbdt_ctx', 'mlp_ctx', 'mlp_ctx_aca', 'dfm4']:
        r = d[d.method == m].set_index('heldout')
        if len(r) < 4:
            continue
        v = [r.loc[h, 'auc_short'] for h in (1, 2, 3, 4)]
        suf = ' (std.)' if m in ('gbdt_ctx', 'mlp_ctx') else (' (ACA)' if m in ('mlp_ctx_aca', 'dfm4') else '')
        L.append(f'{label(m, suf)} & ' + ' & '.join(f3(a) for a in v) + f' & {f3(np.mean(v))}\\\\')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{OUT}/loeo.tex', 'w').write('\n'.join(L))


def ag_table():
    p = '/home/claude/work/res/tables/AG/main_short_seeds.csv'
    if not os.path.isfile(p):
        return
    s = pd.read_csv(p).set_index('method')
    x = pd.read_csv('/home/claude/work/res/tables/AG/main_mixed_seeds.csv').set_index('method')
    L = [r'\begin{tabular}{l c c c}', r'\toprule', r'Method (AG training) & $\Pshort$ AUC & $P_D$@5\% / FAR & $\Pmixed$ AUC\\', r'\midrule']
    for m in ['pearson', 'npw', 'cnn', 'dfm_csi', 'gbdt_ctx', 'mlp_ctx', 'gbdt_ctx_aca', 'mlp_ctx_aca', 'dfm4']:
        if m not in s.index:
            continue
        r = s.loc[m]
        suf = ' (std.)' if m in ('gbdt_ctx', 'mlp_ctx') else (' (ACA)' if m in ('gbdt_ctx_aca', 'mlp_ctx_aca', 'dfm4') else '')
        nm = 'DeltaFiLM-CSI (no dense branch)' if m == 'dfm_csi' else NAME[m]
        nm = label(m, suf) if m != 'dfm_csi' else nm
        L.append(f'{nm} & {f3(r.auc)} & {pct(r.pd5)} / {pct(r.far5)} & {f3(x.loc[m].auc)}\\\\')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{OUT}/ag.tex', 'w').write('\n'.join(L))


def cost_table():
    c = json.load(open('/home/claude/work/res/cost_v3.json'))
    rows = [('litenp', 'LiteNP-Net'), ('mlp_ctx_aca', 'Pair-MLP+ctx'), ('cnn', 'CNN-Siamese'), ('fcn', 'FCN-Siamese'),
            ('dfm3_csi', 'DeltaFiLM-CSI'), ('dfm4', 'DeltaFiLM')]
    L = [r'\begin{tabular}{l r r r r}', r'\toprule', r'Model & Params & MACs & Eager ($\mu$s) & ONNX ($\mu$s)\\', r'\midrule']
    for m, lab in rows:
        r = c[m]
        L.append(f"{lab} & {r['params']:,} & {r['macs']:,} & {r['eager_us']:.0f} & {r['onnx_us']:.0f}\\\\")
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{OUT}/cost.tex', 'w').write('\n'.join(L))


if __name__ == '__main__':
    for fn in [lambda: main_table('short', 'seeds'), compact_table, attack_table, hardware_table, closedloop_table,
               ablation_table, transfer_table, ag_table, cost_table]:
        try:
            fn()
        except Exception as e:  # tables whose inputs are not ready yet are skipped
            print('skip', getattr(fn, '__name__', 'main'), repr(e))
    print(sorted(os.listdir(OUT)))
