"""v14 tables with the six published baselines in every comparison (Tables 4, 6, 7); every number is read from result files.
Usage: python tables_v14.py security op ext"""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/work')
import tables_v8 as T8
W = '/home/claude/work'
SEC = f'{W}/res/security'
OUT = os.environ.get('TABLES_OUT', f'{W}/paper_v17/tables')
PUB = ['pearson', 'npw_age', 'neuralpred', 'litenp', 'fcn', 'cnn']
LAB = {'pearson': 'Pearson~\\cite{liu2018finegrained}', 'npw_age': 'NP, age-whitened~\\cite{xiao2008timevariant}',
       'neuralpred': 'NeuralPred~\\cite{guo2026consecutive,cheng2026apeg}', 'litenp': 'LiteNP-Net~\\cite{guo2026litenp}',
       'fcn': 'FCN-Siamese~\\cite{zhang2025sliding}', 'cnn': 'CNN-Siamese~\\cite{guo2025synthetic}',
       'dfm3_csi': 'DeltaFiLM-CSI', 'dfm2i': 'DeltaFiLM-I', 'mlp_ctx': 'Pair-MLP+ctx, conv.', 'dfm5_noaca': 'DeltaFiLM, conv.',
       'mlp_ctx_adv': 'Pair-MLP+ctx, adv.\\ ACA', 'dfm5': 'DeltaFiLM', 'mlp6c': 'Pair-MLP-C', 'dfm6c': '\\textbf{DeltaFiLM-C}'}
f3 = T8.f3
pct = T8.pct


def sig_values(names):
    """signal-level AUC and LOCO P_D from the per-method *_phys.npz files (same code as tables_v8.sig)."""
    from dfv2 import metrics as Mx
    out = {}
    for m in names:
        f = f'{SEC}/sigattack/{m}_phys.npz'
        if not os.path.isfile(f):
            out[m] = (np.nan, np.nan); continue
        z = np.load(f); files = sorted({k.split('|')[0] for k in z.files})
        auc = float(np.mean([Mx.auc(z[f'{g}|y'], z[f'{g}|phys']) for g in files]))
        out[m] = (auc, T8.loco_pd(m, 'phys'))
    return out


def security():
    d = pd.read_csv(f'{SEC}/attacks_v4.csv')
    loco8 = json.load(open(f'{SEC}/eqfar/loco_v8.json')); loco10 = json.load(open(f'{SEC}/eqfar/loco_all_v10.json'))
    groups = [('Published (re-implemented), power-blind', PUB), ('Ours, power-blind', ['dfm3_csi', 'dfm2i']),
              ('Context, conventional', ['mlp_ctx', 'dfm5_noaca']), ('Capability-aware (ours)', ['mlp_ctx_adv', 'dfm5']),
              ('Certified (ours)', ['mlp6c', 'dfm6c'])]
    rows = [m for _, g in groups for m in g]
    S = sig_values(rows)
    cols = ['clean', 'power_adapt', 'adapt+shape1', 'nearfield', 'timing', 'joint']
    V = {}
    for m in rows:
        r = d[d.method == m].set_index('attack'); v = {}
        for a in cols:
            v[a] = r[r.index.str.startswith(a + '_')].auc.min() if a in ('timing', 'joint') else r.loc[a, 'auc']
        v['sig'], v['pds'] = S[m]
        if m in loco8:
            v['pda'] = loco8[m]['pooled'][1]['pd_adv']
        else:
            v['pda'] = loco10[m]['0.01']['pd']        # power-blind: C2* leaves every score unchanged
        V[m] = v
    keys = cols + ['sig', 'pda', 'pds']
    best = {k: max(round(V[m][k], 3) for m in rows if V[m][k] == V[m][k]) for k in keys}
    L = [r'\begin{tabular}{@{}l ccccccc cc@{}}', r'\toprule',
         r' & \multicolumn{7}{c}{Mean AUC under attack} & \multicolumn{2}{c}{$P_D$ at 1\% FAR (\%)}\\',
         r'\cmidrule(lr){2-8}\cmidrule(l){9-10}',
         r'Detector & clean & C2$^\star$ & C2$^\star$+C4 & C1 & C3$^\dagger$ & C1--C4$^\dagger$ & signal & C2$^\star$ & signal\\', r'\midrule']
    for gi, (gname, g) in enumerate(groups):
        if gi:
            L.append(r'\addlinespace[2pt]')
        L.append(r'\multicolumn{10}{@{}l}{\emph{%s}}\\' % gname)
        for m in g:
            cells = []
            for k in keys:
                x = V[m][k]
                if x != x:
                    cells.append('--'); continue
                t = pct(x) if k in ('pda', 'pds') else f3(x)
                cells.append(r'\textbf{%s}' % t if round(x, 3) == best[k] else t)
            L.append(LAB[m] + ' & ' + ' & '.join(cells) + r'\\')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{OUT}/security_v14.tex', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
    json.dump(V, open(f'{W}/res/security_v14.json', 'w'), indent=1, default=float)


def op():
    import tables_v10 as T10
    T10.LAB.update({'pearson': 'Pearson', 'npw_age': 'NP, age-whitened', 'neuralpred': 'NeuralPred', 'litenp': 'LiteNP-Net',
                    'fcn': 'FCN-Siamese', 'cnn': 'CNN-Siamese', 'mlp_ctx': 'Pair-MLP+ctx, conv.'})
    T10.LAB['dfm6c'] = r'\textbf{DeltaFiLM-C}'
    rows = [('dfm6c', 'anchored', 1.0), ('dfm6c', 'anchored', 0.75), ('dfm6c', 'anchored', 0.5), ('dfm6c', 'anchorfirst', 0.75),
            ('dfm6c', 'anchorfirst', 0.5), ('dfm6c', 'chain', 0.75), ('dfm6c', 'chain', 0.5), ('dfm6c', 'chain', 0.25),
            'Other detectors, chain maintenance, $q=0.5$',
            ('dfm2i', 'chain', 0.5), ('mlp_ctx', 'chain', 0.5), ('dfm3_csi', 'chain', 0.5),
            'Published (re-implemented) detectors, chain maintenance, $q=0.5$'] + [(m, 'chain', 0.5) for m in ['cnn', 'fcn', 'litenp', 'neuralpred', 'npw_age', 'pearson']]
    L = T10.header(False)
    L.append(r'\multicolumn{15}{@{}l}{\emph{DeltaFiLM-C, all maintenance modes}}\\')
    for r in rows:
        if isinstance(r, str):
            L.append(r'\addlinespace[2pt]'); L.append(r'\multicolumn{15}{@{}l}{\emph{%s}}\\' % r); continue
        if f'{r[0]}|none' not in T10.R:
            print('MISSING', r[0]); continue
        L.append(' & '.join([T10.LAB[r[0]], T10.ML[r[1]], f'{r[2]:g}'] + T10.cells(*r)) + r'\\')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{OUT}/op_v17.tex', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))


def ext():
    R0 = f'{W}/res_ext/zenodo14212401'; R1 = f'{W}/res_ext/zenodo14212401_bl14'
    S = pd.read_csv(f'{R0}/summary.csv')
    if os.path.isfile(f'{R1}/summary.csv'):
        S = pd.concat([S, pd.read_csv(f'{R1}/summary.csv').query("method != 'DeltaFiLM-C'")])
    else:
        print('MISSING external baselines')

    def get(arm, m, col):
        if col in ('pd_eq', 'pd_eq_c2'):
            return AN[KEY[m]]['pd' if col == 'pd_eq' else 'pd_c2']
        r = S[(S.arm == arm) & (S.proto == 'mixed') & (S.method == m)]
        return float(r[col].iloc[0]) if len(r) and col in r and pd.notna(r[col].iloc[0]) else np.nan
    groups = [('Published (re-implemented), power-blind', ['Pearson', 'NP, age-whitened', 'NeuralPred', 'LiteNP-Net', 'FCN-Siamese', 'CNN-Siamese']),
              ('Ours, power-blind', ['DeltaFiLM-CSI', 'DeltaFiLM-I']),
              ('Context', ['Pair-MLP+ctx', 'Pair-MLP+ctx (ACA)', 'DeltaFiLM (ACA)']), ('Certified', ['DeltaFiLM-C'])]
    added = {'NP, age-whitened', 'NeuralPred', 'LiteNP-Net', 'FCN-Siamese'}
    TEX = {'Pearson': 'Pearson~\\cite{liu2018finegrained}', 'NP, age-whitened': 'NP, age-whitened~\\cite{xiao2008timevariant}',
           'NeuralPred': 'NeuralPred~\\cite{guo2026consecutive,cheng2026apeg}', 'LiteNP-Net': 'LiteNP-Net~\\cite{guo2026litenp}',
           'FCN-Siamese': 'FCN-Siamese~\\cite{zhang2025sliding}', 'CNN-Siamese': 'CNN-Siamese~\\cite{guo2025synthetic}',
           'DeltaFiLM-CSI': 'DeltaFiLM-CSI', 'DeltaFiLM-I': 'DeltaFiLM-I', 'Pair-MLP+ctx': 'Pair-MLP+ctx, conv.',
           'Pair-MLP+ctx (ACA)': 'Pair-MLP+ctx, ACA', 'DeltaFiLM (ACA)': 'DeltaFiLM, ACA', 'DeltaFiLM-C': '\\textbf{DeltaFiLM-C}'}
    cols = [('A', 'auc'), ('A', 'auc_c2'), ('A', 'pd_eq'), ('A', 'pd_eq_c2'), ('A', 'pd_t1_0.01'), ('A', 'far_t1_0.01'), ('B', 'auc'), ('B', 'auc_c2')]
    AN = json.load(open(f'{W}/res/analyses_v15.json'))['C']['per_method']
    KEY = {'Pearson': 'pearson', 'NP, age-whitened': 'npw_age', 'NeuralPred': 'neuralpred', 'LiteNP-Net': 'litenp', 'FCN-Siamese': 'fcn',
           'CNN-Siamese': 'cnn', 'DeltaFiLM-CSI': 'dfm3_csi', 'DeltaFiLM-I': 'dfm2i', 'Pair-MLP+ctx': 'mlp_ctx',
           'Pair-MLP+ctx (ACA)': 'mlp_ctx_aca', 'DeltaFiLM (ACA)': 'dfm5', 'DeltaFiLM-C': 'dfm6c'}
    ms = [m for _, g in groups for m in g]
    V = {m: [get(a, m, c) for a, c in cols] for m in ms}
    best = [max(round(V[m][j], 3) for m in ms if V[m][j] == V[m][j]) for j in range(len(cols))]
    fa = lambda v, j: '--' if v != v else (('\\textbf{%s}' if round(v, 3) == best[j] else '%s') % f'{v:.3f}'.replace('0.', '.', 1))
    fp = lambda v: '--' if v != v else f'{100 * v:.1f}'
    fpb = lambda v, j: '--' if v != v else (('\\textbf{%s}' if round(v, 3) == best[j] else '%s') % f'{100 * v:.1f}')
    L = ['\\begin{tabular}{@{}lcccccccc@{}}', '\\toprule',
         ' & \\multicolumn{6}{c}{Arm A: zero-shot, 15 streams} & \\multicolumn{2}{c}{Arm B: re-trained, 5 streams}\\\\',
         '\\cmidrule(lr){2-7}\\cmidrule(l){8-9}',
         ' & & & \\multicolumn{2}{c}{$P_D$, equal 1\\% FAR} & \\multicolumn{2}{c}{transferred threshold} & & \\\\',
         '\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}',
         'Detector & AUC & AUC, C2$^\\star$ & clean & C2$^\\star$ & $P_D$ & FAR & AUC & AUC, C2$^\\star$\\\\', '\\midrule']
    for gi, (gn, g) in enumerate(groups):
        if gi:
            L.append('\\addlinespace[2pt]')
        L.append('\\multicolumn{9}{@{}l}{\\emph{%s}}\\\\' % gn)
        for m in g:
            v = V[m]
            L.append(TEX[m] + ('$^\\ddagger$' if m in added else '') + ' & ' + ' & '.join(
                [fa(v[0], 0), fa(v[1], 1), fpb(v[2], 2), fpb(v[3], 3), fp(v[4]), fp(v[5]), fa(v[6], 6), fa(v[7], 7)]) + '\\\\')
    fA = get('A', 'DeltaFiLM-C', 'cert_floor'); fB = get('B', 'DeltaFiLM-C', 'cert_floor')
    L += ['\\midrule', 'DeltaFiLM-C, certified floor $F$ & & %s & & & & & & %s\\\\' % (f'{fA:.3f}'.replace('0.', '.', 1), f'{fB:.3f}'.replace('0.', '.', 1)),
          '\\bottomrule', '\\end{tabular}']
    open(f'{OUT}/ext_v15.tex', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
    json.dump(V, open(f'{W}/res/ext_v15.json', 'w'), indent=1, default=float)


def robust():
    """Table 8: equal-FAR closed loop and sensitivity of the comparisons to the resampling unit (res/analyses_v15.json)."""
    A = json.load(open(f'{W}/res/analyses_v15.json'))
    B, Cs, D = A['B'], A['C']['sens'], A['D']
    A16 = json.load(open(f'{W}/res/analyses_v16.json'))
    nm = {'pearson': 'Pearson', 'npw_age': 'NP, age-whitened', 'neuralpred': 'NeuralPred', 'litenp': 'LiteNP-Net',
          'fcn': 'FCN-Siamese', 'cnn': 'CNN-Siamese'}
    g = lambda x: f'{x:+.3f}'.replace('0.', '.', 1).replace('-', '$-$')
    ci = lambda c: '[' + g(c[0]) + ', ' + g(c[1]) + ']'
    pp = lambda x: f'{100 * x:.1f}'
    L = [r'\begin{tabular}{@{}l ccc c ccc@{}}', r'\toprule',
         r' & \multicolumn{3}{c}{Benchmark: $\Delta$AUC under C2$^\star$} & Closed loop & \multicolumn{3}{c}{External, Arm A: $\Delta$AUC, clean}\\',
         r'\cmidrule(lr){2-4}\cmidrule(lr){5-5}\cmidrule(l){6-8}',
         r'Detector & mean [capture CI] & wins & LOEO min & $P_D$, equal 1\% FAR & mean [two-way CI] & LORO min & LOTO min\\', r'\midrule']
    L.append(r'\textbf{DeltaFiLM-C} & -- & -- & -- & \textbf{%s} & -- & -- & --\\' % pp(D['dfm6c']['0.01']['pd']))
    for m in PUB:
        b, c = B[m], Cs[m]['auc']
        L.append(f"{nm[m]} & {g(b['mean'])} {ci(b['ci_capture'])} & {b['wins']}/28 & {g(b['loeo_min'])} & {pp(D[m]['0.01']['pd'])} & "
                 f"{g(c['mean'])} {ci(A16[m]['auc']['twoway'])} & {g(c['loro'][0])} & {g(c['loto'][0])}\\\\")
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{OUT}/robust_v16.tex', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))


if __name__ == '__main__':
    for a in sys.argv[1:]:
        globals()[a]()
