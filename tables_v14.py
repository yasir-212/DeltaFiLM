"""v14 tables with the six published baselines in every comparison (Tables 4, 6, 7); every number is read from result files.
Usage: python tables_v14.py security op ext"""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/work')
import tables_v8 as T8
W = '/home/claude/work'
SEC = f'{W}/res/security'
OUT = os.environ.get('TABLES_OUT', f'{W}/paper_v14/tables')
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
    groups = [('Published, power-blind', PUB), ('Ours, power-blind', ['dfm3_csi', 'dfm2i']),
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
    rows = [('dfm6c', 'anchored', 1.0), ('dfm6c', 'chain', 0.75), ('dfm6c', 'chain', 0.5), ('dfm6c', 'chain', 0.25),
            ('dfm6c', 'anchorfirst', 0.5), ('dfm6c', 'anchored', 0.5), 'Other detectors, chain maintenance, $q=0.5$',
            ('dfm2i', 'chain', 0.5), ('mlp_ctx', 'chain', 0.5), ('dfm3_csi', 'chain', 0.5),
            'Published detectors, chain maintenance, $q=0.5$'] + [(m, 'chain', 0.5) for m in ['cnn', 'fcn', 'litenp', 'neuralpred', 'npw_age', 'pearson']]
    L = T10.header(False)
    L.insert(-1, r'\multicolumn{15}{@{}l}{\emph{DeltaFiLM-C, all maintenance modes}}\\')
    for r in rows:
        if isinstance(r, str):
            L.append(r'\addlinespace[2pt]'); L.append(r'\multicolumn{15}{@{}l}{\emph{%s}}\\' % r); continue
        if f'{r[0]}|none' not in T10.R:
            print('MISSING', r[0]); continue
        L.append(' & '.join([T10.LAB[r[0]], T10.ML[r[1]], f'{r[2]:g}'] + T10.cells(*r)) + r'\\')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{OUT}/op_v14.tex', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))


def ext():
    R0 = f'{W}/res_ext/zenodo14212401'; R1 = f'{W}/res_ext/zenodo14212401_bl14'
    S = pd.read_csv(f'{R0}/summary.csv')
    if os.path.isfile(f'{R1}/summary.csv'):
        S = pd.concat([S, pd.read_csv(f'{R1}/summary.csv').query("method != 'DeltaFiLM-C'")])
    else:
        print('MISSING external baselines')

    def get(arm, m, col):
        r = S[(S.arm == arm) & (S.proto == 'mixed') & (S.method == m)]
        return float(r[col].iloc[0]) if len(r) and col in r and pd.notna(r[col].iloc[0]) else np.nan
    groups = [('Published, power-blind', ['Pearson', 'NP, age-whitened', 'NeuralPred', 'LiteNP-Net', 'FCN-Siamese', 'CNN-Siamese']),
              ('Ours, power-blind', ['DeltaFiLM-CSI', 'DeltaFiLM-I']),
              ('Context', ['Pair-MLP+ctx', 'Pair-MLP+ctx (ACA)', 'DeltaFiLM (ACA)']), ('Certified', ['DeltaFiLM-C'])]
    added = {'NP, age-whitened', 'NeuralPred', 'LiteNP-Net', 'FCN-Siamese'}
    TEX = {'Pearson': 'Pearson~\\cite{liu2018finegrained}', 'NP, age-whitened': 'NP, age-whitened~\\cite{xiao2008timevariant}',
           'NeuralPred': 'NeuralPred~\\cite{guo2026consecutive,cheng2026apeg}', 'LiteNP-Net': 'LiteNP-Net~\\cite{guo2026litenp}',
           'FCN-Siamese': 'FCN-Siamese~\\cite{zhang2025sliding}', 'CNN-Siamese': 'CNN-Siamese~\\cite{guo2025synthetic}',
           'DeltaFiLM-CSI': 'DeltaFiLM-CSI', 'DeltaFiLM-I': 'DeltaFiLM-I', 'Pair-MLP+ctx': 'Pair-MLP+ctx, conv.',
           'Pair-MLP+ctx (ACA)': 'Pair-MLP+ctx, ACA', 'DeltaFiLM (ACA)': 'DeltaFiLM, ACA', 'DeltaFiLM-C': '\\textbf{DeltaFiLM-C}'}
    cols = [('A', 'auc'), ('A', 'auc_c2'), ('A', 'pd_t1_0.01'), ('A', 'far_t1_0.01'), ('B', 'auc'), ('B', 'auc_c2')]
    ms = [m for _, g in groups for m in g]
    V = {m: [get(a, m, c) for a, c in cols] for m in ms}
    best = [max(round(V[m][j], 3) for m in ms if V[m][j] == V[m][j]) for j in range(len(cols))]
    fa = lambda v, j: '--' if v != v else (('\\textbf{%s}' if round(v, 3) == best[j] else '%s') % f'{v:.3f}'.replace('0.', '.', 1))
    fp = lambda v: '--' if v != v else f'{100 * v:.1f}'
    L = ['\\begin{tabular}{@{}lcccccc@{}}', '\\toprule',
         ' & \\multicolumn{4}{c}{Arm A: zero-shot, 15 streams} & \\multicolumn{2}{c}{Arm B: re-trained, 5 streams}\\\\',
         '\\cmidrule(lr){2-5}\\cmidrule(l){6-7}',
         'Detector & AUC & AUC, C2$^\\star$ & $P_D$ (\\%) & FAR (\\%) & AUC & AUC, C2$^\\star$\\\\', '\\midrule']
    for gi, (gn, g) in enumerate(groups):
        if gi:
            L.append('\\addlinespace[2pt]')
        L.append('\\multicolumn{7}{@{}l}{\\emph{%s}}\\\\' % gn)
        for m in g:
            v = V[m]
            L.append(TEX[m] + ('$^\\ddagger$' if m in added else '') + ' & ' + ' & '.join(
                [fa(v[0], 0), fa(v[1], 1), fp(v[2]), fp(v[3]), fa(v[4], 4), fa(v[5], 5)]) + '\\\\')
    fA = get('A', 'DeltaFiLM-C', 'cert_floor'); fB = get('B', 'DeltaFiLM-C', 'cert_floor')
    L += ['\\midrule', 'DeltaFiLM-C, certified floor $F$ & & %s & & & & %s\\\\' % (f'{fA:.3f}'.replace('0.', '.', 1), f'{fB:.3f}'.replace('0.', '.', 1)),
          '\\bottomrule', '\\end{tabular}']
    open(f'{OUT}/ext_v14.tex', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
    json.dump(V, open(f'{W}/res/ext_v14.json', 'w'), indent=1, default=float)


if __name__ == '__main__':
    for a in sys.argv[1:]:
        globals()[a]()
