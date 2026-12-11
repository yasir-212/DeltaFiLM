"""Typesets the pre-registered external-validation results (res_ext/zenodo14212401) for the main paper and supplement.
  python3 tables_ext_v12.py   -> paper_v8/tables/ext_v12.tex, paper_v8/supp_tables/ext_full_v12.tex, ext_streams_v12.tex
"""
import json
import os

import numpy as np
import pandas as pd

W = '/home/claude/work'
R = f'{W}/res_ext/zenodo14212401'
OUT, SUP = f'{W}/paper_v8/tables', f'{W}/paper_v8/supp_tables'
ORDER = ['Pearson', 'CNN-Siamese', 'DeltaFiLM-CSI', 'DeltaFiLM-I', 'Pair-MLP+ctx', 'Pair-MLP+ctx (ACA)', 'DeltaFiLM (ACA)', 'DeltaFiLM-C']
TEX = {'Pearson': 'Pearson~\\cite{liu2018finegrained}', 'CNN-Siamese': 'CNN-Siamese~\\cite{guo2025synthetic}', 'DeltaFiLM-CSI': 'DeltaFiLM-CSI', 'DeltaFiLM-I': 'DeltaFiLM-I',
       'Pair-MLP+ctx': 'Pair-MLP+ctx, conv.', 'Pair-MLP+ctx (ACA)': 'Pair-MLP+ctx, ACA', 'DeltaFiLM (ACA)': 'DeltaFiLM, ACA',
       'DeltaFiLM-C': '\\textbf{DeltaFiLM-C}'}
GROUP = {'Pearson': 'Power-blind', 'CNN-Siamese': 'Power-blind', 'DeltaFiLM-CSI': 'Power-blind', 'DeltaFiLM-I': 'Power-blind',
         'Pair-MLP+ctx': 'Context', 'Pair-MLP+ctx (ACA)': 'Context', 'DeltaFiLM (ACA)': 'Context', 'DeltaFiLM-C': 'Certified'}
S = pd.read_csv(f'{R}/summary.csv')
D = pd.read_csv(f'{R}/streams.csv')
TESTS = json.load(open(f'{R}/tests.json'))
CNT = json.load(open(f'{R}/counts.json'))


def get(arm, proto, m, col):
    r = S[(S.arm == arm) & (S.proto == proto) & (S.method == m)]
    return float(r[col].iloc[0]) if len(r) and col in r and pd.notna(r[col].iloc[0]) else np.nan


def fmt(v, best=False, d=3):
    if np.isnan(v):
        return '--'
    s = f'{v:.{d}f}'.replace('0.', '.', 1) if v < 1 else f'{v:.{d}f}'
    return f'\\textbf{{{s}}}' if best else s


def pct(v, best=False):
    if np.isnan(v):
        return '--'
    s = f'{100 * v:.1f}'
    return f'\\textbf{{{s}}}' if best else s


def main_table():
    cols = [('A', 'mixed', 'auc'), ('A', 'mixed', 'auc_c2'), ('A', 'mixed', 'pd_t1_0.01'), ('A', 'mixed', 'far_t1_0.01'),
            ('B', 'mixed', 'auc'), ('B', 'mixed', 'auc_c2')]
    vals = {m: [get(a, p, m, c) for a, p, c in cols] for m in ORDER}
    best = [max(vals[m][j] for m in ORDER) for j in range(len(cols))]
    L = ['\\begin{tabular}{@{}llcccccc@{}}', '\\toprule',
         ' & & \\multicolumn{4}{c}{Arm A: zero-shot, 15 streams} & \\multicolumn{2}{c}{Arm B: re-trained, 5}\\\\',
         '\\cmidrule(lr){3-6}\\cmidrule(l){7-8}',
         'Class & Detector & AUC & AUC, C2$^\\star$ & $P_D$ (\\%) & FAR (\\%) & AUC & AUC, C2$^\\star$\\\\', '\\midrule']
    prev = None
    for m in ORDER:
        g = GROUP[m] if GROUP[m] != prev else ''
        if prev is not None and GROUP[m] != prev:
            L.append('\\addlinespace[2pt]')
        prev = GROUP[m]
        v = vals[m]
        cells = [fmt(v[0], v[0] == best[0]), fmt(v[1], v[1] == best[1]), pct(v[2]), pct(v[3]),
                 fmt(v[4], v[4] == best[4]), fmt(v[5], v[5] == best[5])]
        L.append(f'{g} & {TEX[m]} & ' + ' & '.join(cells) + '\\\\')
    fa, fb = get('A', 'mixed', 'DeltaFiLM-C', 'cert_floor'), get('B', 'mixed', 'DeltaFiLM-C', 'cert_floor')
    L += ['\\midrule', f' & DeltaFiLM-C, certified floor $F$ & & {fmt(fa)} & & & & {fmt(fb)}\\\\', '\\bottomrule', '\\end{tabular}']
    open(f'{OUT}/ext_v12.tex', 'w').write('\n'.join(L) + '\n')


def full_table():
    """Supplement: both protocols, Arm A all streams and Arm-B test streams, with transferred (T1) and LOGO (T2) thresholds."""
    L = ['\\begin{tabular}{@{}lcccccccc@{}}', '\\toprule',
         ' & \\multicolumn{2}{c}{AUC (95\\% CI)} & \\multicolumn{2}{c}{$P_D$/FAR at 1\\% (\\%)} & $P_D$ at 5\\% & \\multicolumn{3}{c}{Arm A, test streams / Arm B}\\\\',
         '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){7-9}',
         'Detector & clean & C2$^\\star$ & T1 & T2 & T2 (\\%) & A clean & B clean & B C2$^\\star$\\\\', '\\midrule']
    for proto, lab in (('mixed', '$\\Pmixed$ (15 streams; Arm-B test: 5)'), ('short', '$\\Pshort$ (5 streams; Arm-B test: 1)')):
        L.append(f'\\multicolumn{{9}}{{@{{}}l}}{{\\emph{{{lab}}}}}\\\\')
        for m in ORDER:
            r = S[(S.arm == 'A') & (S.proto == proto) & (S.method == m)].iloc[0]
            ci = lambda c: (f'{fmt(r[c])} [{fmt(eval(r[c + "_ci"])[0])}, {fmt(eval(r[c + "_ci"])[1])}]'
                            if isinstance(r.get(c + '_ci'), str) else fmt(r[c]))
            t1 = f'{pct(r["pd_t1_0.01"])}/{pct(r["far_t1_0.01"])}'
            t2 = f'{pct(r["pd_t2_0.01"])}/{pct(r["far_t2_0.01"])}'
            b = (get('B', proto, m, 'auc'), get('B', proto, m, 'auc_c2'))
            L.append(f'{TEX[m]} & {ci("auc")} & {ci("auc_c2")} & {t1} & {t2} & {pct(r["pd_t2_0.05"])} & '
                     f'{fmt(get("A_test", proto, m, "auc"))} & {fmt(b[0])} & {fmt(b[1])}\\\\')
        f = S[(S.arm == 'A') & (S.proto == proto) & (S.method == 'DeltaFiLM-C')].iloc[0]
        L.append(f'\\quad certified floor $F$ & & {fmt(f["cert_floor"])} [{fmt(eval(f["cert_floor_ci"])[0])}, {fmt(eval(f["cert_floor_ci"])[1])}] & & & & '
                 f'{fmt(get("A_test", proto, "DeltaFiLM-C", "cert_floor"))} & & {fmt(get("B", proto, "DeltaFiLM-C", "cert_floor"))}\\\\')
        if proto == 'mixed':
            L.append('\\addlinespace[3pt]')
    L += ['\\bottomrule', '\\end{tabular}']
    open(f'{SUP}/ext_full_v12.tex', 'w').write('\n'.join(L) + '\n')


def tests_table():
    lab = {'pearson': 'Pearson', 'cnn': 'CNN-Siamese', 'dfm3_csi': 'DeltaFiLM-CSI', 'dfm2i': 'DeltaFiLM-I', 'mlp_ctx': 'Pair-MLP+ctx, conv.',
           'mlp_ctx_aca': 'Pair-MLP+ctx, ACA', 'dfm5': 'DeltaFiLM, ACA'}
    L = ['\\begin{tabular}{@{}lcccccc@{}}', '\\toprule',
         ' & \\multicolumn{3}{c}{Clean AUC} & \\multicolumn{3}{c}{AUC under C2$^\\star$}\\\\', '\\cmidrule(lr){2-4}\\cmidrule(l){5-7}',
         'DeltaFiLM-C versus & $\\Delta$ & wins & $p_{\\text{Holm}}$ & $\\Delta$ & wins & $p_{\\text{Holm}}$\\\\', '\\midrule']
    w = TESTS['A|mixed']['wilcoxon']
    for k in ('pearson', 'cnn', 'dfm3_csi', 'dfm2i', 'mlp_ctx', 'mlp_ctx_aca', 'dfm5'):
        a, c = w[f'auc|dfm6c_vs_{k}'], w[f'auc_c2|dfm6c_vs_{k}']
        pf = lambda p: '$<$0.001' if p < 0.001 else f'{p:.3f}'
        L.append(f'{lab[k]} & {a["diff"]:+.4f} & {a["wins"]}/{a["n"]} & {pf(a["p_holm"])} & {c["diff"]:+.4f} & {c["wins"]}/{c["n"]} & {pf(c["p_holm"])}\\\\')
    L += ['\\bottomrule', '\\end{tabular}']
    open(f'{SUP}/ext_tests_v12.tex', 'w').write('\n'.join(L) + '\n')
    h = {k: v['hypotheses'] for k, v in TESTS.items()}
    print('hypotheses', h)


if __name__ == '__main__':
    main_table(); full_table(); tests_table()
    print({k: v for k, v in CNT.items() if not k.startswith('pairs')})
