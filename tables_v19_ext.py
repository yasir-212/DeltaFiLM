"""v19: Table 7 = ext_v15 + the pre-registered T2 rule (leave-one-recording-out conformal): clean P_D and realized FAR
at the 1% target, read from res_ext/*/summary.csv (Arm A, P_mixed). Writes paper_v19/tables/ext_v19.tex"""
import pandas as pd
import os
W = '/home/claude/work'
TD = os.environ.get('TABLES_OUT', f'{W}/paper_v19/tables')
TD = TD if TD.startswith('/') else f'{W}/{TD}'
d = pd.concat([pd.read_csv(f'{W}/res_ext/zenodo14212401/summary.csv'), pd.read_csv(f'{W}/res_ext/zenodo14212401_bl14/summary.csv')])
d = d[(d.arm == 'A') & (d.proto == 'mixed')].drop_duplicates('method').set_index('method')
ROW = {'Pearson~': 'Pearson', 'NP, age-whitened': 'NP, age-whitened', 'NeuralPred~': 'NeuralPred', 'LiteNP-Net~': 'LiteNP-Net',
       'FCN-Siamese~': 'FCN-Siamese', 'CNN-Siamese~': 'CNN-Siamese', 'DeltaFiLM-CSI &': 'DeltaFiLM-CSI', 'DeltaFiLM-I &': 'DeltaFiLM-I',
       'Pair-MLP+ctx, conv.': 'Pair-MLP+ctx', 'Pair-MLP+ctx, ACA': 'Pair-MLP+ctx (ACA)', 'DeltaFiLM, ACA': 'DeltaFiLM (ACA)',
       '\\textbf{DeltaFiLM-C}': 'DeltaFiLM-C'}
src = open(f'{TD}/ext_v15.tex').read().split('\n'); out = []
for line in src:
    if line.startswith('\\begin{tabular}'):
        line = '\\begin{tabular}{@{}lcccccccccc@{}}'
    elif line.startswith(' & \\multicolumn{6}{c}{Arm A'):
        line = ' & \\multicolumn{8}{c}{Arm A: zero-shot, 15 streams} & \\multicolumn{2}{c}{Arm B: re-trained, 5 streams}\\\\'
    elif line.startswith('\\cmidrule(lr){2-7}\\cmidrule(l){8-9}'):
        line = '\\cmidrule(lr){2-9}\\cmidrule(l){10-11}'
    elif line.startswith(' & & & \\multicolumn{2}{c}{$P_D$, equal 1\\% FAR}'):
        line = ' & & & \\multicolumn{2}{c}{$P_D$, equal 1\\% FAR} & \\multicolumn{2}{c}{T1: transferred} & \\multicolumn{2}{c}{T2: LORO conformal} & & \\\\'
    elif line.startswith('\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}'):
        line = '\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}'
    elif line.startswith('Detector & AUC & AUC, C2'):
        line = 'Detector & AUC & AUC, C2$^\\star$ & clean & C2$^\\star$ & $P_D$ & FAR & $P_D$ & FAR & AUC & AUC, C2$^\\star$\\\\'
    elif line.startswith('\\multicolumn{9}'):
        continue  # group rows dropped in v19 (groups named in the caption)
    elif line.startswith('DeltaFiLM-C, certified floor'):
        line = 'DeltaFiLM-C, certified floor $F$ & & .956 & & & & & & & & .968\\\\'
    else:
        for k, m in ROW.items():
            if line.startswith(k):
                cells = line.rstrip('\\').split(' & ')
                r = d.loc[m]; t2 = [f"{100 * r['pd_t2_0.01']:.1f}", f"{100 * r['far_t2_0.01']:.1f}"]
                cells = cells[:7] + t2 + cells[7:]
                line = ' & '.join(cells)
                if not line.endswith('\\\\'):
                    line += '\\\\'
                break
    out.append(line)
open(f'{TD}/ext_v19.tex', 'w').write('\n'.join(out))
print('\n'.join(out))
