"""v19: Table 6 from op_v17.tex without the redundant 'accepted' column (= 100 - rejected - abstained) and the 'false alerts'
column (zero in every row; stated in the caption), so that the table prints at a legible size."""
import os
W = '/home/claude/work'
TD = os.environ.get('TABLES_OUT', f'{W}/paper_v19/tables')
TD = TD if TD.startswith('/') else f'{W}/{TD}'
src = open(f'{TD}/op_v17.tex').read().split('\n'); out = []
for line in src:
    if line.startswith('\\begin{tabular}'):
        line = '\\begin{tabular}{@{}l l c cc ccc cc ccc@{}}'
    elif line.startswith(' &  &  & \\multicolumn{3}{c}{Impostor-free streams}'):
        line = ' &  &  & \\multicolumn{2}{c}{Impostor-free} & \\multicolumn{3}{c}{Impostor frames under C2$^\\star$ (\\%)} & \\multicolumn{2}{c}{Decisions (\\%)} & \\multicolumn{3}{c}{Station alerts under C2$^\\star$}\\\\'
    elif line.startswith('\\cmidrule(lr){4-6}'):
        line = '\\cmidrule(lr){4-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-10}\\cmidrule(l){11-13}'
    elif line.startswith('Detector & Maintenance'):
        line = 'Detector & Maintenance & $q$ & FAR & abstain & rejected & abstained & $P_D$ decided & verified ref. & captured & streams & delay (s) & coverage\\\\'
    elif line.startswith('\\multicolumn{15}'):
        line = line.replace('\\multicolumn{15}', '\\multicolumn{13}')
    elif ' & ' in line and not line.startswith('\\multicolumn') and not line.startswith('\\cmidrule'):
        c = line.rstrip('\\').split(' & ')
        if len(c) == 15:
            assert c[5].strip() == '0', line
            c = c[:5] + c[6:7] + c[8:]
            line = ' & '.join(c) + '\\\\'
    out.append(line)
open(f'{TD}/op_v19.tex', 'w').write('\n'.join(out)); print('\n'.join(out))
