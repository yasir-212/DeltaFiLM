"""v20: Table 8 (closed loop) from op_v19.tex with the detector, maintenance and q columns merged into one
'Configuration' column (the detector and q of each row group are named in its group label), so that the table needs
11 instead of 13 columns and prints at a larger size. No number changes."""
import os
W = '/home/claude/work'
TD = os.environ.get('TABLES_OUT', f'{W}/paper_v19/tables')
TD = TD if TD.startswith('/') else f'{W}/{TD}'
src = open(f'{TD}/op_v19.tex').read().split('\n'); out = []
for line in src:
    if line.startswith('\\begin{tabular}'):
        line = '\\begin{tabular}{@{}l cc ccc cc ccc@{}}'
    elif line.startswith(' &  &  & \\multicolumn{2}{c}{Impostor-free}'):
        line = ' & \\multicolumn{2}{c}{Impostor-free} & \\multicolumn{3}{c}{Impostor frames under C2$^\\star$ (\\%)} & \\multicolumn{2}{c}{Decisions (\\%)} & \\multicolumn{3}{c}{Station alerts under C2$^\\star$}\\\\'
    elif line.startswith('\\cmidrule(lr){4-5}'):
        line = '\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}\\cmidrule(lr){7-8}\\cmidrule(l){9-11}'
    elif line.startswith('Detector & Maintenance'):
        line = 'Configuration & FAR & abstain & rejected & abstained & $P_D$ decided & verified ref. & captured & streams & delay (s) & coverage\\\\'
    elif line.startswith('\\multicolumn{13}'):
        line = line.replace('\\multicolumn{13}', '\\multicolumn{11}')
    elif ' & ' in line and not line.startswith(('\\multicolumn', '\\cmidrule')):
        c = line.rstrip('\\').split(' & ')
        if len(c) == 13:
            if 'DeltaFiLM-C}' in c[0]:
                first = f'{c[1]}, $q={c[2]}$'
            else:
                assert c[1] == 'chain' and c[2] == '0.5', line
                first = c[0]
            line = ' & '.join([first] + c[3:]) + '\\\\'
    out.append(line)
out = [l.replace('\\emph{DeltaFiLM-C, all maintenance modes}', '\\emph{\\textbf{DeltaFiLM-C}, all maintenance modes}') for l in out]
open(f'{TD}/op_v20.tex', 'w').write('\n'.join(out)); print('\n'.join(out))
