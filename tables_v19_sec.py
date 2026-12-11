"""v19: Table 5 = security_v14 without the group-label rows (groups named in the caption) and with 'DeltaFiLM, ACA'."""
import os
W = '/home/claude/work'
TD = os.environ.get('TABLES_OUT', f'{W}/paper_v19/tables')
TD = TD if TD.startswith('/') else f'{W}/{TD}'
out = []
for l in open(f'{TD}/security_v14.tex').read().split('\n'):
    if l.startswith('\\multicolumn{10}{@{}l}{\\emph{'):
        continue
    if l.startswith('DeltaFiLM & .986 & .980'):
        l = l.replace('DeltaFiLM & .986', 'DeltaFiLM, ACA & .986', 1)
    out.append(l)
open(f'{TD}/security_v19.tex', 'w').write('\n'.join(out))
