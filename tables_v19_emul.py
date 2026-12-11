"""v19: Table of the channel-emulation attack C5 from res/security/csi_emul_v19.json -> paper_v19/tables/emul_v19.tex"""
import json
import os
W = '/home/claude/work'
TD = os.environ.get('TABLES_OUT', f'{W}/paper_v19/tables')
TD = TD if TD.startswith('/') else f'{W}/{TD}'
R = json.load(open(f'{W}/res/security/csi_emul_v19.json'))
NM = [('pearson', 'Pearson~\\cite{liu2018finegrained}'), ('litenp', 'LiteNP-Net~\\cite{guo2026litenp}'),
      ('fcn', 'FCN-Siamese~\\cite{zhang2025sliding}'), ('cnn', 'CNN-Siamese~\\cite{guo2025synthetic}'),
      ('dfm2i', 'DeltaFiLM-I'), ('dfm6c', 'DeltaFiLM-C (C2$^\\star$ worst case)')]
COLS = ['none', 'latest', 'd20', 'd50', 'd100', 'd20_s01', 'd20_stale']
best = {c: max(R[m][c]['pd'] for m, _ in NM) for c in COLS}
L = ['\\begin{tabular}{@{}l ccccccc@{}}', '\\toprule',
     ' & & \\multicolumn{4}{c}{Age $\\delta$ of the attacker\'s knowledge of Bob\'s channel} & \\multicolumn{2}{c}{$\\delta=20$\\,ms, imperfect}\\\\',
     '\\cmidrule(lr){3-6}\\cmidrule(l){7-8}',
     'Detector & no C5 & newest & 20\\,ms & 50\\,ms & 100\\,ms & 10\\% error & own channel stale\\\\', '\\midrule']
for m, lab in NM:
    cells = []
    for c in COLS:
        v = 100 * R[m][c]['pd']; s = f'{v:.1f}'
        cells.append(f'\\textbf{{{s}}}' if (c != 'latest' and abs(R[m][c]['pd'] - best[c]) < 1e-12) else s)
    L.append(lab + ' & ' + ' & '.join(cells) + '\\\\')
L += ['\\bottomrule', '\\end{tabular}']
open(f'{TD}/emul_v19.tex', 'w').write('\n'.join(L))
print('\n'.join(L))
for m, _ in NM:
    print(m, {c: round(R[m][c]['auc'], 3) for c in COLS})
