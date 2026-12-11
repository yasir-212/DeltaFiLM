"""v19: Table 3 = main_v10 + the validation-tuned published detectors (rows after their published versions), from
res/tables/HY/v19tuned_{short,mixed}_seeds.csv (analyze.py, PREFIX=v19tuned) and res/tuned_v19.json (LOCO P_D, ensembles)."""
import json, os
import pandas as pd
W = '/home/claude/work'
TD = os.environ.get('TABLES_OUT', f'{W}/paper_v19/tables')
TD = TD if TD.startswith('/') else f'{W}/{TD}'
s = pd.read_csv(f'{W}/res/tables/HY/v19tuned_short_seeds.csv').set_index('method')
x = pd.read_csv(f'{W}/res/tables/HY/v19tuned_mixed_seeds.csv').set_index('method')
T = json.load(open(f'{W}/res/tuned_v19.json'))
PARAMS = {'cnn_tuned': 476228, 'litenp_tuned': 9130, 'fcn_tuned': 264708}
f4 = lambda v: f'{v:.4f}'.lstrip('0'); f3 = lambda v: f'{v:.3f}'.lstrip('0'); pct = lambda v: f'{100 * v:.1f}'


def row(m, label):
    r = s.loc[m]
    return ' & '.join([label, f4(r.auc) + f'$\\pm${r.auc_sd:.4f}'.replace('0.', '.'), f3(r.auc_min), f3(r.auc_q), pct(r.eer),
                       pct(T[m]['pd_0.005']), pct(T[m]['pd_0.01']), f4(x.loc[m, 'auc']), f'{PARAMS[m]:,}']) + '\\\\'


AFTER = {'LiteNP-Net~': ('litenp_tuned', 'LiteNP-Net, tuned'), 'CNN-Siamese~': ('cnn_tuned', 'CNN-Siamese, tuned'),
         'FCN-Siamese~': ('fcn_tuned', 'FCN-Siamese, tuned')}
out = []
for line in open(f'{TD}/main_v10.tex').read().split('\n'):
    if line.startswith('\\multicolumn{9}{@{}l}{\\emph{'):   # group rows -> thin space (groups named in the caption)
        if 'Training-free' not in line:
            out.append('\\addlinespace[2pt]')
        continue
    line = line.replace('(attacker-indep.)', '(power-blind)')   # review A5: the CSI term ignores the power evidence
    out.append(line)
    for k, (m, lab) in AFTER.items():
        if line.startswith(k) and m in T and m in s.index:
            out.append(row(m, lab))
open(f'{TD}/main_v19.tex', 'w').write('\n'.join(out)); print('\n'.join(out))
