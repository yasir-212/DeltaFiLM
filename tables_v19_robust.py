"""v19: Table 8 = robust_v16 with the benchmark interval replaced by the two-way cluster-robust (environment x separation)
95% CI and its t(3) p-value from res/analyses_v19.json (section A). Writes paper_v19/tables/robust_v19.tex"""
import json, re
import os
W = '/home/claude/work'
TD = os.environ.get('TABLES_OUT', f'{W}/paper_v19/tables')
TD = TD if TD.startswith('/') else f'{W}/{TD}'
A = json.load(open(f'{W}/res/analyses_v19.json'))['A']['dfmC_c2_vs_pub_clean']
NM = {'Pearson': 'pearson', 'NP, age-whitened': 'npw_age', 'NeuralPred': 'neuralpred', 'LiteNP-Net': 'litenp',
      'FCN-Siamese': 'fcn', 'CNN-Siamese': 'cnn'}
g = lambda x: f'{x:+.3f}'.replace('0.', '.').replace('-', '$-$')
src = open(f'{TD}/robust_v16.tex').read().split('\n'); out = []
for line in src:
    if line.startswith('\\begin{tabular}'):
        line = '\\begin{tabular}{@{}l cccc c ccc@{}}'
    elif 'Benchmark: $\\Delta$AUC under C2' in line:
        line = line.replace('\\multicolumn{3}{c}{Benchmark', '\\multicolumn{4}{c}{Benchmark')
    elif line.startswith('\\cmidrule(lr){2-4}'):
        line = '\\cmidrule(lr){2-5}\\cmidrule(lr){6-6}\\cmidrule(l){7-9}'
    elif line.startswith('Detector & mean [capture CI]'):
        line = 'Detector & mean [two-way CI] & $p$ & wins & LOEO min & $P_D$, equal 1\\% FAR & mean [two-way CI] & LORO min & LOTO min\\\\'
    elif line.startswith('\\textbf{DeltaFiLM-C}'):
        line = '\\textbf{DeltaFiLM-C} & -- & -- & -- & -- & \\textbf{78.3} & -- & -- & --\\\\'
    else:
        for k, m in NM.items():
            if line.startswith(k + ' &'):
                c = line.rstrip('\\').split(' & ')
                r = A[m]
                c[1] = f"{g(r['mean'])} [{g(r['ci'][0])}, {g(r['ci'][1])}]"
                c.insert(2, f"{r['p']:.3f}")
                line = ' & '.join(c) + '\\\\'
    out.append(line)
open(f'{TD}/robust_v19.tex', 'w').write('\n'.join(out)); print('\n'.join(out))
