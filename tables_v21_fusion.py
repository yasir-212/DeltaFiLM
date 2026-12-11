"""v21: Table 4 (fusion rule) = fusion_v8 plus the monotone-in-evidence baselines (review P1-1).
Clean / C2* AUC (five-seed ensembles, mean per capture) and F_M (certified AUC floor at the box corner of E) from
res/mono_v21.json, P_mixed seed mean from the same file, P_D at 1% FAR (clean, C2*) with LOCO thresholds from
res/security/eqfar/loco_v8.json. Writes paper_v19/tables/fusion_v21.tex"""
import json
W = '/home/claude/work'
src = open(f'{W}/paper_v19/tables/fusion_v8.tex').read().split('\n')
M = json.load(open(f'{W}/res/mono_v21.json'))
L = json.load(open(f'{W}/res/security/eqfar/loco_v8.json'))
f4 = lambda x: f'{x:.4f}'.lstrip('0')
rows = []
for name, label, ev in (('dfmM3', 'DeltaFiLM-M', 'monotone'), ('dfmM5', 'DeltaFiLM-M, lifted', 'monotone, lifted')):
    m, l = M[name], L[name]['pooled'][1]
    rows.append(f"{label} & reference-side state (FiLM) & adv.\\ ACA + aux. & {ev} & {f4(m['clean'])} & {f4(m['mixed_seedmean'])} & "
                f"{f4(m['adapt'])} & -- & {100 * l['pd']:.1f} & {100 * l['pd_adv']:.1f} & {f4(m['floor'])}\\\\")
out = []
for line in src:
    if line.startswith('\\bottomrule'):
        out.append('\\addlinespace')
        out.extend(rows)
    out.append(line)
open(f'{W}/paper_v19/tables/fusion_v21.tex', 'w').write('\n'.join(out))
print('\n'.join(out))
