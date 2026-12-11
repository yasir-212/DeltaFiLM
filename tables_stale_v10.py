import json
S = json.load(open('/home/claude/work/res/security/stale_anchor_v10.json'))
L = [r'\begin{tabular}{@{}l l c r r@{}}', r'\toprule', r'\multicolumn{5}{@{}l}{\emph{Cost on impostor-free streams}}\\',
     r'Streams & Maintenance & $q$ & station-hours & solicitations per station-hour\\', r'\midrule']
def row(lab, d, key):
    m, q = key.split('|'); r = d[key]
    return f"{lab} & {m} & {float(q):g} & {r['hours']:.2f} & {r['per_hour']:.1f} ({r['solicitations']})\\\\"
for key in ('anchored|1.0', 'chain|0.75', 'chain|0.5', 'chain|0.25'):
    L.append(row('real, test', S['test_rate'], key))
for Lk, lab in (('l10', 'real, test, 10\\% loss'), ('l30', 'real, test, 30\\% loss'), ('burst', 'real, test, bursty loss')):
    L.append(row(lab, S[f'test_rate_{Lk}'], 'chain|0.5'))
for ver in ('longrun_v9',):
    d = S.get(ver, {})
    for rx in ('A', 'B'):
        for key in [f'{rx}|chain|0.75', f'{rx}|chain|0.5', f'{rx}|chain|0.25', f'{rx}|anchored|0.5']:
            m, q = key.split('|')[1:]; r = d[key]
            L.append(f"simulated, receiver {rx} & {'anchor-first' if m == 'anchorfirst' else m} & {float(q):g} & {r['hours']:.1f} & {r['per_hour']:.2f} ({r['solicitations']})\\\\")
L += [r'\midrule', r'\multicolumn{5}{@{}l}{\emph{Jamming of the station (3\,s, five onsets per attacked test stream)}}\\',
      r'Maintenance & $q$ & median $T_{\rm s}$ (ms) & onset to solicitation, median / max (ms) & impostor frames before, median / max\\', r'\midrule']
for key, m, q in (('jam|anchored|1.0', 'anchored', 1), ('jam|chain|0.75', 'chain', 0.75), ('jam|chain|0.5', 'chain', 0.5), ('jam|chain|0.25', 'chain', 0.25)):
    r = S[key]
    L.append(f"{m} & {q:g} & {r['Ts_med_ms']:.0f} & {r['delay_med_ms']:.0f} / {r['delay_max_ms']:.0f} & {r['imp_before_med']:.0f} / {r['imp_before_max']}\\\\")
L += [r'\bottomrule', r'\end{tabular}']
open('/home/claude/work/paper_v8/supp_tables/stale_v10.tex', 'w').write('\n'.join(L)); print('\n'.join(L))
