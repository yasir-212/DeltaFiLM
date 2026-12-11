"""v9 tables: closed-loop operation (mixed traffic), contention, long simulated sessions."""
import json, sys
import numpy as np
OUT = '/home/claude/work/paper_v8/tables'; SUP = '/home/claude/work/paper_v8/supp_tables'
R = json.load(open('/home/claude/work/res/security/stream_v9/report_v9.json'))
LAB = {'dfm6c': 'DeltaFiLM-C', 'dfm2i': 'DeltaFiLM-I', 'dfm3_csi': 'DeltaFiLM-CSI', 'cnn': 'CNN-Siamese', 'mlp_ctx': 'Pair-MLP+ctx, conv.'}
p1 = lambda x: '--' if x != x else f'{100*x:.1f}'
p2 = lambda x: '--' if x != x else f'{100*x:.2f}'


def row(name, mode, q, loss='none', lab=None, show_q=True):
    r = R[f'{name}|{loss}'][f'{mode}|{q}']; h0, h1, ha = r['h0'], r['h1'], r['h1att']
    far = '--' if h0['legit_decisions'] == 0 else p2(h0['frame_far'])
    fb = '--' if h0['fallback'] != h0['fallback'] else p1(h0['fallback'])
    return [lab or LAB[name], mode, f'{q:g}', str(r['kb']), far, fb, str(h0['false_alerts']), p1(h1['frame_pd']), p1(ha['frame_pd']),
            p1(ha['impostor_fallback']), p1(ha['captured']), f"{ha['alerted']}/{ha['n_streams']}", f"{ha['delay_med']:.2f}", p1(ha['cover'])]


HDR = [r'\begin{tabular}{@{}l l c c cc c cc cc ccc@{}}', r'\toprule',
       r' & & & & \multicolumn{3}{c}{Impostor-free streams} & \multicolumn{4}{c}{Impostor frames (\%)} & \multicolumn{3}{c}{Station alerts under C2$^\star$}\\',
       r'\cmidrule(lr){5-7}\cmidrule(lr){8-11}\cmidrule(l){12-14}',
       r'Detector & Maintenance & $q$ & $k_b$ & FAR (\%) & abstain (\%) & false alerts & $P_D$ clean & $P_D$ C2$^\star$ & abstain & captured & streams & delay (s) & coverage (\%)\\', r'\midrule']


def op():
    rows = [('dfm6c', 'anchored', 1.0), ('dfm6c', 'chain', 0.75), ('dfm6c', 'chain', 0.5), ('dfm6c', 'chain', 0.25), ('dfm6c', 'anchored', 0.5),
            None, ('dfm2i', 'chain', 0.5), ('mlp_ctx', 'chain', 0.5), ('dfm3_csi', 'chain', 0.5), ('cnn', 'chain', 0.5)]
    L = list(HDR)
    for r in rows:
        if r is None:
            L.append(r'\addlinespace'); continue
        if f'{r[0]}|none' in R:
            L.append(' & '.join(row(*r)) + r'\\')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{OUT}/op_v9.tex', 'w').write('\n'.join(L)); print('\n'.join(L))


def op_full():
    L = list(HDR)
    for name in ['dfm6c', 'dfm2i', 'mlp_ctx', 'dfm3_csi', 'cnn']:
        if f'{name}|none' not in R:
            continue
        for mode in ('anchored', 'chain'):
            for q in (1.0, 0.75, 0.5, 0.25):
                if mode == 'chain' and q == 1.0:
                    continue
                L.append(' & '.join(row(name, mode, q)) + r'\\')
        L.append(r'\addlinespace')
    L = L[:-1] + [r'\bottomrule', r'\end{tabular}']
    open(f'{SUP}/op_full_v9.tex', 'w').write('\n'.join(L)); print('\n'.join(L))


def loss():
    L = list(HDR)
    for ls, lab in [('none', 'no loss'), ('l10', '10\\% random loss'), ('l30', '30\\% random loss'), ('burst', 'bursty loss (10\\%)')]:
        if f'dfm6c|{ls}' in R:
            L.append(' & '.join(row('dfm6c', 'chain', 0.5, ls, lab=f'DeltaFiLM-C, {lab}')) + r'\\')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{SUP}/loss_v9.tex', 'w').write('\n'.join(L)); print('\n'.join(L))


def longrun():
    lr = json.load(open('/home/claude/work/res/syn/longrun_v9.json'))
    L = [r'\begin{tabular}{@{}l l c c c c c c c@{}}', r'\toprule',
         r' & & & & & & & \multicolumn{2}{c}{False alerts per station-hour [95\% CI]}\\', r'\cmidrule(l){8-9}',
         r'Receiver & Maintenance, $q$ & $k_b$ & station-hours & FAR (\%) & abstain (\%) & flag rate, gated / plain & gated rule & ungated rule\\', r'\midrule']
    import os
    lr10 = json.load(open('/home/claude/work/res/syn/longrun_v10.json')) if os.path.isfile('/home/claude/work/res/syn/longrun_v10.json') else {}
    for rx in ('A', 'B'):
        cfgs = [(lr, c) for c in ('chain|0.75', 'chain|0.5', 'chain|0.25', 'anchored|0.5')] + [(lr10, c) for c in ('anchorfirst|0.75', 'anchorfirst|0.5', 'anchorfirst|0.25') if rx in lr10]
        for src, cfg in cfgs:
            r = src[rx][cfg]; m, q = cfg.split('|'); m = 'anchor-first' if m == 'anchorfirst' else m
            L.append(f"{rx} & {m}, {q} & {r['kb']} & {r['station_hours']:.1f} & {100*r['frame_far']:.2f} & {100*r['fallback']:.1f} & "
                     f"{r['flag_gated']:.3f} / {r['flag_plain']:.3f} & {r['per_hour']:.2f} [{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}] & "
                     f"{r['per_hour_plain']:.2f} [{r['ci95_plain'][0]:.2f}, {r['ci95_plain'][1]:.2f}]" + r'\\')
        if rx == 'A':
            L.append(r'\addlinespace')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{SUP}/longrun_v9.tex', 'w').write('\n'.join(L)); print('\n'.join(L))


if __name__ == '__main__':
    for a in sys.argv[1:]:
        globals()[a]()
