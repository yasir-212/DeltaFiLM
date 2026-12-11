"""v10 closed-loop tables with consistent denominators (rejected + accepted + abstained = 100% of impostor frames)."""
import json, sys
R = json.load(open('/home/claude/work/res/security/report_v10.json'))
OUT = '/home/claude/work/paper_v8/tables'; SUP = '/home/claude/work/paper_v8/supp_tables'
LAB = {'dfm6c': 'DeltaFiLM-C', 'dfm2i': 'DeltaFiLM-I', 'dfm3_csi': 'DeltaFiLM-CSI', 'cnn': 'CNN-Siamese', 'mlp_ctx': 'Pair-MLP+ctx, conv.'}
ML = {'anchored': 'anchored', 'chain': 'chain', 'anchorfirst': 'anchor-first'}
p1 = lambda x: '--' if x != x else f'{100*x:.1f}'
p2 = lambda x: '--' if x != x else f'{100*x:.2f}'


def cells(name, mode, q, loss='none', full=False):
    r = R[f'{name}|{loss}'][f'{mode}|{q}']; h0, hc, ha = r['h0'], r['h1'], r['h1att']
    nolegit = h0['legit_decisions'] == 0
    far = '--' if nolegit else p2(h0['frame_far']); ab = '--' if nolegit else p1(h0['fallback'])
    c = [far, ab, str(h0['false_alerts'])]
    if full:
        c += [p1(hc['rej'])]
    c += [p1(ha['rej']), p1(ha['acc']), p1(ha['abst']), p1(ha['pd_dec']), p1(ha['cert']), p1(ha['cap']),
          f"{ha['alerted']}/{ha['n_streams']}", f"{ha['delay_med']:.2f}", p1(ha['cover'])]
    return ([str(r['kb'])] if full else []) + c


def header(full):
    n0 = 4 if full else 3; nf = 4 if full else 3; ni = 5 if full else 4
    cols = 'l l c ' + ('c ' if full else '') + 'ccc ' + ('c' * ni) + ' cc ccc'
    a = 3 + (1 if full else 0)
    L = [r'\begin{tabular}{@{}' + cols + '@{}}', r'\toprule']
    lead = ' & ' * (a - 1)
    L.append(lead + r' & \multicolumn{3}{c}{Impostor-free streams} & \multicolumn{%d}{c}{Impostor frames under C2$^\star$ (\%%)} & \multicolumn{2}{c}{Decisions (\%%)} & \multicolumn{3}{c}{Station alerts under C2$^\star$}\\' % ni)
    s = a + 1
    L.append(r'\cmidrule(lr){%d-%d}\cmidrule(lr){%d-%d}\cmidrule(lr){%d-%d}\cmidrule(l){%d-%d}' % (s, s + 2, s + 3, s + 2 + ni, s + 3 + ni, s + 4 + ni, s + 5 + ni, s + 7 + ni))
    hd = ['Detector', 'Maintenance', '$q$'] + (['$k_b$'] if full else []) + ['FAR', 'abstain', 'false alerts'] + \
         (['rejected, clean'] if full else []) + ['rejected', 'accepted', 'abstained', '$P_D$ decided', 'verified ref.', 'captured', 'streams', 'delay (s)', 'coverage']
    L.append(' & '.join(hd) + r'\\'); L.append(r'\midrule')
    return L


def op():
    rows = [('dfm6c', 'anchored', 1.0), ('dfm6c', 'chain', 0.75), ('dfm6c', 'chain', 0.5), ('dfm6c', 'chain', 0.25), ('dfm6c', 'anchorfirst', 0.5),
            ('dfm6c', 'anchored', 0.5), None, ('dfm2i', 'chain', 0.5), ('mlp_ctx', 'chain', 0.5), ('dfm3_csi', 'chain', 0.5), ('cnn', 'chain', 0.5)]
    L = header(False)
    for r in rows:
        if r is None:
            L.append(r'\addlinespace'); continue
        L.append(' & '.join([LAB[r[0]], ML[r[1]], f'{r[2]:g}'] + cells(*r)) + r'\\')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{OUT}/op_v10.tex', 'w').write('\n'.join(L)); print('\n'.join(L))


def op_full():
    L = header(True)
    for name in ['dfm6c', 'dfm2i', 'mlp_ctx', 'dfm3_csi', 'cnn']:
        for mode in ('anchored', 'chain', 'anchorfirst'):
            for q in (1.0, 0.75, 0.5, 0.25):
                if (mode != 'anchored' and q == 1.0) or f'{mode}|{q}' not in R.get(f'{name}|none', {}):
                    continue
                if name != 'dfm6c' and (mode == 'anchorfirst' or (mode == 'anchored' and q in (0.75, 0.25))):
                    continue
                L.append(' & '.join([LAB[name], ML[mode], f'{q:g}'] + cells(name, mode, q, full=True)) + r'\\')
        L.append(r'\addlinespace')
    L = L[:-1] + [r'\bottomrule', r'\end{tabular}']
    open(f'{SUP}/op_full_v10.tex', 'w').write('\n'.join(L)); print(len(L), 'rows')


def loss():
    L = header(True)
    for mode in ('chain', 'anchorfirst'):
        for ls, lab in [('none', 'no loss'), ('l10', '10\\% random'), ('l30', '30\\% random'), ('burst', '10\\% bursty')]:
            if f'dfm6c|{ls}' in R and f'{mode}|0.5' in R[f'dfm6c|{ls}']:
                L.append(' & '.join([f'DeltaFiLM-C, {lab}', ML[mode], '0.5'] + cells('dfm6c', mode, 0.5, ls, full=True)) + r'\\')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{SUP}/loss_v10.tex', 'w').write('\n'.join(L)); print('\n'.join(L[-6:]))


if __name__ == '__main__':
    for a in sys.argv[1:]:
        globals()[a]()
