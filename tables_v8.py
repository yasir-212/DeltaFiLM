"""v8 tables for the single-column Computer Networks manuscript; every number is read from result files.
Usage: python tables_v8.py main fusion attacks eqfar sig ..."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/work')
from dfv2 import metrics as Mx
T = '/home/claude/work/res/tables/HY'; SEC = '/home/claude/work/res/security'
OUT = '/home/claude/work/paper_v8/tables'; SUP = '/home/claude/work/paper_v8/supp_tables'
os.makedirs(OUT, exist_ok=True); os.makedirs(SUP, exist_ok=True)
P0 = json.load(open('/home/claude/work/res/params.json'))
PARAMS = {**P0, 'pearson': 0, 'euclid': 0, 'npw': 0, 'npw_age': 0, 'linpred': 0, 'dfm2i': 65653}
NAME = {'pearson': 'Pearson~\\cite{liu2018finegrained}', 'npw_age': 'NP, age-whitened~\\cite{xiao2008timevariant}',
        'neuralpred': 'NeuralPred (adapt.~\\cite{guo2026consecutive,cheng2026apeg})', 'litenp': 'LiteNP-Net~\\cite{guo2026litenp}',
        'cnn': 'CNN-Siamese~\\cite{guo2025synthetic}', 'fcn': 'FCN-Siamese~\\cite{zhang2025sliding}', 'mlp': 'Pair-MLP (CSI)',
        'dfm3_csi': 'DeltaFiLM-CSI', 'mlp_ctx': 'Pair-MLP+ctx, conventional', 'mlp_ctx_aca': 'Pair-MLP+ctx, ACA',
        'mlp_ctx_adv': 'Pair-MLP+ctx, adv.\\ ACA', 'dfm5': '\\textbf{DeltaFiLM}', 'dfm2i': 'DeltaFiLM-I (attacker-indep.)',
        'mlp6c': '\\textbf{Pair-MLP-C}', 'dfm6c': '\\textbf{DeltaFiLM-C}', 'dfm5_noaca': 'DeltaFiLM, conventional',
        'gbdt_ctx': 'GBDT+ctx'}


def f4(x): return f'{x:.4f}'.lstrip('0') if abs(x) < 1 else f'{x:.4f}'
def f3(x): return f'{x:.3f}'.lstrip('0') if abs(x) < 1 else f'{x:.3f}'
def pct(x): return f'{100 * x:.1f}'
def B(s, flag): return r'\textbf{%s}' % s if flag else s


def bestmask(vals, hi=True, nd=4):
    v = np.round(np.array(vals, float), nd); b = np.nanmax(v) if hi else np.nanmin(v)
    return [x == b for x in v]


def load_seed_tables():
    s = pd.read_csv(f'{T}/main_short_seeds.csv').set_index('method')
    x = pd.read_csv(f'{T}/main_mixed_seeds.csv').set_index('method')
    s8 = pd.read_csv(f'{T}/v8_short_seeds.csv').set_index('method'); x8 = pd.read_csv(f'{T}/v8_mixed_seeds.csv').set_index('method')
    for m in s8.index:
        if m not in s.index:
            s.loc[m] = s8.loc[m]; x.loc[m] = x8.loc[m]
    return s, x


def main():
    s, x = load_seed_tables()
    lo = json.load(open(f'{SEC}/eqfar/loco_all_v10.json'))
    groups = [('Training-free and channel prediction', ['pearson', 'npw_age', 'neuralpred']),
              ('Learned, CSI only (published, re-implemented)', ['litenp', 'cnn', 'fcn']),
              ('Learned, CSI only', ['mlp', 'dfm3_csi']),
              ('Learned, CSI + context, conventional training', ['mlp_ctx']),
              ('Capability-aware training (ours)', ['mlp_ctx_aca', 'mlp_ctx_adv', 'dfm5']),
              ('Attacker-independent baseline and certified fusion (ours)', ['dfm2i', 'mlp6c', 'dfm6c'])]
    rows = [m for _, ms in groups for m in ms]
    cols = [('auc', True, 4), ('auc_min', True, 3), ('auc_q', True, 3), ('eer', False, 3)]
    bm = {k: dict(zip(rows, bestmask([s.loc[m, k] for m in rows], hi, nd))) for k, hi, nd in cols}
    bmx = dict(zip(rows, bestmask([x.loc[m, 'auc'] for m in rows], True, 4)))
    pd05 = {m: lo[m]['0.005']['pd'] for m in rows}; pd1 = {m: lo[m]['0.01']['pd'] for m in rows}
    b05 = dict(zip(rows, bestmask([pd05[m] for m in rows], True, 3))); b1 = dict(zip(rows, bestmask([pd1[m] for m in rows], True, 3)))
    L = [r'\begin{tabular}{@{}l c c c c c c c r@{}}', r'\toprule',
         r' & \multicolumn{3}{c}{$\Pshort$ AUC} & EER & \multicolumn{2}{c}{$P_D$ (\%) at FAR} & $\Pmixed$ & \\', r'\cmidrule(lr){2-4}\cmidrule(lr){6-7}',
         r'Detector & mean$\pm$sd & min & $0.25\lambda_0$ & (\%) & 0.5\% & 1\% & AUC & Params\\', r'\midrule']
    for g, ms in groups:
        L.append(r'\multicolumn{9}{@{}l}{\emph{%s}}\\' % g)
        for m in ms:
            r = s.loc[m]
            sd = f'$\\pm${r.auc_sd:.4f}'.replace('0.', '.') if r.n_seeds > 1 else ''
            L.append(' & '.join([NAME[m], B(f4(r.auc), bm['auc'][m]) + sd, B(f3(r.auc_min), bm['auc_min'][m]), B(f3(r.auc_q), bm['auc_q'][m]),
                                 B(pct(r.eer), bm['eer'][m]), B(pct(pd05[m]), b05[m]), B(pct(pd1[m]), b1[m]),
                                 B(f4(x.loc[m, 'auc']), bmx[m]), f'{PARAMS.get(m, 0):,}']) + r'\\')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{OUT}/main_v10.tex', 'w').write('\n'.join(L)); print('\n'.join(L))


def capture_auc(name, key):
    z = np.load(f'{SEC}/eqfar/{name}.npz'); files = sorted({k.split('|')[0] for k in z.files})
    return float(np.mean([Mx.auc(z[f'{f}|y'], z[f'{f}|{key}']) for f in files]))


def fusion():
    e8 = pd.read_csv(f'{T}/v8_short_ensemble.csv').set_index('method'); x8 = pd.read_csv(f'{T}/v8_mixed_seeds.csv').set_index('method')
    loco = json.load(open(f'{SEC}/eqfar/loco_v8.json'))
    ph = json.load(open(f'{SEC}/sigattack/report_phys.json'))['res']
    ab = json.load(open('/home/claude/work/res/abl_cert_v7.json'))['res']
    rows = [('dfm3_csi', 'none', 'conventional', 'none'), ('dfm2i', 'reference-side state (FiLM)', 'conventional', 'none'),
            ('dfm5_noaca', 'all context (FiLM + path)', 'conventional', 'free'), ('dfm5', 'all context (FiLM + path)', 'adv.\\ ACA', 'free'),
            ('dfm6c', 'reference-side state (FiLM)', 'adv.\\ ACA + aux.', 'certified'),
            ('dfm6c_late', 'reference-side state (late)', 'adv.\\ ACA + aux.', 'certified'),
            ('dfm6c_nofilm', 'none', 'adv.\\ ACA + aux.', 'certified')]
    lab = {'dfm3_csi': 'DeltaFiLM-CSI', 'dfm2i': 'DeltaFiLM-I', 'dfm5_noaca': 'DeltaFiLM, conv.', 'dfm5': 'DeltaFiLM',
           'dfm6c': 'DeltaFiLM-C', 'dfm6c_late': 'DeltaFiLM-C, late', 'dfm6c_nofilm': 'DeltaFiLM-C, no state'}
    vals = {}
    for m, *_ in rows:
        c2 = capture_auc(m, 'adapt')
        vals[m] = dict(clean=e8.loc[m, 'auc'], mixed=x8.loc[m, 'auc'], c2=c2,
                       sig=ph[m]['auc_phys'] if m in ph else np.nan,
                       pd=loco[m]['pooled'][1]['pd'], pda=loco[m]['pooled'][1]['pd_adv'],
                       F=ab[m]['auc_floor'] if m in ab else np.nan)
    keys = ['clean', 'mixed', 'c2', 'sig', 'pd', 'pda', 'F']
    bm = {k: dict(zip(vals, bestmask([vals[m][k] for m in vals], True, 4))) for k in keys}
    L = [r'\begin{tabular}{@{}l l l l c c c c c c c@{}}', r'\toprule',
         r' & & & & \multicolumn{4}{c}{AUC} & \multicolumn{2}{c}{$P_D$@1\% (\%)} & \\', r'\cmidrule(lr){5-8}\cmidrule(lr){9-10}',
         r'Detector & State in CSI term & Training & Power evidence & clean & $\Pmixed$ & C2$^\star$ & signal & clean & C2$^\star$ & $F$\\', r'\midrule']
    for m, st, tr, ev in rows:
        v = vals[m]
        cell = lambda k, fmt: '--' if v[k] != v[k] else B(fmt(v[k]), bm[k][m])
        L.append(' & '.join([lab[m], st, tr, ev, cell('clean', f4), cell('mixed', f4), cell('c2', f4), cell('sig', f4),
                             cell('pd', pct), cell('pda', pct), cell('F', f4)]) + r'\\')
        if m in ('dfm2i', 'dfm5'):
            L.append(r'\addlinespace')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{OUT}/fusion_v8.tex', 'w').write('\n'.join(L)); print('\n'.join(L))
    json.dump(vals, open('/home/claude/work/res/fusion_v8.json', 'w'), indent=1, default=float)


def attacks():
    d = pd.read_csv(f'{SEC}/attacks_v4.csv')
    rows = ['pearson', 'cnn', 'dfm3_csi', 'dfm2i', 'mlp_ctx', 'dfm5_noaca', 'mlp_ctx_adv', 'dfm5', 'mlp6c', 'dfm6c']
    lab = {**NAME, 'dfm2i': 'DeltaFiLM-I', 'mlp_ctx': 'Pair-MLP+ctx, conv.', 'dfm5_noaca': 'DeltaFiLM, conv.',
           'mlp_ctx_adv': 'Pair-MLP+ctx, adv.\\ ACA', 'pearson': 'Pearson', 'cnn': 'CNN-Siamese~\\cite{guo2025synthetic}'}
    cols = [('clean', 'clean'), ('power_adapt', 'C2$^\\star$'), ('shape1', 'C4'), ('adapt+shape1', 'C2$^\\star$+C4'),
            ('nearfield', 'C1'), ('timing', 'C3$^\\dagger$'), ('joint', 'C1--C4$^\\dagger$')]
    vals = {}
    for m in rows:
        r = d[d.method == m].set_index('attack')
        for a, _ in cols:
            if a in ('timing', 'joint'):
                rr = r[r.index.str.startswith(a + '_')].sort_values('pd5').iloc[0]; vals[(m, a)] = (rr.auc, rr.pd5)
            else:
                vals[(m, a)] = (r.loc[a, 'auc'], r.loc[a, 'pd5'])
    best = {a: max(round(vals[(m, a)][0], 3) for m in rows) for a, _ in cols}
    L = [r'\begin{tabular}{@{}l ' + 'c' * len(cols) + '@{}}', r'\toprule', 'Detector & ' + ' & '.join(c for _, c in cols) + r'\\', r'\midrule']
    for m in rows:
        cells = []
        for a, _ in cols:
            auc, p5 = vals[(m, a)]; t = f3(auc)
            cells.append((r'\textbf{%s}' % t if round(auc, 3) == best[a] else t) + f' ({pct(p5)})')
        L.append(lab[m] + ' & ' + ' & '.join(cells) + r'\\')
        if m in ('dfm2i', 'dfm5_noaca', 'dfm5'):
            L.append(r'\addlinespace')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{OUT}/attacks_v8.tex', 'w').write('\n'.join(L)); print('\n'.join(L))


def eqfar():
    loco = json.load(open(f'{SEC}/eqfar/loco_v8.json')); dep = json.load(open(f'{SEC}/eqfar/dependence_v8_loco.json'))
    al = loco['dfm6c']['alphas']
    rows = [('mlp_ctx', 'Pair-MLP+ctx, conventional'), ('dfm5_noaca', 'DeltaFiLM, conventional'), ('cnn', 'CNN-Siamese~\\cite{guo2025synthetic}'),
            ('mlp_ctx_adv', 'Pair-MLP+ctx, adv.\\ ACA'), ('dfm3_csi', 'DeltaFiLM-CSI'), ('dfm5', 'DeltaFiLM'),
            ('dfm2i', 'DeltaFiLM-I'), ('mlp6c', 'Pair-MLP-C'), ('dfm6c', '\\textbf{DeltaFiLM-C}')]
    best = [max(loco[m]['pooled'][i]['pd_adv'] for m, _ in rows) for i in range(len(al))]
    L = [r'\begin{tabular}{@{}l ' + 'c' * len(al) + '@{}}', r'\toprule',
         'Target FAR & ' + ' & '.join(f'{100*a:g}\\%' for a in al) + r'\\', r'\midrule',
         r'\multicolumn{%d}{@{}l}{\emph{Detection under C2$^\star$ (\%%), leave-one-capture-out thresholds}}\\' % (len(al) + 1)]
    for m, lab in rows:
        cells = []
        for i in range(len(al)):
            v = loco[m]['pooled'][i]['pd_adv']; t = pct(v)
            cells.append(r'\textbf{%s}' % t if abs(v - best[i]) < 1e-12 else t)
        L.append(lab + ' & ' + ' & '.join(cells) + r'\\')
    c = loco['dfm6c']
    L += [r'\midrule', r'\multicolumn{%d}{@{}l}{\emph{Certified floor of DeltaFiLM-C (\%%)}}\\' % (len(al) + 1),
          'floor (Theorem~\\ref{thm:floor}) & ' + ' & '.join(pct(c['pooled'][i]['floor']) for i in range(len(al))) + r'\\',
          '\\quad 95\\% capture-bootstrap interval & ' + ' & '.join(f"{pct(c['ci'][i]['floor'][0])}--{pct(c['ci'][i]['floor'][1])}" for i in range(len(al))) + r'\\',
          '\\quad one-sided 95\\% bound, capture bootstrap & ' + ' & '.join(pct(c['ci'][i]['floor'][2]) for i in range(len(al))) + r'\\',
          '\\quad one-sided 95\\% bound, dependency graph$^{\\ddagger}$ & ' + ' & '.join(pct(dep[str(a)]['lcb_janson']) for a in al) + r'\\',
          'achieved FAR (\\%), LOCO thresholds & ' + ' & '.join(f"{100*c['pooled'][i]['far']:.2f}" for i in range(len(al))) + r'\\',
          r'\bottomrule', r'\end{tabular}']
    open(f'{OUT}/eqfar_v8.tex', 'w').write('\n'.join(L)); print('\n'.join(L))


def loco_pd(name, key, alpha=0.01, src='sigattack'):
    from eqfar_loco_v8 import conformal_thr
    z = np.load(f'{SEC}/sigattack/{name}_phys.npz') if src == 'sigattack' else np.load(f'{SEC}/eqfar/{name}.npz')
    files = sorted({k.split('|')[0] for k in z.files}); hit = n = 0
    for f in files:
        L = np.concatenate([z[f'{g}|clean'][z[f'{g}|y'] == 0] for g in files if g != f]); t = conformal_thr(L, alpha)
        y = z[f'{f}|y']; hit += int((z[f'{f}|{key}'][y == 1] > t).sum()); n += int((y == 1).sum())
    return hit / n


def sig():
    ph = json.load(open(f'{SEC}/sigattack/report_phys.json'))['res']; orc = json.load(open(f'{SEC}/sigattack/report.json'))['res']
    loco = json.load(open(f'{SEC}/eqfar/loco_v8.json'))
    rows = [('dfm6c', '\\textbf{DeltaFiLM-C}'), ('mlp6c', 'Pair-MLP-C'), ('dfm5', 'DeltaFiLM'), ('dfm2i', 'DeltaFiLM-I'),
            ('mlp_ctx_adv', 'Pair-MLP+ctx, adv.\\ ACA'), ('dfm5_noaca', 'DeltaFiLM, conventional'), ('mlp_ctx', 'Pair-MLP+ctx, conventional'),
            ('dfm3_csi', 'DeltaFiLM-CSI'), ('cnn', 'CNN-Siamese~\\cite{guo2025synthetic}')]
    V = {}
    for m, _ in rows:
        V[m] = dict(clean=ph[m]['auc_clean'], c2=capture_auc(m, 'adapt'), sig=ph[m]['auc_phys'], orc=orc[m]['auc_sig'] if m in orc else np.nan,
                    pdc=loco_pd(m, 'clean'), pda=loco[m]['pooled'][1]['pd_adv'], pds=loco_pd(m, 'phys'))
    keys = ['clean', 'c2', 'sig', 'orc', 'pdc', 'pda', 'pds']
    bm = {k: dict(zip(V, bestmask([V[m][k] for m in V], True, 4))) for k in keys}
    L = [r'\begin{tabular}{@{}l c c c c c c c@{}}', r'\toprule',
         r' & \multicolumn{4}{c}{Mean AUC} & \multicolumn{3}{c}{$P_D$ at 1\% FAR (\%)}\\', r'\cmidrule(lr){2-5}\cmidrule(l){6-8}',
         r'Detector & clean & C2$^\star$ & signal & oracle & clean & C2$^\star$ & signal\\', r'\midrule']
    for m, lab in rows:
        v = V[m]; cell = lambda k, fmt: '--' if v[k] != v[k] else B(fmt(v[k]), bm[k][m])
        L.append(' & '.join([lab] + [cell(k, f4) for k in ('clean', 'c2', 'sig', 'orc')] + [cell(k, pct) for k in ('pdc', 'pda', 'pds')]) + r'\\')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{OUT}/sig_v8.tex', 'w').write('\n'.join(L)); print('\n'.join(L))
    json.dump(V, open('/home/claude/work/res/sig_v8.json', 'w'), indent=1, default=float)


def security():
    """merged capability-graded attack table: AUC per capability + signal-level, and P_D at 1% FAR (LOCO)."""
    d = pd.read_csv(f'{SEC}/attacks_v4.csv'); S = json.load(open('/home/claude/work/res/sig_v8.json'))
    loco = json.load(open(f'{SEC}/eqfar/loco_v8.json'))
    rows = ['pearson', 'cnn', 'dfm3_csi', 'dfm2i', 'mlp_ctx', 'dfm5_noaca', 'mlp_ctx_adv', 'dfm5', 'mlp6c', 'dfm6c']
    lab = {**NAME, 'dfm2i': 'DeltaFiLM-I', 'mlp_ctx': 'Pair-MLP+ctx, conv.', 'dfm5_noaca': 'DeltaFiLM, conv.',
           'mlp_ctx_adv': 'Pair-MLP+ctx, adv.\\ ACA', 'pearson': 'Pearson', 'cnn': 'CNN-Siamese', 'dfm3_csi': 'DeltaFiLM-CSI',
           'dfm5': '\\textbf{DeltaFiLM}', 'mlp6c': '\\textbf{Pair-MLP-C}', 'dfm6c': '\\textbf{DeltaFiLM-C}'}
    grp = {'pearson': 'P', 'cnn': 'P', 'dfm3_csi': 'P', 'dfm2i': 'I', 'mlp_ctx': 'C', 'dfm5_noaca': 'C', 'mlp_ctx_adv': 'A', 'dfm5': 'A', 'mlp6c': 'R', 'dfm6c': 'R'}
    cols = ['clean', 'power_adapt', 'adapt+shape1', 'nearfield', 'timing', 'joint']
    V = {}
    for m in rows:
        r = d[d.method == m].set_index('attack'); v = {}
        for a in cols:
            if a in ('timing', 'joint'):
                rr = r[r.index.str.startswith(a + '_')].sort_values('auc').iloc[0]; v[a] = rr.auc
            else:
                v[a] = r.loc[a, 'auc']
        v['sig'] = S[m]['sig'] if m in S else float('nan')
        v['pda'] = loco[m]['pooled'][1]['pd_adv'] if m in loco else float('nan')
        v['pds'] = S[m]['pds'] if m in S else float('nan')
        V[m] = v
    keys = cols + ['sig', 'pda', 'pds']
    best = {k: max(round(V[m][k], 3 if k not in ('pda', 'pds') else 3) for m in rows if V[m][k] == V[m][k]) for k in keys}
    L = [r'\begin{tabular}{@{}l l ccccccc cc@{}}', r'\toprule',
         r' & & \multicolumn{7}{c}{Mean AUC under attack} & \multicolumn{2}{c}{$P_D$ at 1\% FAR (\%)}\\',
         r'\cmidrule(lr){3-9}\cmidrule(l){10-11}',
         r'Detector & Group & clean & C2$^\star$ & C2$^\star$+C4 & C1 & C3$^\dagger$ & C1--C4$^\dagger$ & signal & C2$^\star$ & signal\\', r'\midrule']
    gname = {'P': 'power-blind', 'I': 'attacker-indep.', 'C': 'conventional', 'A': 'capability-aware', 'R': 'certified'}
    for m in rows:
        cells = []
        for k in keys:
            x = V[m][k]
            if x != x:
                cells.append('--'); continue
            t = pct(x) if k in ('pda', 'pds') else f3(x)
            cells.append(r'\textbf{%s}' % t if round(x, 3) == best[k] else t)
        L.append(lab[m] + ' & ' + gname[grp[m]] + ' & ' + ' & '.join(cells) + r'\\')
        if m in ('dfm2i', 'dfm5_noaca', 'dfm5'):
            L.append(r'\addlinespace')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{OUT}/security_v8.tex', 'w').write('\n'.join(L)); print('\n'.join(L))
    json.dump(V, open('/home/claude/work/res/security_v8.json', 'w'), indent=1, default=float)


# McDiarmid deviation for the Monte-Carlo certificate (Jensen + bounded differences): M impostor pairs, R draws, 15 noisy steps
M_IMP, R_DRAWS, N_STEPS, ETA = 6976, 128, 15, 0.05
EPS = float(np.sqrt(np.log(1 / ETA) * N_STEPS / (2 * M_IMP * R_DRAWS)))


def cert():
    """v9 certificate table for DeltaFiLM-C: power readings (Thm 2) and continuous-age timing / over-the-air (Cor. 1, IBP)."""
    loco = json.load(open(f'{SEC}/eqfar/loco_v8.json')); c = loco['dfm6c']; al = c['alphas']; n = len(al)
    nf = json.load(open(f'{SEC}/sigattack/noisefloor_v8.json'))['dfm6c']; jf = nf['tags'].index('fixed')
    ib = json.load(open(f'{SEC}/sigattack/cert_ibp_v9.json'))
    tm = ib['dfm6c|timing|A20|W0.25']; jt = ib.get('dfm6c|joint|A20|W1')
    row = lambda lab, xs: lab + ' & ' + ' & '.join(xs) + r'\\'
    L = [r'\begin{tabular}{@{}l ' + 'c' * n + '@{}}', r'\toprule',
         'Target FAR & ' + ' & '.join(f'{100*a:g}\\%' for a in al) + r'\\', r'\midrule',
         r'\multicolumn{%d}{@{}l}{\emph{Power readings forged (C2$^\star$)}}\\' % (n + 1),
         row('measured detection under C2$^\\star$', [pct(c['pooled'][i]['pd_adv']) for i in range(n)]),
         row('certified floor (Theorem~\\ref{thm:floor})', [pct(c['pooled'][i]['floor']) for i in range(n)]),
         row('\\quad one-sided 95\\% bound, capture bootstrap', [pct(c['ci'][i]['floor'][2]) for i in range(n)]),
         r'\midrule', r'\multicolumn{%d}{@{}l}{\emph{Timing and over-the-air power (Corollary~\ref{cor:ext}), continuous ages up to $A_{\rm op}=20$\,ms}}\\' % (n + 1),
         row('timing, certified', [pct(x) for x in tm['timing_cont']]),
         row('\\quad one-sided 95\\% bound, capture bootstrap', [pct(x) for x in tm['timing_cont_boot95']]),
         row('over-the-air power (measured ages), Monte-Carlo', [pct(nf['mc_estimate'][jf][i]) for i in range(n)]),
         row('\\quad certified (95\\%)$^{\\S}$', [pct(nf['mc_estimate'][jf][i] - EPS) for i in range(n)])]
    if jt:
        L += [row('timing and over-the-air power, Monte-Carlo', [pct(x) for x in jt['mc_estimate']]),
              row('\\quad certified (95\\%)$^{\\S}$', [pct(x - EPS) for x in jt['mc_estimate']])]
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{OUT}/cert_v8.tex', 'w').write('\n'.join(L)); print('\n'.join(L))


def op(main_rows=None, full=False):
    """closed-loop operation table from res/security/stream_v8/report.json."""
    R = json.load(open('/home/claude/work/res/security/stream_v8/report.json')); runs = R['runs']
    lab = {'dfm6c': 'DeltaFiLM-C', 'dfm2i': 'DeltaFiLM-I', 'dfm3_csi': 'DeltaFiLM-CSI', 'cnn': 'CNN-Siamese',
           'mlp_ctx': 'Pair-MLP+ctx, conv.', 'dfm5': 'DeltaFiLM', 'mlp6c': 'Pair-MLP-C'}
    mlab = lambda m: {'ver1': 'anchored, $q=1$', 'ver0.5': 'anchored, $q=0.5$', 'ver0.25': 'anchored, $q=0.25$', 'fresh': 'fresh'}[m]
    rows = main_rows or [('ver1', 'dfm6c'), ('ver1', 'dfm2i'), ('ver1', 'dfm3_csi'), ('ver1', 'cnn'), ('ver1', 'mlp_ctx'),
                         ('fresh', 'dfm6c')]
    if full:
        order = {'ver1': 0, 'ver0.5': 1, 'ver0.25': 2, 'fresh': 3}; nm = ['dfm6c', 'dfm2i', 'mlp6c', 'dfm5', 'mlp_ctx', 'dfm3_csi', 'cnn']
        rows = sorted([tuple(k.split('|')) for k in runs], key=lambda t: (order[t[0]], nm.index(t[1])))
    cap = r' & captured (\%)' if full else ''
    L = [r'\begin{tabular}{@{}l l c ccc cc%s ccc@{}}' % ('c' if full else ''), r'\toprule',
         r' & & & \multicolumn{3}{c}{Impostor-free streams} & \multicolumn{%d}{c}{$P_D$ per frame (\%%)} & \multicolumn{3}{c}{Station alerts under C2$^\star$}\\' % (3 if full else 2),
         r'\cmidrule(lr){4-6}\cmidrule(lr){7-%d}\cmidrule(l){%d-%d}' % ((9, 10, 12) if full else (8, 9, 11)),
         r'Detector & Maintenance & $k_b$ & FAR (\%) & fallback (\%) & false alerts & clean & C2$^\star$' + cap + r' & streams & delay (s) & coverage (\%)\\', r'\midrule']
    prev = None
    for mode, name in rows:
        k = f'{mode}|{name}'
        if k not in runs:
            continue
        r = runs[k]; h0, h1, ha = r['h0'], r['h1'], r['h1att']
        fb = '--' if mode == 'fresh' else f"{100*h0['fallback']:.1f}"
        L.append(' & '.join([lab[name], mlab(mode), str(r['kb']), f"{100*h0['frame_far']:.2f}", fb,
                             f"{h0['false_alerts']}", f"{100*h1['frame_pd']:.1f}", f"{100*ha['frame_pd']:.1f}"]
                            + ([f"{100*ha['captured']:.2f}"] if full else []) + [
                             f"{ha['alerted']}/{ha['n_streams']}", f"{ha['delay_med']:.2f}", f"{100*ha['cover']:.1f}"]) + r'\\')
        if (mode, name) == ('ver1', 'mlp_ctx') and not full:
            L.append(r'\addlinespace')
    L += [r'\bottomrule', r'\end{tabular}']
    fn = f'{SUP}/op_full_v8.tex' if full else f'{OUT}/op_v8.tex'
    open(fn, 'w').write('\n'.join(L)); print('\n'.join(L))


def op_full():
    op(full=True)


def mixed():
    """security under mixed reference ages (P_mixed, 5-100 ms; all legitimate pairs, 20% of impostor pairs)."""
    from eqfar_loco_v8 import conformal_thr
    from sklearn.metrics import roc_auc_score
    names = [('dfm3_csi', 'DeltaFiLM-CSI'), ('cnn', 'CNN-Siamese'), ('dfm2i', 'DeltaFiLM-I'), ('mlp_ctx', 'Pair-MLP+ctx, conv.'), ('dfm6c', 'DeltaFiLM-C')]
    V = {}
    for m, lab in names:
        f_ = f'{SEC}/eqfar/{m}_mixed.npz'
        if not os.path.isfile(f_):
            continue
        z = np.load(f_); files = sorted({k.split('|')[0] for k in z.files}); v = {}
        for key in ('clean', 'adapt') + (('sc',) if f'{files[0]}|sc' in z.files else ()):
            v['auc_' + key] = float(np.mean([roc_auc_score(z[f'{f}|y'], z[f'{f}|{key}']) for f in files]))
            hit = n = 0
            for f in files:
                L = np.concatenate([z[f'{g}|clean'][z[f'{g}|y'] == 0] for g in files if g != f]); t = conformal_thr(L, 0.01)
                y = z[f'{f}|y']; hit += int((z[f'{f}|{key}'][y == 1] > t).sum()); n += int((y == 1).sum())
            v['pd_' + key] = hit / n
        V[m] = v
    json.dump(V, open('/home/claude/work/res/mixed_v8.json', 'w'), indent=1)
    L = [r'\begin{tabular}{@{}l cc cc c@{}}', r'\toprule', r' & \multicolumn{2}{c}{Mean AUC} & \multicolumn{2}{c}{$P_D$ at 1\% FAR (\%)} & certified\\',
         r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}', r'Detector & clean & C2$^\star$ & clean & C2$^\star$ & floor (\%)\\', r'\midrule']
    for m, lab in names:
        if m not in V:
            continue
        v = V[m]
        L.append(' & '.join([lab, f4(v['auc_clean']), f4(v['auc_adapt']), pct(v['pd_clean']), pct(v['pd_adapt']), pct(v['pd_sc']) if 'pd_sc' in v else '--']) + r'\\')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{SUP}/mixed_v8.tex', 'w').write('\n'.join(L)); print('\n'.join(L)); print(json.dumps(V, indent=1))


def ota():
    """full timing/over-the-air certificate table (supplement)."""
    nf = json.load(open(f'{SEC}/sigattack/noisefloor_v8.json'))['dfm6c']; T = nf['tags']; al = nf['alphas']
    lab = lambda t: 'measured age (power only)' if t == 'fixed' else r'$a\le%s$\,ms' % t
    L = [r'\begin{tabular}{@{}l l ' + 'c' * len(al) + '@{}}', r'\toprule',
         r'Envelope & Quantity & ' + ' & '.join(f'{100*a:g}\\%' for a in al) + r'\\', r'\midrule']
    for j, t in enumerate(T):
        rows = [('timing only ($D=0$)', nf['timing_only'][j]), ('Monte-Carlo estimate', nf['mc_estimate'][j]),
                ('certificate, this sample (95\\%)', [max(0, x) for x in nf['sample_certificate'][j]]),
                ('certificate, population (90\\%)', [max(0, x) for x in nf['population_bound_90'][j]])]
        if t == 'fixed':
            rows = rows[1:]
        for k, (q, xs) in enumerate(rows):
            L.append((lab(t) if k == 0 else '') + ' & ' + q + ' & ' + ' & '.join(pct(x) for x in xs) + r'\\')
        if j < len(T) - 1:
            L.append(r'\addlinespace')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{SUP}/ota_v8.tex', 'w').write('\n'.join(L)); print('\n'.join(L))


def cost():
    """supplementary cost table: model vs system (ap_bench_v8.json)."""
    cf = json.load(open('/home/claude/work/res/cost_final.json'))['dfm6c']; cb = json.load(open('/home/claude/work/res/cost_batch_v6.json'))['dfm6c']
    ab = json.load(open('/home/claude/work/res/ap_bench_v8.json')); st = ab['state']
    L = [r'\begin{tabular}{@{}l l r@{}}', r'\toprule', r'Level & Quantity & Value\\', r'\midrule',
         f"Model & parameters & {cf['params']:,}".replace(',', '{,}') + r'\\',
         r" & multiply--accumulate operations per frame & %.2f\,M\\" % (cf['macs'] / 1e6),
         r" & ONNX model file, 32-bit / 8-bit & 0.29 / 0.14\,MB\\",
         r" & ONNX latency, single frame & %.0f\,$\mu$s\\" % cf['onnx_us'],
         r" & ONNX throughput, batches of 256 & %.0f\,$\mu$s per frame\\" % cb['256']['us_per_frame'],
         r'\midrule']
    stb = st['reference_bytes'] + st['history_bytes'] + st['alert_bytes'] + st['counters_bytes']
    L.append(r"Station & state (reference %d\,B, score history %d\,B, alert and counters %d\,B) & %.1f\,kB\\" % (st['reference_bytes'], st['history_bytes'], st['alert_bytes'] + st['counters_bytes'], stb / 1e3))
    L.append(r'\midrule')
    for r in ab['runs']:
        L.append(r"System, %d station%s & end-to-end time per frame; offered load; CPU load & %.0f\,$\mu$s; %.0f frames/s; %.2f\\" % (r['N'], 's' if r['N'] > 1 else '', r['us_per_frame'], r['offered_fps'], r['cpu_load']))
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{SUP}/cost_v8.tex', 'w').write('\n'.join(L)); print('\n'.join(L))


def longrun():
    lr = json.load(open('/home/claude/work/res/syn/longrun_v8.json'))
    L = [r'\begin{tabular}{@{}l l c c c c c@{}}', r'\toprule',
         r'Receiver & Maintenance & station-hours & frame FAR (\%) & block-flag rate & false alerts & per station-hour [95\% CI]\\', r'\midrule']
    for rx in ('A', 'B'):
        for mode in ('anchored', 'fresh'):
            r = lr[rx][mode]
            L.append(f"{rx} & {mode} & {r['station_hours']:.2f} & {100*r['frame_far']:.2f} (max {100*r['frame_far_max']:.2f}) & {r['block_rate']:.3f} & {r['false_alerts']} & {r['per_hour']:.1f} [{r['ci95'][0]:.1f}, {r['ci95'][1]:.1f}]" + r'\\')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{SUP}/longrun_v8.tex', 'w').write('\n'.join(L)); print('\n'.join(L))


if __name__ == '__main__':
    for a in sys.argv[1:]:
        globals()[a]()
