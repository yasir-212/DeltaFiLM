"""Computer Networks version: new/updated tables. Usage: python tables_cn.py"""
import json
import numpy as np, pandas as pd
OUT = '/home/claude/work/paper_cn/tables'


def eqfar():
    r = json.load(open('/home/claude/work/res/security/eqfar/report.json'))
    sw = json.load(open('/home/claude/work/res/security/eqfar/sandwich_v6.json'))
    dep = json.load(open('/home/claude/work/res/security/eqfar/dependence_v7.json'))
    al = r['alphas']; R = r['res']
    z = np.load('/home/claude/work/res/security/eqfar/dfm6c.npz'); files = sorted({k.split('|')[0] for k in z.files})
    y = np.concatenate([z[f'{f}|y'] for f in files]); S = np.concatenate([z[f'{f}|clean'] for f in files])
    sc = np.concatenate([z[f'{f}|sc'] for f in files])
    L = [r'\begin{tabular}{@{}l ' + 'c' * len(al) + '@{}}', r'\toprule',
         r'Detection rate (\%) at FAR & ' + ' & '.join(f'{100*a:g}\\%' for a in al) + r'\\', r'\midrule',
         r'\multicolumn{6}{@{}l}{\emph{Guarantee of DeltaFiLM-C (holds for every power attack)}}\\',
         'certified floor (Thm.~\\ref{thm:floor}) & ' + ' & '.join(f'{100*v:.1f}' for v in R['dfm6c']['floor']) + r'\\',
         '95\\% lower confidence bound (Prop.~\\ref{prop:finite}) & ' + ' & '.join(f'{100*sw["dfm6c"]["cert"][str(a)]["lcb95"]:.1f}' for a in al) + r'\\',
         '\\quad dependence-robust (Prop.~\\ref{prop:janson}) & ' + ' & '.join(f'{100*dep[str(a)]["lcb_janson"]:.1f}' for a in al) + r'\\',
         '\\quad capture-level cluster bootstrap & ' + ' & '.join(f'{100*dep[str(a)]["lcb_cluster_boot"]:.1f}' for a in al) + r'\\',
         r'\midrule', r'\multicolumn{6}{@{}l}{\emph{Detection under the adaptive attack C2$^\star$}}\\']
    rows = [('dfm6c', '\\textbf{DeltaFiLM-C (ours)}'), ('mlp6c', '\\textbf{Pair-MLP-C (ours)}'), ('dfm5', '\\textbf{DeltaFiLM (ours)}'),
            ('mlp_ctx_adv', 'Pair-MLP+ctx, adv.\\ ACA (ours)'), ('mlp_ctx_aca', 'Pair-MLP+ctx, ACA (ours)'),
            ('mlp_ctx', 'Pair-MLP+ctx, conventional'), ('dfm3_csi', 'DeltaFiLM-CSI (power-blind)'),
            ('cnn', 'CNN-Siamese~\\cite{guo2025synthetic} (power-blind)')]
    for m, lab in rows:
        v = [100 * x for x in R[m]['adapt']]
        best = [max(100 * R[mm]['adapt'][k] for mm, _ in rows) for k in range(len(al))]
        cells = [(f'\\textbf{{{x:.1f}}}' if abs(x - b) < 1e-9 else f'{x:.1f}') for x, b in zip(v, best)]
        L.append(lab + ' & ' + ' & '.join(cells) + r'\\')
    dl = []
    for a in al:
        t = np.quantile(S[y == 0], 1 - a); Lm = y == 0
        dl.append(100 * float(((sc[Lm] <= t) & (S[Lm] > t)).mean()))
    L += [r'\midrule', '$\\delta$ of DeltaFiLM-C (pp) & ' + ' & '.join(f'{v:.2f}' for v in dl) + r'\\', r'\bottomrule', r'\end{tabular}']
    open(f'{OUT}/eqfar_cn.tex', 'w').write('\n'.join(L))
    for m, _ in rows:
        print(m, [round(100 * (1 - x), 2) for x in R[m]['adapt']], 'auc_adapt', round(R[m]['auc_adapt'], 5))




def cost():
    import os
    c = json.load(open('/home/claude/work/res/cost_final.json'))
    b = json.load(open('/home/claude/work/res/cost_batch_v6.json')) if os.path.isfile('/home/claude/work/res/cost_batch_v6.json') else {}
    rows = [('litenp', 'LiteNP-Net~\\cite{guo2026litenp}'), ('cnn', 'CNN-Siamese~\\cite{guo2025synthetic}'), ('fcn', 'FCN-Siamese~\\cite{zhang2025sliding}'),
            ('mlp_ctx_adv', 'Pair-MLP+ctx (adv.\\ ACA)'), ('dfm3_csi', 'DeltaFiLM-CSI'), ('dfm5', '\\textbf{DeltaFiLM}'),
            ('dfm6c', '\\textbf{DeltaFiLM-C}'), ('mlp6c', '\\textbf{Pair-MLP-C}')]
    L = [r'\begin{tabular}{@{}l r r r r r@{}}', r'\toprule',
         r' & & & \multicolumn{2}{c}{Latency ($\mu$s)} & Throughput\\', r'\cmidrule(lr){4-5}',
         r'Model & Params & MACs & eager & ONNX & (frames/s)\\', r'\midrule']
    for m, lab in rows:
        x = c[m]
        thr = f"{int(round(b[m]['64']['frames_per_s'], -2)):,}" if m in b else '--'
        L.append(f"{lab} & {x['params']:,} & {x['macs']:,} & {x['eager_us']:.0f} & {x['onnx_us']:.0f} & {thr}\\\\")
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{OUT}/cost_cn.tex', 'w').write('\n'.join(L))
    print('\n'.join(L))


def sandwich():
    sw = json.load(open('/home/claude/work/res/security/eqfar/sandwich_v6.json'))
    r = json.load(open('/home/claude/work/res/security/eqfar/report.json'))['res']
    L = [r'\begin{tabular}{@{}l c c c c c@{}}', r'\toprule',
         r'Model & clean AUC & $\AUC(s^{\rm C})$ & $\rho$ & floor $F$ & AUC under C2$^\star$\\', r'\midrule']
    for m, lab in [('dfm6c', 'DeltaFiLM-C'), ('mlp6c', 'Pair-MLP-C'), ('dfm5c', 'DeltaFiLM-C, no aux.\\ loss')]:
        x = sw[m]
        L.append(f"{lab} & {x['auc_clean']:.4f} & {x['auc_sc']:.4f} & {x['rho']:.4f} & {x['floor']:.4f} & {x['auc_adapt']:.4f}\\\\")
    x = r['dfm3_csi']
    L.append(f"DeltaFiLM-CSI (power-blind) & {x['auc_clean']:.4f} & -- & -- & -- & {x['auc_adapt']:.4f}\\\\")
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{OUT}/sandwich_cn.tex', 'w').write('\n'.join(L)); print('\n'.join(L))


def _cl():
    a = pd.read_csv('/home/claude/work/res/security/closedloop_v4.csv')
    b = pd.read_csv('/home/claude/work/res/security/closedloop_eqfar_v6.csv')
    b1 = b[(b.policy == 'lock') & (b.far_target == 0.01)].copy()
    d = pd.concat([a, b1], ignore_index=True)
    g = d.groupby(['method', 'policy']).agg(FAR=('FAR', 'mean'), PD=('PD', 'mean'), cap=('captures', 'sum'), nmal=('n_mal', 'sum'),
                                            fcap=('frac_captured', 'mean'), re=('reanchor_per_s', 'mean')).reset_index()
    return g


POL = [('oracle', 'oracle (genie)'), ('naive', 'naive'), ('guarded', 'guarded'), ('confirm', 'confirm-2'),
       ('aware', 'age-aware mode'), ('lock', 'fresh mode')]
NM = {'dfm3_csi': 'DeltaFiLM-CSI', 'mlp_ctx_adv': 'Pair-MLP+ctx, adv.\\ ACA', 'dfm5': '\\textbf{DeltaFiLM}',
      'dfm6c': '\\textbf{DeltaFiLM-C}', 'mlp6c': '\\textbf{Pair-MLP-C}'}


def closedloop(methods=('dfm5', 'dfm6c', 'mlp6c'), out='closedloop_cn.tex', supp=False):
    g = _cl()
    L = [r'\begin{tabular}{@{}l l r r r r r@{}}', r'\toprule',
         r'Detector & Policy & FAR (\%) & $P_D$ (\%) & Captures & Captured (\%) & Re-anch./s\\', r'\midrule']
    for k, m in enumerate(methods):
        first = True
        for pol, lab in POL:
            r = g[(g.method == m) & (g.policy == pol)]
            if len(r) == 0:
                continue
            r = r.iloc[0]
            L.append(f"{NM[m] if first else ''} & {lab} & {100*r.FAR:.1f} & {100*r.PD:.1f} & {int(r.cap):,} & {100*r.fcap:.1f} & {r.re:.2f}\\\\")
            first = False
        if k < len(methods) - 1:
            L.append(r'\midrule')
    L += [r'\bottomrule', r'\end{tabular}']
    s = '\n'.join(L)
    if supp:
        s = s.replace('\\ref{alg:ref}', '\\ref{M-alg:ref}')
        open(f'/home/claude/work/paper_cn/supp_tables/{out}', 'w').write(s)
    else:
        open(f'{OUT}/{out}', 'w').write(s)
    print(s)


def closedloop_supp():
    closedloop(('dfm3_csi', 'mlp_ctx_adv', 'dfm5', 'dfm6c', 'mlp6c'), 'closedloop_full.tex', supp=True)


def cl_curves():
    b = pd.read_csv('/home/claude/work/res/security/closedloop_eqfar_v6.csv')
    g = b.groupby(['method', 'policy', 'far_target']).agg(FAR=('FAR', 'mean'), PD=('PD', 'mean'), cap=('captures', 'sum'),
                                                            fcap=('frac_captured', 'mean'), re=('reanchor_per_s', 'mean')).reset_index()
    L = [r'\begin{tabular}{@{}l l c r r r r r@{}}', r'\toprule',
         r'Detector & Policy & target & FAR (\%) & $P_D$ (\%) & Captures & Captured (\%) & Re-anch./s\\', r'\midrule']
    pn = {'naive': 'naive', 'aware': 'age-aware mode', 'lock': 'fresh mode'}
    ms = [m for m in ['dfm5', 'dfm6c', 'mlp6c'] if m in g.method.values]
    for k, m in enumerate(ms):
        first = True
        for pol in ['naive', 'aware', 'lock']:
            x = g[(g.method == m) & (g.policy == pol)].sort_values('far_target')
            for _, r in x.iterrows():
                L.append(f"{NM[m] if first else ''} & {pn[pol]} & {100*r.far_target:g}\\% & {100*r.FAR:.1f} & {100*r.PD:.1f} & {int(r.cap):,} & {100*r.fcap:.1f} & {r.re:.2f}\\\\")
                first = False
        if k < len(ms) - 1:
            L.append(r'\midrule')
    L += [r'\bottomrule', r'\end{tabular}']
    open('/home/claude/work/paper_cn/supp_tables/closedloop_curves.tex', 'w').write('\n'.join(L))
    print(g.round(4).to_string())


def lockdesign():
    L = [r'\begin{tabular}{@{}l c r r r r@{}}', r'\toprule', r'Detector & $N_{\rm lock}$ & FAR (\%) & $P_D$ (\%) & capture prob.\ (\%) & re-anch./s\\', r'\midrule']
    for k, m in enumerate(['dfm5', 'dfm6c', 'mlp6c']):
        d = pd.read_csv(f'/home/claude/work/res/policy_design_lock_{m}.csv')
        sel = json.load(open(f'/home/claude/work/res/policy_selected_lock_{m}.json'))['L']
        for i, r in d.iterrows():
            b = (lambda s: f'\\textbf{{{s}}}') if r.L == sel else (lambda s: s)
            L.append(f"{NM[m] if i == 0 else ''} & {b(str(int(r.L)))} & {b(f'{100*r.FAR:.1f}')} & {b(f'{100*r.PD:.1f}')} & {b(f'{100*r.p_capture:.1f}')} & {b(f'{r.reanchor_per_s:.2f}')}\\\\")
        if k < 2:
            L.append(r'\midrule')
    L += [r'\bottomrule', r'\end{tabular}']
    open('/home/claude/work/paper_cn/supp_tables/lockdesign.tex', 'w').write('\n'.join(L)); print('\n'.join(L))


def operational():
    r = json.load(open('/home/claude/work/res/security/stream_v7/report_onlinecal.json'))['res']
    rows = [('dfm6c', '\\textbf{DeltaFiLM-C}'), ('mlp6c', '\\textbf{Pair-MLP-C}'), ('dfm5', '\\textbf{DeltaFiLM}'),
            ('mlp_ctx', 'Pair-MLP+ctx (conv.)'), ('dfm3_csi', 'DeltaFiLM-CSI'), ('cnn', 'CNN-Siamese~\\cite{guo2025synthetic}')]
    def cell(vals, x, fmt, hi=True):
        v = [w for w in vals if w == w]
        best = max(v) if hi else min(v)
        t = fmt.format(x) if x == x else '--'
        return f'\\textbf{{{t}}}' if x == x and abs(x - best) < 1e-12 else t
    cols = [('FAR', lambda q: 100 * q['h0']['frame_far'], '{:.1f}', False),
            ('$P_D$', lambda q: 100 * q['h1']['frame_pd'], '{:.1f}', True),
            ('$P_D^{\\rm adv}$', lambda q: 100 * q.get('h1att', q['h1'])['frame_pd'], '{:.1f}', True),
            ('capt.', lambda q: 100 * q['h1']['captured_frac'], '{:.1f}', False),
            ('alerted', lambda q: q['h1']['block']['streams_alerted'], '{:d}', True),
            ('delay', lambda q: q['h1']['block']['delay_ms_median'] / 1e3, '{:.2f}', False),
            ('cover', lambda q: 100 * q['h1']['block']['imp_frames_under_alert'], '{:.1f}', True),
            ('cover$^{\\rm adv}$', lambda q: 100 * q.get('h1att', q['h1'])['block']['imp_frames_under_alert'], '{:.1f}', True),
            ('FA/h', lambda q: q['h0']['block']['false_alerts_per_hour'], '{:.1f}', False)]
    L = [r'\begin{tabular}{@{}l ' + 'r' * len(cols) + '@{}}', r'\toprule',
         r' & \multicolumn{4}{c}{Frame level} & \multicolumn{5}{c}{Station level (block alert)}\\',
         r'\cmidrule(lr){2-5}\cmidrule(l){6-10}',
         'Detector & ' + ' & '.join(c[0] for c in cols) + r'\\', r'\midrule']
    for m, lab in rows:
        cells = []
        for name, f, fmt, hi in cols:
            vals = [f(r[mm]) for mm, _ in rows]
            x = f(r[m])
            if fmt == '{:d}':
                cells.append((f'\\textbf{{{int(x)}}}' if x == max(vals) else f'{int(x)}') + '/28')
            else:
                cells.append(cell(vals, x, fmt, hi))
        L.append(lab + ' & ' + ' & '.join(cells) + r'\\')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{OUT}/operational.tex', 'w').write('\n'.join(L)); print('\n'.join(L))


def alert_tradeoff():
    import sys as _s; _s.path.insert(0, '/home/claude/work')
    import stream_report_v7 as SR
    from dfv2 import stream as S
    from scipy.stats import binom
    lab = {'dfm6c': 'DeltaFiLM-C', 'dfm5': 'DeltaFiLM', 'mlp6c': 'Pair-MLP-C', 'mlp_ctx': 'Pair-MLP+ctx (conv.)'}
    L = [r'\begin{tabular}{@{}l c r r r r r@{}}', r'\toprule',
         r'Detector & $k_b$ & FA (13 min) & bound (1/h) & cover$^{\rm adv}$ (\%) & median delay (s) & max delay (s)\\', r'\midrule']
    for n in ['dfm6c', 'dfm5', 'mlp6c', 'mlp_ctx']:
        q = SR.choose(n)['q_block_val']; tags, runs, _ = SR.load('test', n)
        H0 = [runs[(t, 'h0')] for t in tags]; HA = [runs[(t, 'h1att')] for t in tags]
        for i, k in enumerate(range(6, 10)):
            on = sum(S.alert_stats_from(S.block_alerts(x['rej'], 10, 10, k), x['t'])['onsets'] for x in H0)
            A = [S.block_alerts(x['rej'], 10, 10, k) for x in HA]
            cov = 100 * np.mean([a[x['mal']].mean() for a, x in zip(A, HA)])
            dl = [float(x['t'][np.argmax(a)] - x['t'][np.argmax(x['mal'])]) / 1e3 for a, x in zip(A, HA) if a.any()]
            bnd = binom.sf(k - 1, 10, q) * 3600 / 0.11
            L.append((lab[n] if i == 0 else '') + f' & {k} & {on} & {bnd:.2g} & {cov:.1f} & {np.median(dl):.2f} & {np.max(dl):.2f}' + r'\\')
        L.append(r'\addlinespace')
    L = L[:-1] + [r'\bottomrule', r'\end{tabular}']
    open('/home/claude/work/paper_cn/supp_tables/alert_tradeoff.tex', 'w').write('\n'.join(L)); print('\n'.join(L))


def sigattack():
    r = json.load(open('/home/claude/work/res/security/sigattack/report_phys.json')); al = r['alphas']; R = r['res']
    o = json.load(open('/home/claude/work/res/security/sigattack/report.json'))['res']
    e = json.load(open('/home/claude/work/res/security/eqfar/report.json'))['res']
    i1, i5 = al.index(0.01), al.index(0.05)
    rows = [('dfm6c', '\\textbf{DeltaFiLM-C}'), ('mlp6c', '\\textbf{Pair-MLP-C}'), ('dfm5', '\\textbf{DeltaFiLM}'),
            ('mlp_ctx_adv', 'Pair-MLP+ctx, adv.\\ ACA'), ('mlp_ctx', 'Pair-MLP+ctx, conv.'),
            ('dfm3_csi', 'DeltaFiLM-CSI (power-blind)'), ('cnn', 'CNN-Siamese~\\cite{guo2025synthetic} (power-blind)')]
    cols = [('AUC', lambda m: R[m]['auc_clean'], 4), ('C2$^\\star$', lambda m: e[m]['auc_adapt'], 4),
            ('signal', lambda m: R[m]['auc_phys'], 4), ('oracle', lambda m: o[m]['auc_sig'], 4),
            ('clean', lambda m: 100 * R[m]['clean'][i1], 1), ('C2$^\\star$', lambda m: 100 * e[m]['adapt'][1], 1),
            ('signal', lambda m: 100 * R[m]['phys'][i1], 1), ('signal@5\\%', lambda m: 100 * R[m]['phys'][i5], 1)]
    L = [r'\begin{tabular}{@{}l ' + 'c' * len(cols) + '@{}}', r'\toprule',
         r' & \multicolumn{4}{c}{Mean AUC} & \multicolumn{4}{c}{Detection rate (\%) at 1\% FAR}\\',
         r'\cmidrule(lr){2-5}\cmidrule(l){6-9}',
         'Detector & ' + ' & '.join(c[0] for c in cols[:-1]) + r' & at 5\% FAR\\', r'\midrule']
    for m, lab in rows:
        cells = []
        for _, f, d in cols:
            vals = [f(mm) for mm, _ in rows]; x = f(m)
            cells.append(f'\\textbf{{{x:.{d}f}}}' if abs(x - max(vals)) < 1e-12 else f'{x:.{d}f}')
        L.append(lab + ' & ' + ' & '.join(cells) + r'\\')
    nf = json.load(open('/home/claude/work/res/security/sigattack/noisefloor_R32.json'))
    fo = np.array(list(nf['dfm6c']['floor_vs_D'].values())).min(0)
    L += [r'\midrule', r'\multicolumn{9}{@{}l}{\emph{Guarantees of DeltaFiLM-C at 1\% / 5\% FAR}}\\',
          f"certified floor, power readings (Thm.~\\ref{{thm:floor}}) & \\multicolumn{{8}}{{l}}{{{100*nf['dfm6c']['floor'][i1]:.1f} / {100*nf['dfm6c']['floor'][i5]:.1f}}}\\\\",
          f"noise-aware floor, per frame (Cor.~\\ref{{cor:noise}}) & \\multicolumn{{8}}{{l}}{{{100*nf['dfm6c']['noise_floor'][i1]:.1f} / {100*nf['dfm6c']['noise_floor'][i5]:.1f}}}\\\\",
          f"\\quad one power offset per session & \\multicolumn{{8}}{{l}}{{{100*fo[i1]:.1f} / {100*fo[i5]:.1f}}}\\\\",
          r'\bottomrule', r'\end{tabular}']
    open(f'{OUT}/sigattack.tex', 'w').write('\n'.join(L)); print('\n'.join(L))


def synth():
    r = json.load(open('/home/claude/work/res/syn/report.json'))['res']
    rows = [('dfm6c', '\\textbf{DeltaFiLM-C}'), ('mlp6c', '\\textbf{Pair-MLP-C}'), ('dfm5', '\\textbf{DeltaFiLM}'),
            ('mlp_ctx_adv', 'Pair-MLP+ctx, adv.\\ ACA'), ('mlp_ctx', 'Pair-MLP+ctx, conv.'),
            ('dfm3_csi', 'DeltaFiLM-CSI (power-blind)'), ('cnn', 'CNN-Siamese~\\cite{guo2025synthetic} (power-blind)')]
    cols = []
    for rx in ('A', 'B'):
        cols += [(rx, lambda m, rx=rx: r[m][rx]['short']['auc'], 4), (rx, lambda m, rx=rx: r[m][rx]['short']['auc_e2e'], 4),
                 (rx, lambda m, rx=rx: 100 * r[m][rx]['short']['pd_e2e'][0], 1), (rx, lambda m, rx=rx: r[m][rx]['mixed']['auc'], 3)]
    L = [r'\begin{tabular}{@{}l ' + 'c' * len(cols) + '@{}}', r'\toprule',
         r' & \multicolumn{4}{c}{Receiver A (training receiver)} & \multicolumn{4}{c}{Receiver B (no retraining)}\\',
         r'\cmidrule(lr){2-5}\cmidrule(l){6-9}',
         r'Detector & AUC & e2e & $P_D^{\rm e2e}$ & $\Pmixed$ & AUC & e2e & $P_D^{\rm e2e}$ & $\Pmixed$\\', r'\midrule']
    for m, lab in rows:
        cells = []
        for _, f, d in cols:
            vals = [f(mm) for mm, _ in rows]; x = f(m)
            cells.append(f'\\textbf{{{x:.{d}f}}}' if abs(x - max(vals)) < 1e-12 else f'{x:.{d}f}')
        L.append(lab + ' & ' + ' & '.join(cells) + r'\\')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{OUT}/synth.tex', 'w').write('\n'.join(L)); print('\n'.join(L))


def certabl():
    r = json.load(open('/home/claude/work/res/abl_cert_v7.json'))['res']
    rows = [('dfm6c', 'FiLM (DeltaFiLM-C)'), ('dfm6c_late', 'late concat.'),
            ('dfm6c_nofilm', 'none')]
    cols = [('auc_clean', 'clean', 4), ('auc_adapt', 'C2$^\\star$', 4), ('auc_sc', '$s^{\\rm C}$', 4),
            ('auc_floor', '$F$', 4), ('rho', '$\\rho$', 4)]
    L = [r'\begin{tabular}{@{}l ' + 'c' * (len(cols) + 2) + '@{}}', r'\toprule',
         r' & \multicolumn{5}{c}{AUC} & \multicolumn{2}{c}{$P_D$@1\% (\%)}\\', r'\cmidrule(lr){2-6}\cmidrule(l){7-8}',
         r'State in $s^{\rm C}$ & ' + ' & '.join(c[1] for c in cols) + r' & floor & C2$^\star$\\', r'\midrule']
    for m, lab in rows:
        cells = []
        for k, _, d in cols:
            vals = [r[mm][k] for mm, _ in rows]
            best = (min(vals) if k == 'rho' else max(vals))
            x = r[m][k]; cells.append(f'\\textbf{{{x:.{d}f}}}' if abs(x - best) < 1e-12 else f'{x:.{d}f}')
        for k in ('floor', 'pd_adapt'):
            vals = [r[mm][k][0] for mm, _ in rows]; x = r[m][k][0]
            cells.append(f'\\textbf{{{100*x:.1f}}}' if abs(x - max(vals)) < 1e-12 else f'{100*x:.1f}')
        L.append(lab + ' & ' + ' & '.join(cells) + r'\\')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{OUT}/certabl.tex', 'w').write('\n'.join(L)); print('\n'.join(L))


if __name__ == '__main__':
    import sys
    for f in (sys.argv[1:] or ['eqfar', 'cost']):
        globals()[f]()
