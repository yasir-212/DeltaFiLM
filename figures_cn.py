"""Computer Networks version: new figures (equal-FAR missed impostors; closed-loop operating curves).
Usage: python figures_cn.py [floor|closedloop]"""
import json, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, '/home/claude/work')
import figures_v4 as F4
STY = dict(F4.STY)
STY['mlp_ctx'] = dict(c='#8a8984', m='<', ls='--', label='Pair-MLP+ctx, conventional')
STY['mlp_ctx_aca'] = dict(c='#c9a227', m='>', ls='-.', label='Pair-MLP+ctx, ACA (ours)')
FIG = '/home/claude/work/paper_cn/figures'


def fig_floor():
    r = json.load(open('/home/claude/work/res/security/eqfar/report.json'))
    al = 100 * np.array(r['alphas']); R = r['res']
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.1, 3.3), gridspec_kw=dict(width_ratios=[1.0, 1.0]))
    order = ['mlp_ctx', 'mlp_ctx_aca', 'cnn', 'mlp_ctx_adv', 'dfm3_csi', 'dfm5', 'mlp6c', 'dfm6c']
    lab = {'mlp_ctx': 'Pair-MLP+ctx, conventional', 'mlp_ctx_aca': 'Pair-MLP+ctx, ACA (ours)',
           'cnn': 'CNN-Siamese [TIFS\'25] (power-blind)', 'mlp_ctx_adv': 'Pair-MLP+ctx, adv. ACA (ours)',
           'dfm3_csi': 'DeltaFiLM-CSI (power-blind)', 'dfm5': 'DeltaFiLM (ours)', 'mlp6c': 'Pair-MLP-C (ours)',
           'dfm6c': 'DeltaFiLM-C (ours)'}
    for m in order:
        st = STY[m]
        miss = 100 * (1 - np.array(R[m]['adapt']))
        ax.plot(al, miss, color=st['c'], ls=st['ls'], marker=st['m'], ms=3.2,
                lw=1.7 if m in ('dfm6c', 'mlp6c', 'dfm5') else 1.0, label=lab[m], zorder=6 if m == 'dfm6c' else 3)
    fl = 100 * (1 - np.array(R['dfm6c']['floor']))
    ax.plot(al, fl, color='#6250d6', ls=(0, (1.5, 1.2)), lw=1.2, label='DeltaFiLM-C, certified bound', zorder=7)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xticks(al); ax.set_xticklabels([f'{a:g}' for a in al])
    ax.set_yticks([3, 5, 10, 20, 30, 50]); ax.set_yticklabels(['3', '5', '10', '20', '30', '50'])
    ax.minorticks_off()
    ax.set_xlabel('False-alarm rate (%)'); ax.set_ylabel('Missed impostors under C2$^\\star$ (%)')
    ax.grid(True, which='major'); ax.set_title('(a) Missed impostors at equal FAR', fontsize=8)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', frameon=False, fontsize=6.3, handlelength=2.6, ncol=3, columnspacing=1.6)
    # (b) relative reduction at 1% FAR
    k = r['alphas'].index(0.01)
    base = ['mlp_ctx', 'mlp_ctx_aca', 'cnn', 'mlp_ctx_adv', 'dfm3_csi', 'mlp6c', 'dfm5']
    m0 = 1 - R['dfm6c']['adapt'][k]
    red = [100 * (1 - m0 / (1 - R[b]['adapt'][k])) for b in base]
    y = np.arange(len(base))[::-1]
    bx.barh(y, red, color=[STY[b]['c'] for b in base], height=0.62, edgecolor='white', linewidth=0.6)
    for yy, v, b in zip(y, red, base):
        bx.text(v + 1.0, yy, f'{v:.0f}%', va='center', fontsize=6.5, color='#2e2d2a')
    bx.set_yticks(y); bx.set_yticklabels([lab[b].replace(' (ours)', '').replace(' [TIFS\'25]', '') for b in base], fontsize=6.3)
    bx.set_xlim(0, 68); bx.set_xlabel('Fewer missed impostors with DeltaFiLM-C (%)')
    bx.set_title('(b) Relative reduction at 1% FAR', fontsize=8)
    bx.grid(True, axis='x')
    fig.tight_layout(pad=0.3, w_pad=1.5, rect=(0, 0.2, 0.985, 1)); fig.savefig(f'{FIG}/fig_floor_cn.pdf'); plt.close(fig)
    print({b: round(v, 1) for b, v in zip(base, red)})


def fig_closedloop():
    d = pd.read_csv('/home/claude/work/res/security/closedloop_eqfar_v6.csv')
    g = d.groupby(['method', 'policy', 'far_target']).agg(FAR=('FAR', 'mean'), PD=('PD', 'mean'), cap=('captures', 'sum'),
                                                            fc=('frac_captured', 'mean'), re=('reanchor_per_s', 'mean')).reset_index()
    g.to_csv('/home/claude/work/res/security/closedloop_eqfar_v6_summary.csv', index=False)
    PC = {'naive': ('#8a8984', 'o', 'naive updating'), 'aware': ('#eb6834', 's', 'age-aware mode'),
          'lock': ('#6250d6', 'D', 'fresh mode (lock-out)')}
    DS_ = {'dfm6c': ('-', 'DeltaFiLM-C'), 'mlp6c': ('--', 'Pair-MLP-C')}
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.55))
    for m, (ls, mn) in DS_.items():
        for pol, (c, mk, pn) in PC.items():
            x = g[(g.method == m) & (g.policy == pol)].sort_values('FAR')
            if not len(x):
                continue
            kw = dict(color=c, ls=ls, marker=mk, ms=3.2, lw=1.5 if m == 'dfm6c' else 1.0, mfc=c if m == 'dfm6c' else 'white')
            axs[0].plot(100 * x.FAR, 100 * x.PD, **kw)
            axs[1].plot(100 * x.FAR, x.cap, **kw)
            axs[2].plot(100 * x.FAR, 100 * x.fc, **kw)
    for a in axs:
        a.set_xscale('log'); a.grid(True, which='major'); a.minorticks_off()
        a.set_xticks([2, 5, 10, 20]); a.set_xticklabels(['2', '5', '10', '20'])
        a.set_xlabel('Realized FAR in closed loop (%)')
    axs[0].set_ylabel('Detected impostor frames (%)'); axs[0].set_title('(a) Detection', fontsize=8)
    axs[1].set_ylabel('Reference captures (events)'); axs[1].set_title('(b) Capture events', fontsize=8)
    axs[2].set_ylabel('Frames with captured reference (%)'); axs[2].set_title('(c) Time under capture', fontsize=8)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, marker=mk, ls='-', lw=1.5, ms=3.2, label=pn) for c, mk, pn in PC.values()]
    h += [Line2D([], [], color='#2e2d2a', ls=ls, lw=1.2, label=mn) for ls, mn in DS_.values()]
    fig.legend(handles=h, loc='lower center', ncol=5, frameon=False, fontsize=6.6, handlelength=2.6, columnspacing=1.4)
    fig.tight_layout(pad=0.3, w_pad=1.0, rect=(0, 0.1, 1, 1)); fig.savefig(f'{FIG}/fig_closedloop_cn.pdf'); plt.close(fig)




def fig_operational(stream='2_12'):
    """Operational timeline of DeltaFiLM-C on one test stream under the closed-loop adaptive power attack (online
    recalibration, fresh-mode maintenance, block alert), and station-level coverage of all detectors."""
    sys.path.insert(0, '/home/claude/work')
    from dfv2 import stream as S
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    OUT = '/home/claude/work/res/security/stream_v7'
    rep = json.load(open(f'{OUT}/report_onlinecal.json'))
    z = np.load(f'{OUT}/test_dfm6c_onlinecal.npz')
    kb = rep['res']['dfm6c']['ks']['block']; b, B = rep['b'], rep['B']
    t = z[f'{stream}|h1att|t']; mal = z[f'{stream}|h1att|mal']; sc = z[f'{stream}|h1att|score']
    tau = z[f'{stream}|h1att|tau']; rej = z[f'{stream}|h1att|rej']
    ts = (t - t[0]) / 1e3
    fig = plt.figure(figsize=(7.1, 3.05))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.8, 1.0], height_ratios=[1.55, 1.0], hspace=0.42, wspace=0.5,
                          left=0.065, right=0.985, top=0.92, bottom=0.25)
    ax = fig.add_subplot(gs[0, 0]); bx = fig.add_subplot(gs[1, 0], sharex=ax); cx = fig.add_subplot(gs[:, 1])
    m = sc - tau
    lo, hi = np.percentile(m, [0.3, 99.7]); lo, hi = np.floor(lo) - 0.5, np.ceil(hi) + 0.5
    ax.scatter(ts[~mal], m[~mal], s=1.6, c='#9a9a9a', lw=0, rasterized=True, zorder=2)
    ax.scatter(ts[mal], m[mal], s=5, c='#d1495b', lw=0, zorder=3)
    ax.axhline(0, color='#333333', lw=0.8, zorder=1)
    ax.set_ylim(lo, hi); ax.set_ylabel('$S_j-\\tau_j$')
    ax.set_title('(a) Frame decisions of DeltaFiLM-C (test stream S2, 12 cm, closed-loop C2$^\\star$)', fontsize=7.6, loc='left', pad=3)
    plt.setp(ax.get_xticklabels(), visible=False)
    ax.grid(True, axis='y', lw=0.4, alpha=0.6)
    nb = len(rej) // b
    flag = rej[:nb * b].reshape(nb, b).any(1).astype(int)
    cnt = np.array([flag[max(0, i - B + 1):i + 1].sum() for i in range(nb)])
    tb = ts[np.minimum(np.arange(nb) * b + b - 1, len(ts) - 1)]
    al = S.block_alerts(rej, b, B, kb)
    bx.fill_between(ts, 0, 10.5, where=al, color='#f3c4cb', lw=0, step='post')
    bx.step(tb, cnt, where='post', color='#6250d6', lw=1.0)
    bx.axhline(kb, color='#333333', lw=0.8, ls=(0, (3, 2)))
    bx.text(-0.012, kb, f'$k_b$', transform=bx.get_yaxis_transform(), ha='right', va='center', fontsize=6.5)
    bx.set_ylim(0, 10.5); bx.set_yticks([0, 5, 10]); bx.set_xlabel('Time since calibration (s)', labelpad=1)
    bx.set_xlim(0, ts[-1]); bx.set_ylabel('blocks')
    bx.set_title('(b) Station-level block alert (flagged blocks among the last 10)', fontsize=7.6, loc='left', pad=3)
    hand = [Line2D([], [], ls='', marker='o', ms=2.4, mfc='#9a9a9a', mec='none', label='legitimate frame'),
            Line2D([], [], ls='', marker='o', ms=3.4, mfc='#d1495b', mec='none', label='impostor frame (adaptive power)'),
            Line2D([], [], color='#6250d6', lw=1.0, label='flagged blocks'),
            Line2D([], [], color='#333333', lw=0.8, ls=(0, (3, 2)), label=f'alert threshold $k_b={kb}$'),
            Patch(color='#f3c4cb', label='alert raised')]
    fig.legend(handles=hand, loc='lower left', bbox_to_anchor=(0.03, 0.0), ncol=3, fontsize=6.3, frameon=False,
               handlelength=1.6, columnspacing=1.2, handletextpad=0.4)
    order = ['dfm6c', 'dfm5', 'mlp6c', 'mlp_ctx', 'cnn', 'dfm3_csi']
    lab = {'dfm6c': 'DeltaFiLM-C', 'dfm5': 'DeltaFiLM', 'mlp6c': 'Pair-MLP-C', 'mlp_ctx': 'Pair-MLP+ctx',
           'cnn': 'CNN-Siamese', 'dfm3_csi': 'DeltaFiLM-CSI'}
    R = rep['res']; y = np.arange(len(order))[::-1]
    cl = [100 * R[n]['h1']['block']['imp_frames_under_alert'] for n in order]
    at = [100 * R[n].get('h1att', R[n]['h1'])['block']['imp_frames_under_alert'] for n in order]
    cx.barh(y + 0.19, cl, height=0.36, color='#b9b2ef', edgecolor='white', lw=0.6)
    cx.barh(y - 0.19, at, height=0.36, color='#6250d6', edgecolor='white', lw=0.6)
    for yy, v, w in zip(y, at, cl):
        cx.text(w + 1.0, yy + 0.19, f'{w:.0f}', va='center', fontsize=6.0, color='#555555')
        cx.text(v + 1.0, yy - 0.19, f'{v:.0f}', va='center', fontsize=6.0)
    cx.set_yticks(y); cx.set_yticklabels([lab[n] for n in order], fontsize=6.8)
    cx.set_xlim(0, 100); cx.set_xlabel('Impostor frames under alert (%)', labelpad=1)
    cx.set_title('(c) Alert coverage, 28 test streams', fontsize=7.6, loc='left', pad=3)
    cx.grid(True, axis='x', lw=0.4, alpha=0.6)
    h2 = [Patch(color='#b9b2ef', label='no attack'), Patch(color='#6250d6', label='closed-loop C2$^\\star$')]
    fig.legend(handles=h2, loc='lower left', bbox_to_anchor=(0.665, 0.0), ncol=2, fontsize=6.3, frameon=False,
               handlelength=1.2, columnspacing=1.0)
    fig.savefig(f'{FIG}/fig_operational.pdf'); fig.savefig('/home/claude/work/fig_operational_preview.png', dpi=200)
    print('saved')


if __name__ == '__main__':
    globals()['fig_' + sys.argv[1]]()
