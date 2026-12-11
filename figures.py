"""Paper figures, computed from saved scores. Usage: python figures.py"""
import glob, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, '/home/claude/work')
from sklearn.metrics import roc_curve
from dfv2 import dataset as DS, data as D, pairs as P, metrics as Mx

FIG = '/home/claude/work/paper/figures'
SC = '/home/claude/work/res/scores/HY'
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 7,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.linewidth': 0.6, 'lines.linewidth': 1.5,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#52514e',
                     'grid.color': '#e4e3df', 'grid.linewidth': 0.5, 'pdf.fonttype': 42})
# fixed entity -> style (validated categorical palette, fixed order; markers/linestyles as secondary encoding)
STY = {
    'dfm4':         dict(c='#2a78d6', m='o', ls='-', label='DeltaFiLM'),
    'gbdt_ctx_aca': dict(c='#eb6834', m='s', ls='--', label='GBDT+ctx'),
    'cnn':          dict(c='#1baf7a', m='^', ls='-.', label='CNN-Siamese'),
    'mlp_ctx_aca':  dict(c='#eda100', m='D', ls=':', label='Pair-MLP+ctx'),
    'litenp':       dict(c='#e87ba4', m='v', ls='--', label='LiteNP-Net'),
    'pearson':      dict(c='#6250d6', m='x', ls=':', label='Pearson'),
    'dfm3_csi':     dict(c='#008300', m='P', ls='-', label='DeltaFiLM-CSI'),
}


def scores(m):
    zs = [dict(np.load(f)) for f in sorted(glob.glob(f'{SC}/{m}_s[0-9]*.npz'))]
    return zs


def fig_confound():
    """(a) inter-frame gap under the legacy protocol, (b) the same after age matching."""
    gl, gm = {0: [], 1: []}, {0: [], 1: []}
    for s, d, _ in D.test_files():
        c = D.test_capture(s, d)
        a = P.legacy_consecutive(c); b = P.gap_matched(c, 5, 15, 12, seed=0)
        for y in (0, 1):
            gl[y].append(a['gap_ms'][a['y'] == y]); gm[y].append(b['gap_ms'][b['y'] == y])
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.45))
    bins = np.arange(0, 25, 1.0)  # same 1 ms bins as the matching
    for k, (g, title) in enumerate([(gl, '(a) consecutive pairs'), (gm, r'(b) age-matched $\mathcal{P}_{\rm short}$')]):
        for y, col, lab in [(0, '#2a78d6', 'legitimate'), (1, '#eb6834', 'impostor')]:
            ax[k].hist(np.concatenate(g[y]), bins=bins, density=True, histtype='step', color=col, lw=1.3, label=lab,
                       ls='-' if y == 0 else '--')
        ax[k].set_xlabel('reference age / gap (ms)'); ax[k].set_title(title, fontsize=7.5)
        ax[k].set_yticks([])
    ax[0].legend(frameon=False, loc='upper right', fontsize=6.5)
    fig.tight_layout(pad=0.3)
    fig.savefig(f'{FIG}/fig_confound.pdf'); plt.close(fig)


def fig_aging(methods=('pearson', 'cnn', 'dfm3_csi', 'gbdt_ctx_aca', 'mlp_ctx_aca', 'dfm4')):  # DeltaFiLM drawn last (on top)
    edges = [5, 15, 25, 35, 50, 75, 100, 200, 400]
    T = {f'{s}_{d}': DS.build_test_file(s, d, 'wide', seed=0)[0] for s, d, _ in D.test_files()}
    fig, ax = plt.subplots(figsize=(3.5, 2.0))
    out = []
    for m in methods:
        zs = scores(m)
        if not zs or 'wide|1_3' not in zs[0]:
            continue
        cur = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            vals = []
            for z in zs:
                a = []
                for k, d in T.items():
                    msk = (d['age'] >= lo) & (d['age'] < hi)
                    if 10 < d['y'][msk].sum() < msk.sum() - 10:
                        a.append(Mx.auc(d['y'][msk], z[f'wide|{k}'][msk]))
                vals.append(np.mean(a))
            cur.append(np.mean(vals))
            out.append(dict(method=m, lo=lo, hi=hi, auc=np.mean(vals), sd=np.std(vals)))
        st = STY[m]
        x = np.sqrt(np.array(edges[:-1]) * np.array(edges[1:]))
        ax.plot(x, cur, color=st['c'], marker=st['m'], ls=st['ls'], ms=4 if m != 'dfm4' else 3.5, label=st['label'],
                zorder=5 if m == 'dfm4' else 2)
    ax.set_xscale('log'); ax.set_xticks([10, 20, 50, 100, 200]); ax.set_xticklabels(['10', '20', '50', '100', '200'])
    ax.set_xlabel('reference age (ms, bin centre)'); ax.set_ylabel('mean AUC (28 captures)'); ax.grid(True, axis='y')
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], frameon=False, ncol=1, loc='lower left', fontsize=6)
    fig.tight_layout(pad=0.3); fig.savefig(f'{FIG}/fig_aging.pdf'); plt.close(fig)
    pd.DataFrame(out).to_csv('/home/claude/work/res/tables/HY/aging.csv', index=False)


def fig_perdist(methods=('dfm4', 'gbdt_ctx_aca', 'mlp_ctx_aca', 'dfm3_csi', 'cnn', 'pearson'), proto='short'):
    T = {f'{s}_{d}': DS.build_test_file(s, d, proto, seed=0)[0] for s, d, _ in D.test_files()}
    fig, axs = plt.subplots(2, 2, figsize=(3.5, 2.9), sharex=True, sharey=True)
    xs = [D.D_OVER_LAMBDA[d] for d in D.DISTANCES_CM]
    for m in methods:
        zs = scores(m)
        if not zs:
            continue
        st = STY[m]
        for si, ax in zip((1, 2, 3, 4), axs.ravel()):
            ys = [np.mean([Mx.auc(T[f'{si}_{d}']['y'], z[f'{proto}|{si}_{d}']) for z in zs]) for d in D.DISTANCES_CM]
            ax.plot(range(7), ys, color=st['c'], marker=st['m'], ls=st['ls'], ms=3, lw=1.1, label=st['label'])
            ax.set_title(D.SCEN_NAME[si], fontsize=7.5); ax.grid(True, axis='y')
    for ax in axs[1]:
        ax.set_xticks(range(7)); ax.set_xticklabels([f'{x:g}' for x in xs]); ax.set_xlabel(r'$d/\lambda_0$')
    for ax in axs[:, 0]:
        ax.set_ylabel('AUC')
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.9)); fig.savefig(f'{FIG}/fig_perdist.pdf'); plt.close(fig)


def fig_det(methods=('dfm4', 'gbdt_ctx_aca', 'mlp_ctx_aca', 'dfm3_csi', 'cnn', 'litenp', 'pearson'), proto='short'):
    T = {f'{s}_{d}': DS.build_test_file(s, d, proto, seed=0)[0] for s, d, _ in D.test_files()}
    Y = np.concatenate([T[k]['y'] for k in T])
    fig, ax = plt.subplots(figsize=(3.5, 2.1))
    for m in methods:
        zs = scores(m)
        if not zs:
            continue
        s = np.mean([np.concatenate([z[f'{proto}|{k}'] for k in T]) for z in zs], 0)
        fpr, tpr, _ = roc_curve(Y, s)
        st = STY[m]
        ax.plot(np.maximum(fpr, 1e-4), 1 - tpr, color=st['c'], ls=st['ls'], lw=1.3, label=st['label'])
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(1e-3, 1); ax.set_ylim(5e-3, 1)
    ax.set_xlabel('false-alarm rate (legitimate rejected)'); ax.set_ylabel('impostor acceptance')
    ax.grid(True, which='major'); ax.legend(frameon=False, ncol=2, loc='lower left')
    fig.tight_layout(pad=0.3); fig.savefig(f'{FIG}/fig_det.pdf'); plt.close(fig)


if __name__ == '__main__':
    which = sys.argv[1:] or ['confound', 'aging', 'perdist', 'det']
    for w in which:
        globals()[f'fig_{w}']()
        print('done', w, flush=True)
