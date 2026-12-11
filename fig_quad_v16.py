"""v15 (equal line widths) Fig. 6 (four panels with one shared legend), all six published baselines in every panel.
(a) DET curve (P_short, five-seed ensembles pooled over the 28 captures), (b) mean per-capture AUC as the attacker gains
capabilities (attacks_v4.csv, same rule as Table 4: worst window for the joint attack), (c) AUC versus reference age
(P_wide, age-matched bins), (d) AUC of DeltaFiLM and CNN-Siamese over reference age x separation.
Outputs paper_v16/figures/fig_det.pdf, fig_robust.pdf, fig_aging.pdf, fig_surface3d.pdf, fig_quad_legend.pdf"""
import glob, json, os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
sys.path.insert(0, '/home/claude/work')
from sklearn.metrics import roc_curve, roc_auc_score
from dfv2 import dataset as DS, data as D, classical as C
import baselines_v14 as B

W = '/home/claude/work'; FIG = f'{W}/paper_v16/figures'; SC = f'{W}/res/scores/HY'
A_OP = 20.0
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral'], 'mathtext.fontset': 'stix', 'font.size': 8.5,
                     'axes.labelsize': 8.5, 'legend.fontsize': 7.5, 'xtick.labelsize': 7.8, 'ytick.labelsize': 7.8,
                     'axes.linewidth': 0.6, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#52514e',
                     'grid.color': '#e4e3df', 'grid.linewidth': 0.5, 'pdf.fonttype': 42})
ORDER = ['pearson', 'npw_age', 'neuralpred', 'litenp', 'fcn', 'cnn', 'dfm3_csi', 'mlp_ctx', 'dfm5', 'dfm6c']
LAB = {'pearson': 'Pearson', 'npw_age': 'NP, age-whitened', 'neuralpred': 'NeuralPred', 'litenp': 'LiteNP-Net',
       'fcn': 'FCN-Siamese', 'cnn': 'CNN-Siamese', 'dfm3_csi': 'DeltaFiLM-CSI (ours)', 'mlp_ctx': 'Pair-MLP+ctx, conventional',
       'dfm5': 'DeltaFiLM (ours)', 'dfm6c': 'DeltaFiLM-C (ours, certified)'}
STY = {'pearson': ('#b0604c', (0, (2, 2)), 'x'), 'npw_age': ('#7d4fa0', (0, (4, 1, 1, 1, 1, 1)), 'h'),
       'neuralpred': ('#e87ba4', (0, (1, 1)), 'X'), 'litenp': ('#eb6834', (0, (6, 2)), '^'),
       'fcn': ('#eda100', ':', 'D'), 'cnn': ('#1baf7a', (0, (3, 1, 1, 1)), 'v'), 'dfm3_csi': ('#008300', '-.', 'P'),
       'mlp_ctx': ('#9b9a97', '--', 'd'), 'dfm5': ('#2a78d6', '-', 'o'), 'dfm6c': ('#6250d6', '-', 's')}
MAIN = ('dfm5', 'dfm6c')
FILES = [f'{s}_{d}' for s, d, _ in D.test_files()]


LW = 1.4          # one line width for every method (v15)


def lw(m):
    return LW


def zo(m):
    return 6 if m in MAIN else 3


def ens(m, proto):
    if m in ('fcn', 'neuralpred', 'npw_age', 'pearson') and proto == 'wide':
        z = np.load(f'{SC}/bl14_wide.npz'); return {f: z[f'{m}|{f}'] for f in FILES}
    zs = [np.load(f) for f in sorted(glob.glob(f'{SC}/{m}_s[0-9].npz'))]
    return {f: np.mean([z[f'{proto}|{f}'] for z in zs], 0) for f in FILES}


_P = {}


def packs(proto):
    if proto not in _P:
        _P[proto] = {f'{s}_{d}': DS.build_test_file(s, d, proto, seed=0)[0] for s, d, _ in D.test_files()}
    return _P[proto]


def short_scores(m):
    P = packs('short')
    if m == 'pearson':
        return {f: C.pearson(P[f]) for f in FILES}
    if m == 'npw_age':
        o = B.NPW(); return {f: o.score(P[f]) for f in FILES}
    return ens(m, 'short')


def fig_det():
    P = packs('short'); Y = np.concatenate([P[f]['y'] for f in FILES])
    fig, ax = plt.subplots(figsize=(3.3, 2.35))
    for m in ORDER:
        S = short_scores(m); s = np.concatenate([S[f] for f in FILES])
        fpr, tpr, _ = roc_curve(Y, s); c, ls, _ = STY[m]
        ax.plot(np.clip(fpr, 1e-3, 1), np.clip(1 - tpr, 1e-3, 1), color=c, ls=ls, lw=lw(m), zorder=zo(m))
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(1e-3, 1); ax.set_ylim(5e-3, 1)
    ax.set_xlabel('False-alarm rate'); ax.set_ylabel('Impostor acceptance (1 $-$ $P_D$)')
    ax.grid(True, which='major')
    fig.tight_layout(pad=0.3); fig.savefig(f'{FIG}/fig_det.pdf'); plt.close(fig)


def fig_robust():
    d = pd.read_csv(f'{W}/res/security/attacks_v4.csv')
    conds = [('clean', 'clean'), ('power_rand', 'C2'), ('power_adapt', 'C2$^\\star$'), ('adapt+shape1', 'C2$^\\star$+C4'), ('joint', 'C1\u2013C4')]
    fig, ax = plt.subplots(figsize=(3.3, 2.35)); x = np.arange(len(conds)); out = {}
    for m in ORDER:
        r = d[d.method == m].set_index('attack')
        ys = [r[r.index.str.startswith('joint_')].auc.min() if a == 'joint' else r.loc[a, 'auc'] for a, _ in conds]
        out[m] = ys; c, ls, mk = STY[m]
        ax.plot(x, ys, color=c, ls=ls, marker=mk, ms=3.3, lw=lw(m), zorder=zo(m))
    ax.set_xticks(x); ax.set_xticklabels([c for _, c in conds])
    ax.set_xlabel('Attacker capabilities'); ax.set_ylabel('Mean per-capture AUC'); ax.set_ylim(0.79, 0.995); ax.grid(True, axis='y')
    fig.tight_layout(pad=0.3); fig.savefig(f'{FIG}/fig_robust.pdf'); plt.close(fig)
    json.dump(out, open(f'{W}/res/fig_robust_v14.json', 'w'), indent=1)


BINS = [5, 15, 25, 35, 50, 75, 100, 200, 400.01]
CENT = [10, 20, 30, 42.5, 62.5, 87.5, 150, 300]


def fig_aging():
    P = packs('wide'); rows = []
    fig, ax = plt.subplots(figsize=(3.3, 2.35))
    ax.axvspan(7.5, A_OP, color='#6250d6', alpha=0.10, lw=0, zorder=0)
    ax.axvline(A_OP, color='#6250d6', lw=0.7, ls='--', zorder=1)
    ax.text(12.2, 0.47, 'PLA\nenvelope', color='#4a3cb0', fontsize=7.2, va='bottom', ha='center', linespacing=1.05)
    for m in ORDER:
        S = ens(m, 'wide'); ys = []
        for b in range(len(BINS) - 1):
            aucs = []
            for f in FILES:
                dd = P[f]; mm = (dd['age'] >= BINS[b]) & (dd['age'] < BINS[b + 1])
                if 0 < dd['y'][mm].sum() < mm.sum():
                    aucs.append(roc_auc_score(dd['y'][mm], S[f][mm]))
            ys.append(np.mean(aucs)); rows.append(dict(method=m, lo=BINS[b], auc=ys[-1]))
        c, ls, mk = STY[m]
        ax.plot(CENT, ys, color=c, ls=ls, marker=mk, ms=3.0, lw=lw(m), zorder=zo(m))
    pd.DataFrame(rows).to_csv(f'{W}/res/tables/HY/aging_v14.csv', index=False)
    ax.set_xscale('log'); ax.set_xlim(7.5, 380); ax.set_xticks([10, 20, 50, 100, 200]); ax.set_xticklabels(['10', '20', '50', '100', '200'])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel('Reference age (ms)'); ax.set_ylabel('AUC'); ax.set_ylim(0.45, 1.0); ax.grid(True, zorder=0)
    fig.tight_layout(pad=0.3); fig.savefig(f'{FIG}/fig_aging.pdf'); plt.close(fig)


def surface(m):
    P = packs('wide'); S = ens(m, 'wide')
    dists = sorted({int(f.split('_')[1]) for f in FILES}); Z = np.full((len(dists), len(BINS) - 1), np.nan)
    for a, dc in enumerate(dists):
        for b in range(len(BINS) - 1):
            aucs = []
            for f in FILES:
                if int(f.split('_')[1]) != dc:
                    continue
                dd = P[f]; mm = (dd['age'] >= BINS[b]) & (dd['age'] < BINS[b + 1])
                if 0 < dd['y'][mm].sum() < mm.sum():
                    aucs.append(roc_auc_score(dd['y'][mm], S[f][mm]))
            Z[a, b] = np.mean(aucs) if aucs else np.nan
    return dists, Z


def fig_surface():
    """(d) AUC gain of DeltaFiLM over CNN-Siamese per (separation, age bin) cell, P_wide, five-seed ensembles."""
    dists, Z = surface('dfm5'); _, Zc = surface('cnn')
    np.save(f'{W}/res/tables/HY/surface_dfm5_v14.npy', Z); np.save(f'{W}/res/tables/HY/surface_cnn_v14.npy', Zc)
    G = Z - Zc
    print('gain min %.3f max %.3f mean %.3f, cells > 0: %d/%d' % (np.nanmin(G), np.nanmax(G), np.nanmean(G), int(np.sum(G > 0)), G.size))
    fig, ax = plt.subplots(figsize=(3.3, 2.35))
    im = ax.imshow(G, origin='lower', aspect='auto', cmap='Blues', vmin=0.0, vmax=float(np.nanmax(G)) * 1.05)
    for i in range(G.shape[0]):
        for j in range(G.shape[1]):
            v = G[i, j]
            ax.text(j, i, f'{v:.3f}'.replace('0.', '.', 1), ha='center', va='center', fontsize=5.6,
                    color='white' if v > 0.6 * np.nanmax(G) else '#0b0b0b')
    ax.set_xticks(range(len(BINS) - 1)); ax.set_xticklabels(['5', '15', '25', '35', '50', '75', '100', '200'])
    ax.set_yticks(range(len(dists))); ax.set_yticklabels([str(d) for d in dists])
    ax.set_xlabel('Reference age bin start (ms)'); ax.set_ylabel('Separation $d$ (cm)')
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.05); cb.ax.tick_params(labelsize=6.5); cb.outline.set_visible(False)
    cb.set_label('AUC gain over CNN-Siamese', fontsize=7)
    fig.tight_layout(pad=0.3); fig.savefig(f'{FIG}/fig_gain.pdf'); fig.savefig('/tmp/gain.png', dpi=160); plt.close(fig)


def fig_perdist():
    P = packs('short'); dists = sorted({int(f.split('_')[1]) for f in FILES})
    fig, axs = plt.subplots(1, 4, figsize=(6.9, 2.15), sharey=True); lo = 1.0
    sc = {m: short_scores(m) for m in ORDER}
    for k, s in enumerate((1, 2, 3, 4)):
        ax = axs[k]
        for m in ORDER:
            ys = [roc_auc_score(P[f'{s}_{dc}']['y'], sc[m][f'{s}_{dc}']) for dc in dists]
            if m in MAIN:
                lo = min(lo, min(ys))
            c, ls, mk = STY[m]
            ax.plot(dists, ys, color=c, ls=ls, marker=mk, ms=2.8, lw=lw(m), zorder=zo(m), label=LAB[m])
        ax.set_xscale('log'); ax.set_xticks([3, 6, 12, 24, 36]); ax.set_xticklabels(['3', '6', '12', '24', '36'])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_title(f'S{s}', fontsize=8.5); ax.set_xlabel('Separation $d$ (cm)'); ax.grid(True); ax.set_ylim(0.70, 1.0)
    axs[0].set_ylabel('AUC ($\\mathcal{P}_{\\rm short}$)')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=5, frameon=False, fontsize=7.0, bbox_to_anchor=(0.5, 0.0), handlelength=2.6, columnspacing=1.1)
    fig.tight_layout(pad=0.3, rect=(0, 0.2, 1, 1)); fig.savefig(f'{FIG}/fig_perdist.pdf'); fig.savefig('/tmp/perdist14.png', dpi=170); plt.close(fig)
    print('min per-capture AUC of DeltaFiLM / DeltaFiLM-C ensembles: %.3f' % lo)


def fig_trio():
    """v16: (a) DET, (b) attack ladder, (c) AUC vs age in one row with one shared legend (same data and rules as v15)."""
    import matplotlib.gridspec as gsp
    fig = plt.figure(figsize=(6.9, 2.75))
    gs = fig.add_gridspec(1, 3, wspace=0.34, left=0.07, right=0.995, top=0.9, bottom=0.36)
    # (a) DET
    P = packs('short'); Y = np.concatenate([P[f]['y'] for f in FILES]); ax = fig.add_subplot(gs[0])
    for m in ORDER:
        S = short_scores(m); s_ = np.concatenate([S[f] for f in FILES]); fpr, tpr, _ = roc_curve(Y, s_); c, ls, _ = STY[m]
        ax.plot(np.clip(fpr, 1e-3, 1), np.clip(1 - tpr, 1e-3, 1), color=c, ls=ls, lw=LW, zorder=zo(m), label=LAB[m])
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(1e-3, 1); ax.set_ylim(5e-3, 1)
    ax.set_xlabel('False-alarm rate'); ax.set_ylabel('Impostor acceptance'); ax.grid(True, which='major')
    ax.set_title('(a)', fontsize=8.5, loc='left')
    # (b) attack ladder
    d = pd.read_csv(f'{W}/res/security/attacks_v4.csv'); ax = fig.add_subplot(gs[1])
    conds = [('clean', 'clean'), ('power_rand', 'C2'), ('power_adapt', 'C2$^\\star$'), ('adapt+shape1', 'C2$^\\star$\n+C4'), ('joint', 'C1\u2013C4')]
    x = np.arange(len(conds))
    for m in ORDER:
        r = d[d.method == m].set_index('attack')
        ys = [r[r.index.str.startswith('joint_')].auc.min() if a == 'joint' else r.loc[a, 'auc'] for a, _ in conds]
        c, ls, mk = STY[m]; ax.plot(x, ys, color=c, ls=ls, marker=mk, ms=2.8, lw=LW, zorder=zo(m))
    ax.set_xticks(x); ax.set_xticklabels([c for _, c in conds], fontsize=7.2); ax.set_ylabel('Mean AUC'); ax.set_ylim(0.79, 0.995)
    ax.set_xlabel('Attacker capabilities'); ax.grid(True, axis='y'); ax.set_title('(b)', fontsize=8.5, loc='left')
    # (c) AUC vs age
    P = packs('wide'); ax = fig.add_subplot(gs[2])
    ax.axvspan(7.5, A_OP, color='#6250d6', alpha=0.10, lw=0, zorder=0); ax.axvline(A_OP, color='#6250d6', lw=0.7, ls='--', zorder=1)
    for m in ORDER:
        S = ens(m, 'wide'); ys = []
        for b in range(len(BINS) - 1):
            aucs = []
            for f in FILES:
                dd = P[f]; mm = (dd['age'] >= BINS[b]) & (dd['age'] < BINS[b + 1])
                if 0 < dd['y'][mm].sum() < mm.sum():
                    aucs.append(roc_auc_score(dd['y'][mm], S[f][mm]))
            ys.append(np.mean(aucs))
        c, ls, mk = STY[m]; ax.plot(CENT, ys, color=c, ls=ls, marker=mk, ms=2.6, lw=LW, zorder=zo(m))
    ax.set_xscale('log'); ax.set_xlim(7.5, 380); ax.set_xticks([10, 20, 50, 100, 200]); ax.set_xticklabels(['10', '20', '50', '100', '200'])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel('Reference age (ms)'); ax.set_ylabel('AUC'); ax.set_ylim(0.45, 1.0); ax.grid(True, zorder=0)
    ax.set_title('(c)', fontsize=8.5, loc='left')
    h = [Line2D([], [], color=STY[m][0], ls=STY[m][1], marker=STY[m][2], ms=3.2, lw=LW) for m in ORDER]
    fig.legend(h, [LAB[m] for m in ORDER], loc='lower center', ncol=5, frameon=False, fontsize=6.9, handlelength=2.6,
               columnspacing=1.0, labelspacing=0.3, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(f'{FIG}/fig_trio.pdf'); fig.savefig('/tmp/trio.png', dpi=170); plt.close(fig)


def fig_legend():
    fig = plt.figure(figsize=(6.6, 0.42))
    h = [Line2D([], [], color=STY[m][0], ls=STY[m][1], marker=STY[m][2], ms=3.5, lw=lw(m)) for m in ORDER]
    fig.legend(h, [LAB[m] for m in ORDER], loc='center', ncol=5, frameon=False, fontsize=7.2, handlelength=2.6,
               columnspacing=1.2, labelspacing=0.35)
    fig.savefig(f'{FIG}/fig_quad_legend.pdf'); plt.close(fig)


if __name__ == '__main__':
    for n in (sys.argv[1].split(',') if len(sys.argv) > 1 else ['legend', 'robust', 'det', 'surface', 'aging']):
        globals()[f'fig_{n}'](); print('done', n, flush=True)
