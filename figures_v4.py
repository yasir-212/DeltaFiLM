"""v4 paper figures, computed from saved scores and frozen models. Usage: python figures_v4.py [names]"""
import glob, json, os, sys
import numpy as np, pandas as pd, torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
sys.path.insert(0, '/home/claude/work')
from sklearn.metrics import roc_curve, roc_auc_score
from dfv2 import dataset as DS, data as D, metrics as Mx, classical as C

torch.set_num_threads(2)
FIG = '/home/claude/work/paper/figures'
SC = '/home/claude/work/res/scores/HY'
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 6.5,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.linewidth': 0.6, 'lines.linewidth': 1.4,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#52514e',
                     'grid.color': '#e4e3df', 'grid.linewidth': 0.5, 'pdf.fonttype': 42})
# validated categorical palette (fixed order); markers + line styles are secondary encodings
STY = {
    'dfm5':         dict(c='#2a78d6', m='o', ls='-', label='DeltaFiLM (ours)'),
    'dfm6c':        dict(c='#6250d6', m='s', ls='-', label='DeltaFiLM-C (ours, certified)'),
    'mlp6c':        dict(c='#eb6834', m='h', ls='-', label='Pair-MLP-C (ours, certified)'),
    'dfm5c':        dict(c='#6250d6', m='s', ls='--', label='DeltaFiLM-C, no aux. loss'),
    'mlp_ctx_adv':  dict(c='#eda100', m='D', ls=':', label='Pair-MLP+ctx, adv. ACA (ours)'),
    'gbdt_ctx_aca': dict(c='#eb6834', m='^', ls='--', label='GBDT+ctx (ACA)'),
    'dfm3_csi':     dict(c='#008300', m='P', ls='-.', label='DeltaFiLM-CSI'),
    'cnn':          dict(c='#1baf7a', m='v', ls='--', label='CNN-Siamese [TIFS\'25]'),
    'neuralpred':   dict(c='#e87ba4', m='X', ls=':', label='NeuralPred (channel pred.)'),
    'pearson':      dict(c='#b0604c', m='x', ls=':', label='Pearson'),
}
FILES = [f'{s}_{d}' for s, d, _ in D.test_files()]


def ens(m, proto='short'):
    zs = [np.load(f) for f in sorted(glob.glob(f'{SC}/{m}_s[0-9].npz'))]
    return {f: np.mean([z[f'{proto}|{f}'] for z in zs], 0) for f in FILES if f'{proto}|{f}' in zs[0].files}


_packs = {}
def packs(proto='short'):
    if proto not in _packs:
        _packs[proto] = {f'{s}_{d}': DS.build_test_file(s, d, proto, seed=0)[0] for s, d, _ in D.test_files()}
    return _packs[proto]


def fig_det():
    P = packs()
    Y = np.concatenate([P[f]['y'] for f in FILES])
    fig, ax = plt.subplots(figsize=(3.45, 2.7))
    for m in ['pearson', 'neuralpred', 'cnn', 'dfm3_csi', 'mlp_ctx_adv', 'mlp6c', 'dfm6c', 'dfm5']:
        S = C.pearson({k: np.concatenate([P[f][k] for f in FILES]) for k in ('xr', 'xp')}) if m == 'pearson' else \
            np.concatenate([ens(m)[f] for f in FILES])
        fpr, tpr, _ = roc_curve(Y, S)
        st = STY[m]
        ax.plot(np.clip(fpr, 1e-3, 1), np.clip(1 - tpr, 1e-3, 1), color=st['c'], ls=st['ls'], label=st['label'],
                lw=1.6 if m in ('dfm5', 'dfm6c', 'mlp6c') else 1.1, zorder=5 if m in ('dfm5', 'dfm6c', 'mlp6c') else 2)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(1e-3, 1); ax.set_ylim(5e-3, 1)
    ax.set_xlabel('False-alarm rate'); ax.set_ylabel('Impostor acceptance (1 - $P_D$)')
    ax.grid(True, which='major')
    h, l = ax.get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc='lower center', ncol=2, frameon=False, fontsize=6, handlelength=2.2, columnspacing=1.0,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(pad=0.3, rect=(0, 0.235, 1, 1)); fig.savefig(f'{FIG}/fig_det.pdf'); plt.close(fig)


def fig_robust():
    d = pd.read_csv('/home/claude/work/res/security/attacks_v4.csv')
    conds = [('clean', 'clean'), ('power_rand', 'C2 random'), ('power_adapt', 'C2$^\\star$ adaptive'),
             ('adapt+shape1', 'C2$^\\star$+C4'), ('joint', 'joint C1--C4')]
    meth = ['cnn', 'dfm3_csi', 'mlp_ctx', 'mlp_ctx_aca', 'mlp_ctx_adv', 'dfm5', 'mlp6c', 'dfm6c']
    lab = {'mlp_ctx': 'Pair-MLP+ctx (conventional)', 'mlp_ctx_aca': 'Pair-MLP+ctx, ACA (ours)'}
    sty = dict(STY); sty['mlp_ctx'] = dict(c='#9b9a97', m='d', ls='--'); sty['mlp_ctx_aca'] = dict(c='#c58a00', m='d', ls='-.')
    fig, ax = plt.subplots(figsize=(3.45, 2.8))
    x = np.arange(len(conds))
    floor = None
    for m in meth:
        r = d[d.method == m].set_index('attack')
        ys = []
        for a, _ in conds:
            if a == 'joint':
                ys.append(r[r.index.str.startswith('joint_')].sort_values('pd5').auc.iloc[0])
            else:
                ys.append(r.loc[a, 'auc'])
        if m == 'dfm3_csi':
            floor = ys[2]
        st = sty[m]
        ax.plot(x, ys, color=st['c'], ls=st['ls'], marker=st['m'], ms=3.5, lw=1.8 if m in ('dfm5', 'dfm6c', 'mlp6c') else 1.0,
                label=lab.get(m, STY.get(m, {}).get('label', m)), zorder=5 if m in ('dfm5', 'dfm6c', 'mlp6c') else 2)
    ax.axhline(floor, color='#52514e', lw=0.6, ls=(0, (2, 2)), zorder=1)
    ax.text(4.45, floor + 0.001, 'CSI-only level', fontsize=6, ha='right', va='bottom', color='#52514e')
    ax.set_xticks(x); ax.set_xticklabels([c for _, c in conds], fontsize=6.5)
    ax.set_ylabel('Mean per-capture AUC'); ax.set_ylim(0.86, 0.99); ax.grid(True, axis='y')
    h, l = ax.get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc='lower center', frameon=False, fontsize=6, ncol=2, columnspacing=1.0, handlelength=2.2,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(pad=0.3, rect=(0, 0.23, 1, 1)); fig.savefig(f'{FIG}/fig_robust.pdf'); plt.close(fig)


def _adaptive_scores_ens(name, d, rng, K=64):
    import run_sec_v4 as R
    obj = R.Neural(name)
    return obj.score(d, None), R.adaptive(obj, d, None, rng), obj


@torch.no_grad()
def fig_floor():
    """Certified floor of DeltaFiLM-C vs attacked detection (C2*), across target FARs (validation-calibrated)."""
    import run_sec_v4 as R, run_security as RS
    from dfv2 import train as T
    P = packs()
    m = (RS.vs['y'] == 0) & (RS.vs['age'] < 15)
    sub = {k: x[m] for k, x in RS.vs.items()}
    alphas = np.array([0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2])
    out = {}
    for name in ['dfm5c', 'dfm5', 'mlp_ctx_adv', 'dfm3_csi']:
        obj = R.Neural(name)
        legit = obj.score(sub, None)
        thr = np.array([Mx.threshold_for_far(legit, a) for a in alphas])
        Y, Sc, Sa, Scsi = [], [], [], []
        for f in FILES:
            d = P[f]; rng = np.random.default_rng(7)
            Y.append(d['y']); Sc.append(obj.score(d, None))
            Sa.append(Sc[-1] if name == 'dfm3_csi' else R.adaptive(obj, d, None, rng))
            if name == 'dfm5c':  # explicit CSI term of the ensemble: mean of s^C over seeds
                sc = []
                for mo, ctx in obj.models:
                    xr, xp, c, _ = T.to_t(d)
                    sc.append(mo.csi(T.rel_tensor(xr, xp), c[:, ctx][:, 0:2]).numpy())
                Scsi.append(np.mean(sc, 0))
        Y, Sc, Sa = np.concatenate(Y), np.concatenate(Sc), np.concatenate(Sa)
        r = dict(clean=[(Sc[Y == 1] > t).mean() for t in thr], adapt=[(Sa[Y == 1] > t).mean() for t in thr],
                 far=[(Sc[Y == 0] > t).mean() for t in thr])
        if name == 'dfm5c':
            Scsi = np.concatenate(Scsi)
            r['floor'] = [(Scsi[Y == 1] > t).mean() for t in thr]
            r['far_csi'] = [(Scsi[Y == 0] > t).mean() for t in thr]
            r['delta'] = [fa - fc for fa, fc in zip(r['far'], r['far_csi'])]
            r['adapt_auc'] = float(np.mean([roc_auc_score(y, s) for y, s in
                                            zip(np.split(Y, np.cumsum([len(P[f]['y']) for f in FILES])[:-1]),
                                                np.split(Sa, np.cumsum([len(P[f]['y']) for f in FILES])[:-1]))]))
        out[name] = r
    json.dump({k: {kk: (list(map(float, vv)) if isinstance(vv, list) else vv) for kk, vv in v.items()} for k, v in out.items()} |
              {'alphas': list(map(float, alphas))}, open('/home/claude/work/res/security/floor_v4.json', 'w'), indent=1)
    _plot_floor(out, alphas)


def _plot_floor(out, alphas):
    alphas = np.asarray(alphas)
    fig, ax = plt.subplots(figsize=(3.45, 2.3))
    c = out['dfm5c']
    ax.fill_between(alphas * 100, np.array(c['floor']) * 100, 0, color=STY['dfm5c']['c'], alpha=0.10, lw=0, zorder=1)
    ax.plot(alphas * 100, np.array(c['floor']) * 100, color=STY['dfm5c']['c'], ls=(0, (3, 2)), lw=1.2,
            label='DeltaFiLM-C certified floor (Thm. 3)', zorder=3)
    for name, lab in [('dfm5c', 'DeltaFiLM-C, attacked (C2$^\\star$)'), ('dfm5', 'DeltaFiLM, attacked (C2$^\\star$)'),
                      ('mlp_ctx_adv', 'Pair-MLP+ctx (adv.), attacked'), ('dfm3_csi', 'DeltaFiLM-CSI (power-blind)')]:
        st = STY[name]
        ax.plot(alphas * 100, np.array(out[name]['adapt']) * 100, color=st['c'], ls=st['ls'], marker=st['m'], ms=3,
                lw=1.6 if name.startswith('dfm5') else 1.0, label=lab, zorder=4)
    ax.set_xscale('log'); ax.set_xticks([0.5, 1, 2, 5, 10, 20]); ax.set_xticklabels(['0.5', '1', '2', '5', '10', '20'])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel('Target false-alarm rate $\\alpha$ (%)'); ax.set_ylabel('Detection rate $P_D$ (%)')
    ax.set_ylim(74, 100); ax.grid(True); ax.legend(loc='lower right', frameon=False, fontsize=5.8)
    fig.tight_layout(pad=0.3); fig.savefig(f'{FIG}/fig_floor.pdf'); plt.close(fig)


def fig_floor_plot():
    d = json.load(open('/home/claude/work/res/security/floor_v4.json'))
    _plot_floor(d, d['alphas'])


def fig_floor_eq():
    """Equal-FAR security figure: attacked detection rate (C2*, test-ROC thresholds) and the certified floor."""
    r = json.load(open('/home/claude/work/res/security/eqfar/report.json'))
    al = 100 * np.array(r['alphas']); R_ = r['res']
    fig, ax = plt.subplots(figsize=(3.45, 2.45))
    fl = 100 * np.array(R_['dfm6c']['floor'])
    ax.fill_between(al, 60, fl, color='#6250d6', alpha=0.08, lw=0)
    ax.plot(al, fl, color='#6250d6', ls=(0, (4, 2)), lw=1.4, label='DeltaFiLM-C certified floor (Thm. 2)', zorder=6)
    lab = {'dfm6c': 'DeltaFiLM-C, attacked', 'mlp6c': 'Pair-MLP-C, attacked', 'dfm5': 'DeltaFiLM, attacked',
           'mlp_ctx_adv': 'Pair-MLP+ctx, adv. ACA, attacked', 'dfm3_csi': 'DeltaFiLM-CSI (power-blind)'}
    for m in ['dfm3_csi', 'mlp_ctx_adv', 'dfm5', 'mlp6c', 'dfm6c']:
        st = STY[m]
        ax.plot(al, 100 * np.array(R_[m]['adapt']), color=st['c'], ls=st['ls'], marker=st['m'], ms=3.5,
                lw=1.6 if m in ('dfm6c', 'mlp6c', 'dfm5') else 1.0, label=lab[m], zorder=5 if m == 'dfm6c' else 3)
    ax.set_xscale('log'); ax.set_xticks(al); ax.set_xticklabels([f'{a:g}' for a in al])
    ax.set_xlabel('False-alarm rate (%)'); ax.set_ylabel('Detection rate under C2$^\\star$ (%)')
    ax.set_ylim(64, 98); ax.grid(True, which='major')
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], loc='lower right', frameon=False, fontsize=5.8, handlelength=2.2)
    fig.tight_layout(pad=0.3); fig.savefig(f'{FIG}/fig_floor.pdf'); plt.close(fig)


def fig_surface():
    """3-D surface: AUC of DeltaFiLM over reference age x Bob-Mallory separation (wide protocol, seed ensemble)."""
    P = packs('wide')
    S = ens('dfm5', 'wide')
    bins = [5, 15, 25, 35, 50, 75, 100, 200, 400.01]
    dists = sorted({int(f.split('_')[1]) for f in FILES})
    Z = np.full((len(dists), len(bins) - 1), np.nan)
    for a, dc in enumerate(dists):
        for b in range(len(bins) - 1):
            aucs = []
            for f in FILES:
                if int(f.split('_')[1]) != dc:
                    continue
                d = P[f]; m = (d['age'] >= bins[b]) & (d['age'] < bins[b + 1])
                if 0 < d['y'][m].sum() < m.sum():
                    aucs.append(roc_auc_score(d['y'][m], S[f][m]))
            Z[a, b] = np.mean(aucs) if aucs else np.nan
    np.save('/home/claude/work/res/tables/HY/surface_dfm5.npy', Z)
    X, Yg = np.meshgrid(np.arange(len(bins) - 1), np.arange(len(dists)))
    fig = plt.figure(figsize=(3.5, 2.45))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(X, Yg, Z, cmap='Blues', vmin=0.45, vmax=1.0, edgecolor='#52514e', linewidth=0.25, antialiased=True)
    ax.set_xticks(range(len(bins) - 1)); ax.set_xticklabels(['5', '15', '25', '35', '50', '75', '100', '200'], fontsize=5.5)
    ax.set_yticks(range(len(dists))); ax.set_yticklabels([f'{dc}' for dc in dists], fontsize=5.5)
    ax.set_xlabel('reference age (ms, bin start)', fontsize=6.5, labelpad=-2); ax.set_ylabel('separation $d$ (cm)', fontsize=6.5, labelpad=-2)
    ax.set_zlabel('AUC', fontsize=6.5, labelpad=-3); ax.tick_params(axis='z', labelsize=5.5, pad=0)
    ax.tick_params(axis='x', pad=-3); ax.tick_params(axis='y', pad=-3)
    ax.set_zlim(0.45, 1.0); ax.view_init(elev=24, azim=-128); ax.set_box_aspect(None, zoom=0.86)
    fig.colorbar(surf, ax=ax, shrink=0.55, pad=0.02).ax.tick_params(labelsize=5.5)
    fig.subplots_adjust(left=0.04, right=0.98, bottom=0.04, top=1.0)
    fig.savefig(f'{FIG}/fig_surface3d.pdf'); plt.close(fig)


def fig_aging():
    P = packs('wide')
    bins = [5, 15, 25, 35, 50, 75, 100, 200, 400.01]
    centers = [10, 20, 30, 42.5, 62.5, 87.5, 150, 300]
    rows = []
    fig, ax = plt.subplots(figsize=(3.45, 2.15))
    for m in ['pearson', 'cnn', 'dfm3_csi', 'mlp_ctx_adv', 'dfm6c', 'dfm5']:
        S = {f: C.pearson(P[f]) for f in FILES} if m == 'pearson' else ens(m, 'wide')
        ys = []
        for b in range(len(bins) - 1):
            aucs = []
            for f in FILES:
                d = P[f]; mm = (d['age'] >= bins[b]) & (d['age'] < bins[b + 1])
                if 0 < d['y'][mm].sum() < mm.sum():
                    aucs.append(roc_auc_score(d['y'][mm], S[f][mm]))
            ys.append(np.mean(aucs)); rows.append(dict(method=m, lo=bins[b], hi=bins[b + 1], auc=ys[-1]))
        st = STY[m]
        ax.plot(centers, ys, color=st['c'], ls=st['ls'], marker=st['m'], ms=3, label=st['label'],
                lw=1.8 if m in ('dfm5', 'dfm6c', 'mlp6c') else 1.0, zorder=5 if m in ('dfm5', 'dfm6c', 'mlp6c') else 2)
    pd.DataFrame(rows).to_csv('/home/claude/work/res/tables/HY/aging_v4.csv', index=False)
    ax.set_xscale('log'); ax.set_xticks([10, 20, 50, 100, 200, 400]); ax.set_xticklabels(['10', '20', '50', '100', '200', '400'])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel('Reference age (ms)'); ax.set_ylabel('AUC'); ax.set_ylim(0.45, 1.0); ax.grid(True)
    ax.legend(loc='lower left', frameon=False, fontsize=5.8)
    fig.tight_layout(pad=0.3); fig.savefig(f'{FIG}/fig_aging.pdf'); plt.close(fig)


def fig_perdist():
    P = packs()
    dists = sorted({int(f.split('_')[1]) for f in FILES})
    fig, axs = plt.subplots(1, 4, figsize=(7.1, 1.95), sharey=True)
    for k, s in enumerate((1, 2, 3, 4)):
        ax = axs[k]
        for m in ['pearson', 'cnn', 'dfm3_csi', 'mlp_ctx_adv', 'mlp6c', 'dfm6c', 'dfm5']:
            if m == 'pearson':
                ys = [roc_auc_score(P[f'{s}_{dc}']['y'], C.pearson(P[f'{s}_{dc}'])) for dc in dists]
            else:
                E = ens(m)
                ys = [roc_auc_score(P[f'{s}_{dc}']['y'], E[f'{s}_{dc}']) for dc in dists]
            st = STY[m]
            ax.plot(dists, ys, color=st['c'], ls=st['ls'], marker=st['m'], ms=2.8, label=st['label'],
                    lw=1.6 if m.startswith('dfm5') else 0.9, zorder=5 if m in ('dfm5', 'dfm6c', 'mlp6c') else 2)
        ax.set_xscale('log'); ax.set_xticks([3, 6, 12, 24, 36]); ax.set_xticklabels(['3', '6', '12', '24', '36'])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_title(f'S{s}', fontsize=7.5); ax.set_xlabel('Separation $d$ (cm)'); ax.grid(True)
        ax.set_ylim(0.70, 1.0)
    axs[0].set_ylabel('AUC ($\\mathcal{P}_{\\rm short}$)')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, frameon=False, fontsize=6, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(pad=0.3, rect=(0, 0.19, 1, 1)); fig.savefig(f'{FIG}/fig_perdist.pdf'); plt.close(fig)


if __name__ == '__main__':
    names = sys.argv[1].split(',') if len(sys.argv) > 1 else ['det', 'robust', 'surface', 'aging', 'perdist', 'floor']
    for n in names:
        globals()[f'fig_{n}']()
        print('done', n, flush=True)
