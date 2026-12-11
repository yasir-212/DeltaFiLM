"""v19 (v16 + DeltaFiLM-I in panel b) closed-loop figure (all numbers read from result files), two panels:
(a) outcome of every power-forged impostor frame on the 28 real test streams for every detector (q = 0.5, chain),
    plus DeltaFiLM-C with every frame protected (q = 1, anchored);
(b) per-stream alert delay under C2* (chain, q = 0.5): fraction of the 28 attacked streams in alert after t seconds;
(the long-session false alerts and the forced-abstention delays of DeltaFiLM-C are reported in the text)."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
W = '/home/claude/work'
R = json.load(open(f'{W}/res/security/report_v10.json'))
LR = json.load(open(f'{W}/res/syn/longrun_v9.json'))
SA = json.load(open(f'{W}/res/security/stale_anchor_v10.json'))
DL = json.load(open(f'{W}/res/security/delays_v14.json'))
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral'], 'mathtext.fontset': 'stix', 'font.size': 8,
                     'axes.labelsize': 8, 'legend.fontsize': 6.8, 'xtick.labelsize': 7.2, 'ytick.labelsize': 7.2,
                     'axes.linewidth': 0.6, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#52514e',
                     'grid.color': '#e4e3df', 'grid.linewidth': 0.5, 'pdf.fonttype': 42, 'hatch.linewidth': 0.5})
C_REJ, C_ACC, C_ABS, C_GRAY = '#2a78d6', '#eb6834', '#8a8984', '#c9c7c0'
RAMP = ['#104281', '#256abf', '#3987e5', '#86b6ef']
LAB = {'dfm6c': 'DeltaFiLM-C', 'dfm2i': 'DeltaFiLM-I', 'mlp_ctx': 'Pair-MLP+ctx, conv.', 'dfm3_csi': 'DeltaFiLM-CSI',
       'cnn': 'CNN-Siamese', 'fcn': 'FCN-Siamese', 'litenp': 'LiteNP-Net', 'neuralpred': 'NeuralPred',
       'npw_age': 'NP, age-whitened', 'pearson': 'Pearson'}
# fixed categorical order (colour + line style + marker as redundant encodings)
STY = {'dfm6c': ('#6250d6', '-', 's', 1.4), 'dfm2i': ('#2a78d6', (0, (5, 1.4)), 'o', 1.4), 'mlp_ctx': ('#9b9a97', '--', 'd', 1.4),
       'dfm3_csi': ('#008300', '-.', 'P', 1.4), 'cnn': ('#1baf7a', (0, (3, 1, 1, 1)), 'v', 1.4), 'fcn': ('#eda100', ':', 'D', 1.4),
       'litenp': ('#eb6834', (0, (6, 2)), '^', 1.4), 'neuralpred': ('#e87ba4', (0, (1, 1)), 'X', 1.4),
       'npw_age': ('#7d4fa0', (0, (4, 1, 1, 1, 1, 1)), 'h', 1.4), 'pearson': ('#b0604c', (0, (2, 2)), 'x', 1.4)}
fig = plt.figure(figsize=(6.6, 2.5))
gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.36, left=0.17, right=0.80, top=0.86, bottom=0.16)

# (a) outcome shares
ax = fig.add_subplot(gs[0])
rows = [('DeltaFiLM-C, $q$=1', 'dfm6c', 'anchored|1.0')] + \
       [(LAB[n], n, 'chain|0.5') for n in ['dfm6c', 'dfm2i', 'mlp_ctx', 'dfm3_csi', 'cnn', 'fcn', 'litenp', 'neuralpred', 'npw_age', 'pearson']
        if f'{n}|none' in R]
y = np.arange(len(rows))[::-1].astype(float); y[1:] -= 0.35; y[5:] -= 0.35
for yi, (lab, n, k) in zip(y, rows):
    h = R[f'{n}|none'][k]['h1att']; r, a, b = 100 * h['rej'], 100 * h['acc'], 100 * h['abst']
    ax.barh(yi, r, color=C_REJ, edgecolor='white', linewidth=0.8, height=0.72)
    ax.barh(yi, a, left=r, color=C_ACC, edgecolor='white', linewidth=0.8, height=0.72)
    ax.barh(yi, b, left=r + a, color='white', edgecolor=C_ABS, hatch='////', linewidth=0.6, height=0.72)
    if r > 9:
        ax.text(r - 1.2, yi, f'{r:.1f}', ha='right', va='center', color='white', fontsize=6.4, fontweight='bold')
    else:
        ax.text(r + 1.0, yi, f'{r:.1f}', ha='left', va='center', color='white', fontsize=6.4, fontweight='bold')
ax.set_yticks(y); ax.set_yticklabels([r_[0] for r_ in rows], fontsize=6.8)
for t in ax.get_yticklabels()[:2]:
    t.set_fontweight('bold')
ax.set_xlim(0, 100); ax.set_xlabel('impostor frames under power forgery (%)')
ax.tick_params(axis='y', length=0)
ax.text(-0.02, (y[4] + y[5]) / 2 - 0.02, '', transform=ax.get_yaxis_transform())
ax.set_title('(a) Outcome of every impostor frame ($q$=0.5, chain)', fontsize=8, loc='left', pad=13)
ax.legend(handles=[Patch(facecolor=C_REJ, label='rejected'), Patch(facecolor=C_ACC, label='accepted'),
                   Patch(facecolor='white', edgecolor=C_ABS, hatch='////', label='abstained')],
          loc='lower left', bbox_to_anchor=(-0.02, 0.985), ncol=3, frameon=False, handlelength=1.2, columnspacing=0.9, borderaxespad=0.1)
ax.grid(True, axis='x', zorder=0); ax.set_axisbelow(True)

# (b) alert delay per stream
ax = fig.add_subplot(gs[1])
for n in ['pearson', 'npw_age', 'neuralpred', 'litenp', 'fcn', 'cnn', 'dfm3_csi', 'mlp_ctx', 'dfm2i', 'dfm6c']:
    if n not in DL:
        continue
    d = np.sort([v for v in DL[n] if v is not None]); N = len(DL[n])
    xs = np.concatenate([[0.05], d, [60.0]]); ps = np.concatenate([[0], np.arange(1, len(d) + 1) / N, [len(d) / N]])
    c, ls, mk, lw = STY[n]
    ax.step(xs, ps, where='post', color=c, ls=ls, lw=lw, label=f'{LAB[n].replace(", conv.", "")} ({len(d)}/{N})', zorder=6 if n == 'dfm6c' else 3)
ax.set_xscale('log'); ax.set_xlim(0.1, 60); ax.set_ylim(0, 1.03)
ax.set_xticks([0.1, 0.3, 1, 3, 10, 30]); ax.set_xticklabels(['0.1', '0.3', '1', '3', '10', '30'])
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel('time from first impostor frame to alert (s)'); ax.set_ylabel('fraction of attacked streams in alert')
ax.set_title('(b) Station alert under power forgery', fontsize=8, loc='left', pad=13)
h_, l_ = ax.get_legend_handles_labels()
ax.legend(h_[::-1], l_[::-1], loc='upper left', bbox_to_anchor=(1.02, 1.03), frameon=False, handlelength=2.4, fontsize=6.2, labelspacing=0.45,
          title='streams in alert', title_fontsize=6.2, alignment='left')
ax.grid(True, zorder=0); ax.set_axisbelow(True)

fig.savefig(f'{W}/paper_v19/figures/fig_closedloop_v19.pdf'); fig.savefig('/tmp/fig_closedloop_v19.png', dpi=200)
print('ok')
