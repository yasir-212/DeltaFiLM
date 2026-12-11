"""v10 main figure: closed-loop operation of the AP pipeline (all numbers read from result files).
(a) outcome of every power-forged impostor frame on the 28 real test streams (rejected / accepted / abstained = 100%);
(b) false alerts per station-hour in the long simulated sessions, fade-gated rule vs the same rule without the gate;
(c) forced abstention: time from jamming onset to the AP's solicitation of a protected frame (stale-anchor rule)."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
R = json.load(open('/home/claude/work/res/security/report_v10.json'))
LR = json.load(open('/home/claude/work/res/syn/longrun_v9.json'))
SA = json.load(open('/home/claude/work/res/security/stale_anchor_v10.json'))
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral'], 'mathtext.fontset': 'stix', 'font.size': 8,
                     'axes.labelsize': 8, 'legend.fontsize': 7, 'xtick.labelsize': 7.2, 'ytick.labelsize': 7.2,
                     'axes.linewidth': 0.6, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#52514e',
                     'grid.color': '#e4e3df', 'grid.linewidth': 0.5, 'pdf.fonttype': 42, 'hatch.linewidth': 0.5})
C_REJ, C_ACC, C_ABS, C_GRAY = '#2a78d6', '#eb6834', '#8a8984', '#c9c7c0'
RAMP = ['#104281', '#256abf', '#3987e5', '#86b6ef']
fig = plt.figure(figsize=(6.6, 2.55))
gs = fig.add_gridspec(1, 3, width_ratios=[1.45, 1.0, 0.95], wspace=0.42, left=0.155, right=0.975, top=0.80, bottom=0.22)

# (a) outcome shares
ax = fig.add_subplot(gs[0])
rows = [('DeltaFiLM-C, $q$=1', 'dfm6c', 'anchored|1.0'), ('DeltaFiLM-C, $q$=0.75', 'dfm6c', 'chain|0.75'),
        ('DeltaFiLM-C, $q$=0.5', 'dfm6c', 'chain|0.5'), ('DeltaFiLM-C, $q$=0.25', 'dfm6c', 'chain|0.25'),
        ('DeltaFiLM-I, $q$=0.5', 'dfm2i', 'chain|0.5'), ('Pair-MLP+ctx, $q$=0.5', 'mlp_ctx', 'chain|0.5'),
        ('DeltaFiLM-CSI, $q$=0.5', 'dfm3_csi', 'chain|0.5'), ('CNN-Siamese, $q$=0.5', 'cnn', 'chain|0.5')]
y = np.arange(len(rows))[::-1].astype(float); y[4:] -= 0.45
for yi, (lab, n, k) in zip(y, rows):
    h = R[f'{n}|none'][k]['h1att']; r, a, b = 100 * h['rej'], 100 * h['acc'], 100 * h['abst']
    ax.barh(yi, r, color=C_REJ, edgecolor='white', linewidth=0.8, height=0.72)
    ax.barh(yi, a, left=r, color=C_ACC, edgecolor='white', linewidth=0.8, height=0.72)
    ax.barh(yi, b, left=r + a, color='white', edgecolor=C_ABS, hatch='////', linewidth=0.6, height=0.72)
    ax.text(r - 1.5, yi, f'{r:.1f}', ha='right', va='center', color='white', fontsize=6.8, fontweight='bold')
ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows])
ax.set_xlim(0, 100); ax.set_xlabel('impostor frames under power forgery (%)')
ax.tick_params(axis='y', length=0)
ax.set_title('(a) Outcome of every impostor frame', fontsize=8, loc='left', pad=14)
ax.legend(handles=[Patch(facecolor=C_REJ, label='rejected'), Patch(facecolor=C_ACC, label='accepted'),
                   Patch(facecolor='white', edgecolor=C_ABS, hatch='////', label='abstained')],
          loc='lower left', bbox_to_anchor=(-0.02, 1.0), ncol=3, frameon=False, handlelength=1.2, columnspacing=0.9, borderaxespad=0.1)
ax.grid(True, axis='x', zorder=0); ax.set_axisbelow(True)

# (b) false alerts per station-hour, gated vs ungated
ax = fig.add_subplot(gs[1])
cfg = [('chain|0.75', 'ch.\n0.75'), ('chain|0.5', 'ch.\n0.5'), ('chain|0.25', 'ch.\n0.25'), ('anchored|0.5', 'anc.\n0.5')]
x = np.arange(len(cfg)); w = 0.2
for i, (rx, off) in enumerate((('A', -1.5), ('B', 0.5))):
    g = [LR[rx][c]['per_hour'] for c, _ in cfg]; u = [LR[rx][c]['per_hour_plain'] for c, _ in cfg]
    ax.bar(x + off * w, u, w, color=C_GRAY, edgecolor='white', linewidth=0.6, label='without gate' if i == 0 else None)
    ax.bar(x + (off + 1) * w, g, w, color=C_REJ, edgecolor='white', linewidth=0.6, label='fade-gated' if i == 0 else None)
    for xi, gv in zip(x + (off + 1) * w, g):
        ax.text(xi, gv + 0.25, f'{gv:.1f}', ha='center', va='bottom', fontsize=5.8, color='#0b0b0b', rotation=90)
ax.set_xticks(x); ax.set_xticklabels([c[1] for c in cfg])
ax.set_ylabel('false alerts per station-hour'); ax.set_ylim(0, 12.5)
ax.text(0.98, 0.97, 'left bar pair: receiver A\nright bar pair: receiver B', transform=ax.transAxes, ha='right', va='top', fontsize=6.2, color='#52514e')
ax.set_title('(b) Long sessions, 12 station-hours', fontsize=8, loc='left', pad=14)
ax.legend(loc='lower left', bbox_to_anchor=(-0.02, 1.0), ncol=2, frameon=False, handlelength=1.2, columnspacing=0.9, borderaxespad=0.1)
ax.grid(True, axis='y', zorder=0); ax.set_axisbelow(True)

# (c) forced abstention: time to solicitation
ax = fig.add_subplot(gs[2])
for col, (k, lab) in zip(RAMP, [('jam|anchored|1.0', '$q$=1'), ('jam|chain|0.75', '$q$=0.75'), ('jam|chain|0.5', '$q$=0.5'), ('jam|chain|0.25', '$q$=0.25')]):
    d = np.sort(np.array(SA[k]['delays_ms'])) / 1e3; p = np.arange(1, len(d) + 1) / len(d)
    ax.step(np.concatenate([[0], d]), np.concatenate([[0], p]), where='post', color=col, lw=1.3, label=lab)
ax.set_xlim(0, 1.2); ax.set_ylim(0, 1.02); ax.set_xticks([0, 0.4, 0.8, 1.2])
ax.set_xlabel('onset to solicitation (s)'); ax.set_ylabel('fraction of 140 jamming trials')
ax.legend(loc='lower right', frameon=False, handlelength=1.4, borderaxespad=0.2)
ax.set_title('(c) Forced abstention', fontsize=8, loc='left', pad=14)
ax.grid(True, zorder=0); ax.set_axisbelow(True)
fig.savefig('/home/claude/work/paper_v8/figures/fig_closedloop_v10.pdf'); fig.savefig('/tmp/fig_closedloop_v10.png', dpi=220)
print('ok')
