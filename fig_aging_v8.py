"""v8 Fig. aging: AUC vs reference age from res/tables/HY/aging_v4.csv (P_wide, age-matched bins, seed ensembles),
with the operating envelope [5, A_op] shaded. Sized for 0.72 textwidth of the 12 pt single-column manuscript (no scaling).
Usage: python fig_aging_v8.py A_op"""
import sys, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.ticker

A = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
OUT = '/home/claude/work/paper_v8/figures/fig_aging.pdf'
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral'],
                     'font.size': 8.5, 'axes.labelsize': 8.5, 'legend.fontsize': 7.5, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
                     'axes.linewidth': 0.6, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#52514e',
                     'grid.color': '#e4e3df', 'grid.linewidth': 0.5, 'pdf.fonttype': 42, 'mathtext.fontset': 'stix'})
STY = [('pearson', '#b0604c', 'x', ':', 'Pearson'),
       ('cnn', '#1baf7a', 'v', '--', 'CNN-Siamese'),
       ('dfm3_csi', '#008300', 'P', '-.', 'DeltaFiLM-CSI'),
       ('mlp_ctx_adv', '#eda100', 'D', ':', 'Pair-MLP+ctx, adv. ACA'),
       ('dfm6c', '#6250d6', 's', '-', 'DeltaFiLM-C (certified)'),
       ('dfm5', '#2a78d6', 'o', '-', 'DeltaFiLM')]
d = pd.read_csv('/home/claude/work/res/tables/HY/aging_v4.csv')
centers = {5: 10, 15: 20, 25: 30, 35: 42.5, 50: 62.5, 75: 87.5, 100: 150, 200: 300}
fig, ax = plt.subplots(figsize=(3.6, 2.0))
ax.axvspan(5, A, color='#6250d6', alpha=0.10, lw=0, zorder=0)
ax.axvline(A, color='#6250d6', lw=0.7, ls='--', zorder=1)
ax.text(np.sqrt(7.5 * A), 0.50, 'PLA\nenvelope\n' + r'$a\leq A_{\rm op}$', color='#4a3cb0', fontsize=7.5, va='bottom', ha='center', linespacing=1.1)
for m, c, mk, ls, lab in STY:
    r = d[d.method == m].sort_values('lo')
    x = [centers[int(l)] for l in r.lo]
    main = m in ('dfm5', 'dfm6c')
    ax.plot(x, r.auc, color=c, ls=ls, marker=mk, ms=3.2, lw=1.7 if main else 1.0, label=lab, zorder=5 if main else 3)
ax.set_xscale('log'); ax.set_xlim(7.5, 380)
ax.set_xticks([10, 20, 50, 100, 200]); ax.set_xticklabels(['10', '20', '50', '100', '200'])
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel('Reference age (ms)'); ax.set_ylabel('AUC'); ax.set_ylim(0.48, 1.0); ax.grid(True, zorder=0)
leg = ax.legend(loc='upper right', bbox_to_anchor=(1.0, 1.02), frameon=True, framealpha=1.0, edgecolor='none', facecolor='white', ncol=1,
                borderpad=0.3, handlelength=2.4, labelspacing=0.25)
leg.set_zorder(10)
fig.tight_layout(pad=0.25); fig.savefig(OUT); plt.close(fig)
# overlap check: legend bbox vs line points in display coordinates
fig2 = plt.figure()
print('saved', OUT)
