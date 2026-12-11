"""v8 supplementary figure: closed-loop replay of one real test stream under per-frame adaptive power forgery,
anchored maintenance (q = 1), certified DeltaFiLM-C vs the conventionally trained Pair-MLP+ctx.
Scores of legitimate and impostor frames, the causal threshold tau, and station-alert periods (block rule, k_b from
validation). Usage: python fig_op_v8.py [capture] [t0_s] [len_s]"""
import sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, '/home/claude/work')
from dfv2 import stream as S
import stream_report_v8 as SR

cap = sys.argv[1] if len(sys.argv) > 1 else '2_12'
t0 = float(sys.argv[2]) if len(sys.argv) > 2 else 6.0
L = float(sys.argv[3]) if len(sys.argv) > 3 else 10.0
REP = json.load(open('/home/claude/work/res/security/stream_v8/report.json'))
A = REP['A_op']
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral'], 'mathtext.fontset': 'stix', 'font.size': 8.5,
                     'axes.labelsize': 8.5, 'legend.fontsize': 7.5, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
                     'axes.linewidth': 0.6, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#52514e',
                     'grid.color': '#e4e3df', 'grid.linewidth': 0.5, 'pdf.fonttype': 42})
C_LEG, C_IMP, C_TAU, C_AL = '#2a78d6', '#d64933', '#3d3d3a', '#f3c7c0'
fig, axes = plt.subplots(2, 1, figsize=(6.2, 3.9), sharex=True)
for ax, (name, lab) in zip(axes, [('dfm6c', '(a) DeltaFiLM-C (certified), anchored references'),
                                  ('mlp_ctx', '(b) Pair-MLP+ctx (conventional training), anchored references')]):
    tags, runs = SR.load('test', 'ver1', name); x = runs[(cap, 'h1att')]
    kb = REP['runs'][f'ver1|{name}']['kb']
    rej, fb = SR.apply_env(x, A)
    al = S.block_alerts(rej, 10, 10, kb)
    t = (x['t'] - x['t'][0]) / 1e3; m = x['mal'].astype(bool); sc = x['score']; tau = x['tau']
    w = (t >= t0) & (t <= t0 + L)
    # alert periods as shaded spans
    on = np.where(w & al)[0]
    if len(on):
        starts = [on[0]] + [on[i] for i in range(1, len(on)) if on[i] != on[i - 1] + 1]
        ends = [on[i - 1] for i in range(1, len(on)) if on[i] != on[i - 1] + 1] + [on[-1]]
        for k, (a_, b_) in enumerate(zip(starts, ends)):
            ax.axvspan(t[a_], t[b_], color=C_AL, alpha=0.55, lw=0, zorder=0, label='station in alert' if k == 0 else None)
    lo, hi = np.min(sc[w]), np.max(sc[w]); pad = 0.06 * (hi - lo)
    ax.scatter(t[w & ~m], sc[w & ~m], s=3.0, color=C_LEG, lw=0, label='legitimate frames', zorder=3, alpha=0.85)
    ax.scatter(t[w & m], sc[w & m], s=14, marker='^', color=C_IMP, edgecolor='white', linewidth=0.4,
               label='impostor frames (adaptive power)', zorder=4)
    ax.step(t[w], tau[w], where='post', color=C_TAU, lw=1.0, ls='--', label=r'threshold $\tau$ (causal)', zorder=5)
    ax.set_ylim(lo - pad, hi + pad); ax.grid(True, axis='y', zorder=0)
    det = rej[m & w].mean() if (m & w).any() else np.nan
    ax.set_title(lab + f'  —  impostor frames rejected in window: {100*det:.0f}%', fontsize=8.5, loc='left', pad=3)
    ax.set_ylabel('score')
axes[-1].set_xlabel('time in stream (s)')
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.005), columnspacing=1.2, handletextpad=0.4)
fig.tight_layout(pad=0.3, rect=(0, 0.06, 1, 1))
fig.savefig('/home/claude/work/paper_v8/figures/fig_op_stream.pdf'); fig.savefig('/tmp/fig_op_stream.png', dpi=200)
print('ok', cap)
