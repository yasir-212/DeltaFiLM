"""v9 supplementary figure: closed-loop replay of one real test stream, chain maintenance, q = 0.5, adaptive power
forgery on every impostor frame; certified DeltaFiLM-C vs conventionally trained Pair-MLP+ctx.
The stream is chosen without looking at the figure: the test stream whose DeltaFiLM-C per-frame detection under attack
is closest to the median over the 28 streams. Usage: python fig_op_v9.py"""
import sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, '/home/claude/work')
import torch; torch.set_num_threads(1)
from dfv2 import stream as S
import stream_v7 as V7
import stream_v9 as V
import report_v9 as R

MODE, Q = 'chain', 0.5
REP = json.load(open('/home/claude/work/res/security/stream_v9/report_v9.json'))
runs = R.load('test', 'dfm6c')[(MODE, Q, 'h1att')]
pd = {tag: x['rej'][x['dec'] & x['mal']].mean() for tag, x in runs.items() if (x['dec'] & x['mal']).any()}
med = np.median(list(pd.values())); cap = min(pd, key=lambda k: abs(pd[k] - med))
print('median stream', cap, pd[cap], med)

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral'], 'mathtext.fontset': 'stix', 'font.size': 8.5,
                     'axes.labelsize': 8.5, 'legend.fontsize': 7.5, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
                     'axes.linewidth': 0.6, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#52514e',
                     'grid.color': '#e4e3df', 'grid.linewidth': 0.5, 'pdf.fonttype': 42})
C_LEG, C_IMP, C_TAU, C_AL = '#2a78d6', '#d64933', '#3d3d3a', '#f3c7c0'
out = {}
for name in ['dfm6c', 'mlp_ctx']:
    sc = V7.load(name)
    for tag, v in V7.streams('test'):
        if tag != cap:
            continue
        seed = 1000 * int(tag.split('_')[0]) + int(tag.split('_')[1])
        La = V.LagScores(v, sc, attack=True, rng=np.random.default_rng(11), blind=False)
        prot = V.protect_mask(v, Q, seed)
        x = V.replay(v.t_ms, v.cap.is_mal, prot, La.get, MODE, attack=True)
        kb = REP[f'{name}|none'][f'{MODE}|{Q}']['kb']
        out[name] = (x, kb)
dur = (out['dfm6c'][0]['t'][-1] - out['dfm6c'][0]['t'][0]) / 1e3
L = 10.0; t0 = max(0.0, 0.5 * (dur - L))
fig, axes = plt.subplots(2, 1, figsize=(6.2, 3.9), sharex=True)
for ax, (name, lab) in zip(axes, [('dfm6c', '(a) DeltaFiLM-C (certified)'), ('mlp_ctx', '(b) Pair-MLP+ctx (conventional training)')]):
    x, kb = out[name]
    al, _ = V.alert(x, kb)
    t = (x['t'] - x['t'][0]) / 1e3; m = x['mal'].astype(bool); d = x['dec'].astype(bool); sc_ = x['score']; tau = x['tau']
    w = (t >= t0) & (t <= t0 + L)
    on = np.where(w & al)[0]
    if len(on):
        starts = [on[0]] + [on[i] for i in range(1, len(on)) if on[i] != on[i - 1] + 1]
        ends = [on[i - 1] for i in range(1, len(on)) if on[i] != on[i - 1] + 1] + [on[-1]]
        for k, (a_, b_) in enumerate(zip(starts, ends)):
            ax.axvspan(t[a_], t[b_], color=C_AL, alpha=0.55, lw=0, zorder=0, label='station in alert' if k == 0 else None)
    wl, wm = w & d & ~m, w & d & m
    lo = np.nanmin(sc_[w & d]); hi = np.nanmax(sc_[w & d]); pad = 0.06 * (hi - lo)
    ax.scatter(t[wl], sc_[wl], s=3.0, color=C_LEG, lw=0, label="station's unprotected frames", zorder=3, alpha=0.85)
    ax.scatter(t[wm], sc_[wm], s=14, marker='^', color=C_IMP, edgecolor='white', linewidth=0.4,
               label='impostor frames (adaptive power)', zorder=4)
    ax.step(t[w], tau[w], where='post', color=C_TAU, lw=1.0, ls='--', label=r'threshold $\tau$ (causal)', zorder=5)
    ax.set_ylim(lo - pad, hi + pad); ax.grid(True, axis='y', zorder=0)
    det = x['rej'][wm].mean() if wm.any() else np.nan
    capw = x['cap'][wm].mean() if wm.any() else np.nan
    ax.set_title(lab + f': {100*det:.0f}% of decided impostor frames rejected in this window, {100*capw:.0f}% captured references',
                 fontsize=8.0, loc='left', pad=3)
    ax.set_ylabel('score')
    print(name, 'kb', kb, 'det', det, 'cap', capw)
axes[-1].set_xlabel('time in stream (s)')
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.005), columnspacing=1.2, handletextpad=0.4)
fig.tight_layout(pad=0.3, rect=(0, 0.06, 1, 1))
fig.savefig('/home/claude/work/paper_v8/figures/fig_op_stream.pdf'); fig.savefig('/tmp/fig_op_stream.png', dpi=200)
json.dump(dict(cap=cap, t0=t0, L=L), open('/home/claude/work/res/security/stream_v9/fig_op_v9.json', 'w'))
print('ok', cap, t0)
