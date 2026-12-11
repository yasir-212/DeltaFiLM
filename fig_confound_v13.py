"""Fig. confound (v13): same data as figures.py:fig_confound, legend moved outside the axes so it hides no line."""
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, '/home/claude/work')
import figures as F  # noqa: E402  (style and data helpers)
from dfv2 import data as D, pairs as P  # noqa: E402

OUT = '/home/claude/work/paper_v13/figures/fig_confound.pdf'
gl, gm = {0: [], 1: []}, {0: [], 1: []}
for s, d, _ in D.test_files():
    c = D.test_capture(s, d)
    a = P.legacy_consecutive(c); b = P.gap_matched(c, 5, 15, 12, seed=0)
    for y in (0, 1):
        gl[y].append(a['gap_ms'][a['y'] == y]); gm[y].append(b['gap_ms'][b['y'] == y])
fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.7))
bins = np.arange(0, 25, 1.0)
for k, (g, title) in enumerate([(gl, '(a) consecutive pairs'), (gm, r'(b) age-matched $\mathcal{P}_{\rm short}$')]):
    for y, col, lab in [(0, '#2a78d6', 'legitimate'), (1, '#eb6834', 'impostor')]:
        ax[k].hist(np.concatenate(g[y]), bins=bins, density=True, histtype='step', color=col, lw=1.3, label=lab,
                   ls='-' if y == 0 else '--')
    ax[k].set_xlabel('reference age / gap (ms)'); ax[k].set_title(title, fontsize=7.5)
    ax[k].set_yticks([])
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(0.5, 1.0), fontsize=6.5)
fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.86))
fig.savefig(OUT); plt.close(fig)
print('saved', OUT)
