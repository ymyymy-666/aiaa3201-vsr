"""Training curves: the first run (direct image prediction) vs. the final run
(residual target + resolution-aligned patch sampling)."""
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                     'axes.spines.top': False, 'axes.spines.right': False})

RUNS = [
    ('results/metrics/train_log.csv', 'Run 1 — predicts the image directly', '#b0b8c6', 1.6),
    ('results/metrics/train_log_res.csv', 'Run 2 — residual on top of bicubic (final)', '#e07b39', 2.2),
]
OUT = 'results/figures/fig_train.png'


def load(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append((int(r['iter']), float(r['loss']), float(r['val_psnr'])))
    return rows


fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.6, 3.6))
for path, label, color, lw in RUNS:
    if not os.path.exists(path):
        continue
    rows = load(path)
    it, loss, vp = ([r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows])
    a1.plot(it, loss, color=color, lw=lw, label=label)
    a2.plot(it, vp, color=color, lw=lw, label=f'{label} (best {max(vp):.1f} dB)')

a1.set_yscale('log')
a1.set_xlabel('iteration')
a1.set_ylabel('L1 loss (log scale)')
a1.set_title('Training loss')
a1.grid(alpha=0.25)
a1.legend(fontsize=8.5, frameon=False)

a2.set_xlabel('iteration')
a2.set_ylabel('validation PSNR (dB)')
a2.set_title('Validation PSNR (patch-level, same protocol)')
a2.set_ylim(5, 40)
a2.grid(alpha=0.25)
a2.legend(fontsize=8.5, frameon=False, loc='lower right')

fig.tight_layout()
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, bbox_inches='tight', dpi=170)
print(f'[done] {OUT}')
