"""Architecture overview figure for the final report (Part 1 / 2 / 3)."""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({'font.family': 'DejaVu Sans', 'figure.dpi': 200, 'savefig.dpi': 200})

NAVY = '#1f3a5f'
ORANGE = '#e07b39'
TEAL = '#2f9e9e'
GREEN = '#2f855a'
PURPLE = '#6b46c1'
GREY = '#6b7280'

X0, W, GAP = 0.03, 0.205, 0.035


def box(ax, x, y, w, h, text, color, fs=6.3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.010,rounding_size=0.015',
                                linewidth=1.0, edgecolor=color, facecolor='white'))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, color='#202020')


def arrow(ax, x1, x2, y, color):
    ax.add_patch(FancyArrowPatch((x1, y), (x2, y), arrowstyle='-|>', mutation_scale=8,
                                 linewidth=0.9, color=color, shrinkA=1, shrinkB=1))


def strip(ax, y, label, color, texts, fs=6.3):
    ax.text(X0, y + 0.135, label, fontsize=7.4, color=color, fontweight='bold', va='center')
    for i, t in enumerate(texts):
        x = X0 + i * (W + GAP)
        box(ax, x, y, W, 0.105, t, color, fs=fs)
        if i:
            arrow(ax, x - GAP, x, y + 0.052, color)


def main():
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    strip(ax, 0.795, 'Part 1   frame-wise SR + temporal fusion',
          ORANGE, ['LR frames\n(H/4, W/4)', 'Bicubic / Lanczos\nor EDSR-lite (CNN)',
                   '1-2-1 average or\nflow-aligned fusion', 'HR frames\n(H, W)'])
    strip(ax, 0.565, 'Part 2a   EDVR-lite   (sliding window, T = 5)',
          NAVY, ['5 LR frames', 'PCD alignment\npyramid + DCN', 'TSA fusion\nspatial + temporal',
                 'HR frame'])
    strip(ax, 0.335, 'Part 2b   TecoGAN-lite   (recurrent, 3 frames)',
          PURPLE, ['LR frame t\n+ t-1', 'conv trunk + warped\nprevious HR + 4 res. blocks',
                   'PatchGAN + ping-pong\ntemporal loss', 'HR frame t'])
    strip(ax, 0.105, 'Part 3   uncertainty-aware hybrid',
          GREEN, ['LR frames', 'uncertainty map\n(flow / instability)',
                   'pre-fusion in LR\n= gate, then EDSR', 'post-fusion in HR\n(learned / gated)'])
    ax.text(X0, 0.045, 'Part 3 reuses the Part 1 EDSR-lite weights; the gate decides, per pixel, '
                       'whether neighbouring frames are fused before or after upsampling.',
            fontsize=6.0, color=GREY)

    out = 'results/figures_final/fig_architecture.png'
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, bbox_inches='tight', facecolor='white')
    print('[done] -> ' + out)


if __name__ == '__main__':
    main()
