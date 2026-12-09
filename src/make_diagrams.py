"""Draw the diagrams used in the checkpoint slides (no external assets needed)."""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

NAVY = '#16233f'
ORANGE = '#e07b39'
TEAL = '#2f9e9e'
GREY = '#8c8c8c'
LIGHT = '#f4f6fa'


def box(ax, x, y, w, h, text, fc='white', ec=NAVY, fs=11, bold=False, tc=NAVY):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.08',
                                fc=fc, ec=ec, lw=1.6))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
            color=tc, fontweight='bold' if bold else 'normal', linespacing=1.4)


def arrow(ax, x1, y1, x2, y2, color=NAVY, lw=1.8, style='-|>'):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=14, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0))


def pipeline(out):
    fig, ax = plt.subplots(figsize=(13, 4.3))
    ax.set_xlim(0, 13); ax.set_ylim(0.2, 4.6); ax.axis('off')

    box(ax, 0.15, 1.55, 1.45, 1.1, 'LR frames\n($H/4\\times W/4$)', fc=LIGHT, fs=11)
    arrow(ax, 1.6, 2.1, 1.95, 2.1)

    # Part 1 frame-wise
    box(ax, 1.95, 2.95, 3.85, 1.25, '', fc='#fff7f0', ec=ORANGE)
    ax.text(3.87, 3.98, '①  Frame-wise spatial SR', ha='center', fontsize=12,
            color=ORANGE, fontweight='bold')
    ax.text(2.15, 3.45, '•  Bicubic / Lanczos', fontsize=10.5, color=NAVY)
    ax.text(2.15, 3.12, '•  EDSR-lite (CNN, ×4)', fontsize=10.5, color=NAVY)

    # Part 1 temporal
    box(ax, 1.95, 0.75, 3.85, 1.95, '', fc='#f0faf8', ec=TEAL)
    ax.text(3.87, 2.48, '②  Temporal fusion on top', ha='center', fontsize=12,
            color=TEAL, fontweight='bold')
    ax.text(2.15, 2.1, '•  1-2-1 weighted average', fontsize=10.5, color=NAVY)
    ax.text(2.15, 1.72, '•  Flow-aligned fusion with', fontsize=10.5, color=NAVY)
    ax.text(2.35, 1.44, 'photometric consistency weights', fontsize=10.5, color=NAVY)
    ax.text(2.15, 1.02, '•  Unsharp masking (USM)', fontsize=10.5, color=NAVY)

    box(ax, 6.45, 1.55, 1.3, 1.1, 'HR frames\n($H\\times W$)', fc=LIGHT, fs=11)
    arrow(ax, 5.8, 3.55, 7.1, 2.5, color=ORANGE)
    arrow(ax, 5.8, 1.7, 6.45, 1.95, color=TEAL)
    arrow(ax, 7.75, 2.1, 8.1, 2.1)

    box(ax, 8.1, 1.05, 2.25, 2.1,
        'Evaluation\n\nPSNR / SSIM\nLPIPS / tLPIPS\nruntime', fc=LIGHT, fs=10.5)
    arrow(ax, 10.35, 2.1, 10.75, 2.1)
    box(ax, 10.75, 1.25, 2.1, 1.7, 'Ablation:\nis alignment\nworth it?', fc='#fff2f2',
        ec='#c92a2a', fs=10.5)
    ax.text(6.5, 0.38, 'Part 1 = this submission   ·   Part 2 (planned) = EDVR / TecoGAN   ·   '
                       'Part 3 (planned) = uncertainty-aware hybrid pipeline',
            ha='center', fontsize=9.5, color=GREY)
    fig.tight_layout()
    fig.savefig(out, bbox_inches='tight', dpi=170)
    plt.close(fig)


def edsr(out, n_res=12, n_feat=96):
    fig, ax = plt.subplots(figsize=(13, 4.6))
    ax.set_xlim(0, 13); ax.set_ylim(0, 4.6); ax.axis('off')

    box(ax, 0.2, 1.6, 1.15, 1.0, 'LR\ninput', fc=LIGHT, fs=10.5)
    arrow(ax, 1.35, 2.1, 1.75, 2.1)
    box(ax, 1.75, 1.5, 1.35, 1.2, '3×3 conv\n$3\\!\\to\\!%d$' % n_feat, fc='white', fs=10)

    # residual trunk
    box(ax, 3.4, 1.35, 3.3, 1.5, '', fc='#fff7f0', ec=ORANGE)
    ax.text(5.05, 2.62, 'residual trunk × %d' % n_res, ha='center', fontsize=11.5,
            color=ORANGE, fontweight='bold')
    box(ax, 3.65, 1.6, 1.35, 0.75, 'conv 3×3\nReLU\nconv 3×3', fs=8.5, ec=NAVY)
    ax.text(5.9, 2.0, '×0.1\n+ identity', fontsize=9, color=NAVY, va='center')
    arrow(ax, 5.15, 1.72, 5.15, 1.72)

    arrow(ax, 6.7, 2.1, 7.05, 2.1)
    box(ax, 7.05, 1.5, 1.35, 1.2, '3×3 conv\n+ residual\nfrom head', fc='white', fs=9)
    arrow(ax, 8.4, 2.1, 8.75, 2.1)
    box(ax, 8.75, 1.4, 1.5, 1.4, 'PixelShuffle\n2× (x4)', fc='#f0faf8', ec=TEAL, fs=9.5)
    arrow(ax, 10.25, 2.1, 10.6, 2.1)
    box(ax, 10.6, 1.6, 1.3, 1.0, 'HR output\n$H\\times W$', fc=LIGHT, fs=10)

    # residual skip from head to tail
    ax.add_patch(plt.Rectangle((1.75, 0.55), 8.7, 0.06, color=NAVY, alpha=0.25))
    ax.text(6.1, 0.25, 'global residual connection', ha='center', fontsize=9, color=GREY)

    ax.text(6.5, 3.55, 'EDSR-lite: %d residual blocks, %d channels, 2.75 M parameters' % (n_res, n_feat),
            ha='center', fontsize=13, color=NAVY, fontweight='bold')
    ax.text(6.5, 3.1, 'L1 loss on 128×128 HR patches (= 32×32 LR), Adam, cosine LR 1e-4 → 1e-5, 12k steps on a single RTX 4060',
            ha='center', fontsize=10, color=GREY)
    fig.tight_layout()
    fig.savefig(out, bbox_inches='tight', dpi=170)
    plt.close(fig)


def main():
    out = os.path.join('results', 'figures')
    os.makedirs(out, exist_ok=True)
    pipeline(os.path.join(out, 'fig_pipeline.png'))
    edsr(os.path.join(out, 'fig_edsr.png'))
    print('[done] diagrams')


if __name__ == '__main__':
    main()
