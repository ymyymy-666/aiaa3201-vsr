"""Final figures for the complete project (Part 1 + 2 + 3)."""
import argparse
import csv
import os
import sys

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.video_io import load_frames  # noqa: E402

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.dpi': 160, 'savefig.dpi': 160})

COLORS = {'interpolation': '#9aa0a6', 'classical temporal': '#2f9e9e',
          'single-frame CNN': '#e07b39', 'CNN + naive fusion': '#c9a227',
          'CNN + aligned fusion': '#c92a2a', 'Part 2: EDVR-lite': '#2b6cb0',
          'Part 2: TecoGAN-lite': '#6b46c1', 'Part 3: hybrid / pre-fusion': '#2f855a'}
NICE = {'bicubic': 'Bicubic', 'lanczos': 'Lanczos', 'edsr_lite': 'EDSR-lite',
        'edsr_temporal': 'EDSR + 1-2-1', 'edsr_flow': 'EDSR + aligned',
        'temporal_avg': 'T-avg', 'temporal_avg_usm': 'T-avg + USM',
        'flow_aligned': 'Flow-aligned', 'flow_aligned_usm': 'Flow + USM',
        'edvr_lite': 'EDVR-lite', 'tecogan_lite': 'TecoGAN-lite',
        'tecogan_lite_long': 'TecoGAN-lite (24k)',
        'hybrid_conf_g1': 'Hybrid (conf gate)', 'hybrid_inst_t0.02': 'Hybrid (instability)',
        'hybrid_inst_t0.03': 'Hybrid (instability)',
        'prefusion_t0.04': 'Pre-fusion LR', 'prefusion_t0.08': 'Pre-fusion LR (soft)',
        'prefusion_t0.06': 'Pre-fusion (ours)',
        'prepost_t0.04': 'Pre + post fusion', 'prepost_t0.06': 'Pre + post fusion',
        'hybrid_learned': 'Hybrid (learned)'}


def read_master(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            r['psnr'] = float(r['psnr']); r['ssim'] = float(r['ssim'])
            r['lpips'] = float(r['lpips']); r['t_lpips'] = float(r['t_lpips'])
            r['flicker'] = float(r['flicker'])
            rows.append(r)
    return rows


def fig_pareto(rows, clip, out_png):
    skip = {'lanczos', 'hybrid_learned'}
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    pts = [r for r in rows if r['clip'] == clip and r['method'] not in skip]
    xmid = 0.5 * (min(r['t_lpips'] for r in pts) + max(r['t_lpips'] for r in pts))
    yrange = max(r['psnr'] for r in pts) - min(r['psnr'] for r in pts)
    thr = 0.055 * yrange
    left_ys, right_ys = [], []
    for r in sorted(pts, key=lambda r: -r['psnr']):
        ax.scatter(r['t_lpips'], r['psnr'], s=80, color=COLORS.get(r['family'], '#444'),
                   edgecolor='white', linewidth=0.9, zorder=3)
        txt = NICE.get(r['method'], r['method'])
        right = r['t_lpips'] > xmid
        ys = right_ys if right else left_ys
        dy = 6
        for cand in (6, -9, -24):
            dy = cand
            if not any(abs(r['psnr'] + dy / 470.0 * yrange / 0.9 - y) < thr for y in ys):
                break
        ys.append(r['psnr'] + dy / 470.0 * yrange / 0.9)
        ax.annotate(txt, (r['t_lpips'], r['psnr']), fontsize=7.6, color='#202020',
                    xytext=(8 if right else -8, dy), textcoords='offset points',
                    ha='left' if right else 'right')
    ax.margins(x=0.14, y=0.18)
    ax.set_xlabel('tLPIPS temporal inconsistency   (left = more stable)')
    ax.set_ylabel('PSNR in dB   (up = more accurate)')
    ax.invert_xaxis()
    ax.set_title('Accuracy vs temporal stability - ' + clip.replace('_', ' '))
    handles = [plt.Line2D([], [], marker='o', ls='', color=c, label=f)
               for f, c in COLORS.items()]
    ax.legend(handles=handles, fontsize=7.2, loc='lower left', framealpha=0.9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches='tight')
    plt.close(fig)


def fig_bars(rows, clip, methods, out_png):
    sel = [r for r in rows if r['clip'] == clip and r['method'] in methods]
    sel.sort(key=lambda r: methods.index(r['method']))
    keys = [('psnr', 'PSNR (dB) - higher is better'), ('lpips', 'LPIPS - lower is better'),
            ('t_lpips', 'tLPIPS - lower is better'), ('flicker', 'flicker - lower is better')]
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.9))
    for ax, (k, label) in zip(axes, keys):
        vals = [r[k] for r in sel]
        cols = [COLORS.get(r['family'], '#444') for r in sel]
        bars = ax.bar(range(len(sel)), vals, color=cols, width=0.66)
        ax.set_xticks(range(len(sel)))
        ax.set_xticklabels([NICE.get(r['method'], r['method']) for r in sel],
                           rotation=32, ha='right', fontsize=8)
        ax.set_title(label, fontsize=10.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f'{v:.2f}' if k == 'psnr' else f'{v:.3f}',
                    ha='center', va='bottom', fontsize=7.8)
        lo, hi = min(vals), max(vals)
        span = hi - lo
        ax.set_ylim(lo - span * 0.10, hi + span * 0.16)
        ax.grid(alpha=0.18, axis='y')
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches='tight')
    plt.close(fig)


def fig_zoom(frames_dir, gt_dir, frame_idx, crops, methods, out_png):
    gt = load_frames(gt_dir)[frame_idx]
    items = [(NICE.get(m, m), load_frames(os.path.join(frames_dir, m))[frame_idx]) for m in methods]
    items.append(('Ground truth', gt))
    n = len(items)
    fig, axes = plt.subplots(1 + len(crops), n, figsize=(2.9 * n, 3.4 + 2.1 * len(crops)),
                             gridspec_kw={'height_ratios': [1] + [0.85] * len(crops)})
    for j, (title, img) in enumerate(items):
        axes[0, j].imshow(img)
        axes[0, j].set_title(title, fontsize=10)
        axes[0, j].axis('off')
        for (x, y, s) in crops:
            axes[0, j].add_patch(plt.Rectangle((x, y), s, s, fill=False, ec='#ff3860', lw=1.6))
        for i, (x, y, s) in enumerate(crops, start=1):
            patch = img[y:y + s, x:x + s]
            patch = cv2.resize(patch, (s * 2, s * 2), interpolation=cv2.INTER_NEAREST)
            axes[i, j].imshow(patch)
            axes[i, j].axis('off')
    fig.tight_layout(pad=0.3)
    fig.savefig(out_png, bbox_inches='tight')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--master', default='results/metrics/master_table.csv')
    ap.add_argument('--out', default='results/figures_final')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows = read_master(args.master)

    part2 = ['bicubic', 'edsr_lite', 'edsr_flow', 'edvr_lite', 'tecogan_lite', 'tecogan_lite_long']
    for clip in ['sintel_b', 'wild']:
        fig_pareto(rows, clip, os.path.join(args.out, 'pareto_%s.png' % clip))
        avail = [m for m in part2 if any(r['clip'] == clip and r['method'] == m for r in rows)]
        fig_bars(rows, clip, avail, os.path.join(args.out, 'part2_bars_%s.png' % clip))

    avail = [m for m in ['bicubic', 'edsr_lite', 'edvr_lite', 'tecogan_lite']
             if os.path.isdir(os.path.join('results/frames_png/sintel_b', m))]
    if avail:
        fig_zoom('results/frames_png/sintel_b', 'data/clips/sintel_b/HR', 20,
                 [(120, 60, 90), (520, 250, 80)], avail,
                 os.path.join(args.out, 'qual_sintel_b.png'))
    avail = [m for m in ['bicubic', 'edsr_lite', 'edvr_lite', 'tecogan_lite']
             if os.path.isdir(os.path.join('results/frames_png/wild', m))]
    if avail:
        fig_zoom('results/frames_png/wild', 'data/clips/wild/HR', 10,
                 [(300, 180, 110), (760, 340, 100)], avail,
                 os.path.join(args.out, 'qual_wild.png'))
    print('[done] -> %s' % args.out)


if __name__ == '__main__':
    main()
