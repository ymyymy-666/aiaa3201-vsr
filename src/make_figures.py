"""Generate all figures used in the checkpoint video / report."""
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

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 11,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.dpi': 160,
    'savefig.dpi': 160,
})

ORDER = ['bicubic', 'lanczos', 'edsr_lite', 'edsr_temporal', 'edsr_flow',
         'temporal_avg_usm', 'flow_aligned_usm']
CORE = ['bicubic', 'lanczos', 'edsr_lite', 'temporal_avg_usm', 'edsr_temporal',
        'edsr_flow', 'flow_aligned_usm']
NICE = {'bicubic': 'Bicubic', 'lanczos': 'Lanczos', 'edsr_lite': 'EDSR-lite (ours)',
        'edsr_temporal': 'EDSR + 1-2-1 avg', 'edsr_flow': 'EDSR + aligned fusion',
        'temporal_avg': 'Temporal avg', 'temporal_avg_usm': 'Temporal avg + USM',
        'flow_aligned': 'Flow-aligned fusion', 'flow_aligned_usm': 'Flow-aligned + USM'}
COLORS = {'bicubic': '#8c8c8c', 'lanczos': '#5b7fd4', 'edsr_lite': '#e07b39',
        'edsr_temporal': '#c9a227', 'edsr_flow': '#c92a2a',
        'temporal_avg': '#4caf7d', 'temporal_avg_usm': '#9c5bb7',
        'flow_aligned': '#2f9e9e', 'flow_aligned_usm': '#2f9e9e'}


def read_summary(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append({k: (float(v) if k != 'method' else v) for k, v in r.items()})
    return {r['method']: r for r in rows}


def fig_qualitative(gt_dir, methods_dir, frame_idx, crops, out_png):
    gt = load_frames(gt_dir)[frame_idx]
    imgs = [('LR input (x4)', cv2.resize(
        cv2.resize(load_frames(os.path.join(methods_dir, 'bicubic'))[frame_idx],
                   None, fx=1 / 4, fy=1 / 4, interpolation=cv2.INTER_AREA),
        None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST))]
    for m in CORE:
        if os.path.isdir(os.path.join(methods_dir, m)):
            imgs.append((NICE[m], load_frames(os.path.join(methods_dir, m))[frame_idx]))
    imgs.append(('Ground truth', gt))

    n = len(imgs)
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(13.5, 2.75 * nrow))
    axes = axes.ravel()
    for ax, (title, img), i in zip(axes, imgs, range(n)):
        view = img
        ax.imshow(view)
        ax.set_title(title, fontsize=12, pad=6)
        ax.axis('off')
    for i in range(n, len(axes)):
        axes[i].axis('off')
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches='tight')
    plt.close(fig)
    return [t for t, _ in imgs]


def fig_zoom(gt_dir, methods_dir, frame_idx, crops, out_png, zoom=3):
    """Comparison strip with zoomed patches under each method."""
    gt = load_frames(gt_dir)[frame_idx]
    items = [('Bicubic', load_frames(os.path.join(methods_dir, 'bicubic'))[frame_idx])]
    for m in ['lanczos', 'edsr_lite', 'edsr_temporal', 'edsr_flow', 'flow_aligned_usm']:
        if os.path.isdir(os.path.join(methods_dir, m)):
            items.append((NICE[m], load_frames(os.path.join(methods_dir, m))[frame_idx]))
    items.append(('Ground truth', gt))

    n = len(items)
    rows = 1 + len(crops)
    fig, axes = plt.subplots(rows, n, figsize=(3.2 * n, 3.6 + 2.2 * len(crops)),
                             gridspec_kw={'height_ratios': [1] + [0.9] * len(crops)})
    for j, (title, img) in enumerate(items):
        cv = axes[0, j]
        cv.imshow(img)
        cv.set_title(title, fontsize=13)
        cv.axis('off')
        for (x, y, s) in crops:
            cv.add_patch(plt.Rectangle((x, y), s, s, fill=False, ec='#ff3860', lw=1.8))
        for r, (x, y, s) in enumerate(crops, start=1):
            patch = img[y:y + s, x:x + s]
            patch = cv2.resize(patch, (s * 2, s * 2), interpolation=cv2.INTER_NEAREST)
            axes[r, j].imshow(patch)
            axes[r, j].axis('off')
    fig.tight_layout(pad=0.4)
    fig.savefig(out_png, bbox_inches='tight')
    plt.close(fig)


def fig_metrics(summary, out_png, ncol=4):
    keys = [('psnr', 'PSNR (dB) ↑'), ('ssim', 'SSIM ↑'), ('lpips', 'LPIPS ↓'), ('t_lpips', 'tLPIPS ↓')]
    ms = [m for m in ORDER if m in summary]
    nrow = int(np.ceil(len(keys) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(15, 3.6) if ncol == 4 else (7.2, 5.6))
    axes = np.atleast_1d(axes).ravel()
    for ax, (k, label) in zip(axes, keys):
        vals = [summary[m][k] for m in ms]
        bars = ax.bar(range(len(ms)), vals, color=[COLORS[m] for m in ms], width=0.65)
        ax.set_xticks(range(len(ms)))
        ax.set_xticklabels([NICE[m] for m in ms], rotation=40, ha='right', fontsize=8)
        ax.set_title(label, fontsize=12)
        lo, hi = min(vals), max(vals)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f'{v:.2f}' if k == 'psnr' else f'{v:.3f}',
                    ha='center', va='bottom', fontsize=8.5)
        ax.set_ylim(lo * 0.9 if lo > 0 else lo - 1, hi * 1.08)
        ax.grid(alpha=0.2, axis='y')
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches='tight')
    plt.close(fig)


def _read_per_frame(curve_csv):
    data = {}
    with open(curve_csv) as f:
        for r in csv.DictReader(f):
            data.setdefault(r['method'], []).append((int(r['frame']), float(r['psnr'])))
    return data


def fig_psnr_curve(curve_csv, out_png):
    data = _read_per_frame(curve_csv)
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    for m in ORDER:
        if m not in data:
            continue
        ax.plot([d[0] for d in data[m]], [d[1] for d in data[m]],
                color=COLORS[m], lw=2, label=NICE[m])
    ax.set_xlabel('frame index')
    ax.set_ylabel('PSNR (dB)')
    ax.set_title('Per-frame PSNR: frame-wise vs. temporal fusion', fontsize=11)
    ax.legend(fontsize=8, ncol=2, loc='lower right')
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches='tight')
    plt.close(fig)


def fig_tconsistency(summary, out_png):
    ms = [m for m in ORDER if m in summary]
    x = np.arange(len(ms))
    tl = [summary[m]['t_lpips'] for m in ms]
    fl = [summary[m]['flicker'] for m in ms]
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    ax.bar(x - 0.2, tl, width=0.38, color='#4c6ef5', label='tLPIPS ↓')
    ax.bar(x + 0.2, fl, width=0.38, color='#f08c00', label='flow-warped L1 flicker ↓')
    ax.set_xticks(x)
    ax.set_xticklabels([NICE[m] for m in ms], rotation=38, ha='right', fontsize=8.5)
    ax.set_title('Temporal consistency (lower is better)', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2, axis='y')
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches='tight')
    plt.close(fig)


def fig_temporal(curve_csv, summary, out_png):
    data = {}
    with open(curve_csv) as f:
        for r in csv.DictReader(f):
            data.setdefault(r['method'], []).append((int(r['frame']), float(r['psnr']), float(r['ssim'])))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 3.8))
    for m in ORDER:
        if m not in data:
            continue
        xs = [d[0] for d in data[m]]
        ys = [d[1] for d in data[m]]
        ax1.plot(xs, ys, color=COLORS[m], lw=2, label=NICE[m])
    ax1.set_xlabel('frame index')
    ax1.set_ylabel('PSNR (dB)')
    ax1.set_title('Per-frame PSNR: frame-wise vs. temporal fusion')
    ax1.legend(fontsize=8.5, ncol=2)
    ax1.grid(alpha=0.25)

    ms = [m for m in ORDER if m in summary]
    x = np.arange(len(ms))
    tl = [summary[m]['t_lpips'] for m in ms]
    fl = [summary[m]['flicker'] for m in ms]
    ax2.bar(x - 0.2, tl, width=0.38, color='#4c6ef5', label='tLPIPS ↓')
    ax2.bar(x + 0.2, fl, width=0.38, color='#f08c00', label='flow-warped L1 flicker ↓')
    ax2.set_xticks(x)
    ax2.set_xticklabels([NICE[m] for m in ms], rotation=30, ha='right', fontsize=9)
    ax2.set_title('Temporal consistency')
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.2, axis='y')
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches='tight')
    plt.close(fig)


def _radial_profile(frame, n_bins=70):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    F = np.abs(np.fft.fftshift(np.fft.fft2(gray)))
    h, w = F.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt((yy - h / 2) ** 2 + (xx - w / 2) ** 2) / (min(h, w) / 2)
    bins = np.linspace(0, 1, n_bins)
    xs, ys = [], []
    for i in range(len(bins) - 1):
        mask = (r >= bins[i]) & (r < bins[i + 1])
        if mask.sum() < 8:
            continue
        xs.append(0.5 * (bins[i] + bins[i + 1]))
        ys.append(np.log10(F[mask].mean() + 1e-8))
    return np.array(xs), np.array(ys)


def fig_spectrum(gt_dir, methods_dir, frame_idx, out_png):
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    xs, ys = _radial_profile(load_frames(gt_dir)[frame_idx])
    ax.plot(xs, ys, color='#111', lw=3.2, ls='--', label='Ground truth', zorder=5)
    for m in ORDER:
        if not os.path.isdir(os.path.join(methods_dir, m)):
            continue
        xs, ys = _radial_profile(load_frames(os.path.join(methods_dir, m))[frame_idx])
        ax.plot(xs, ys, color=COLORS[m], lw=2, label=NICE[m])
    ax.set_xlabel('normalised radial frequency (low → high)')
    ax.set_ylabel('log10 |F|')
    ax.set_title('Where each method puts its high-frequency energy', fontsize=12)
    ax.set_xlim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.6, loc='lower left', frameon=True)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches='tight')
    plt.close(fig)


def fig_error(gt_dir, methods_dir, frame_idx, out_png):
    gt = load_frames(gt_dir)[frame_idx].astype(np.float32) / 255.0
    items = [('Bicubic', 'bicubic'), ('Lanczos', 'lanczos'), ('EDSR-lite', 'edsr_lite'),
             ('EDSR + aligned fusion', 'edsr_flow')]
    fig, axes = plt.subplots(1, len(items), figsize=(15, 3.2))
    for ax, (title, m) in zip(axes, items):
        if not os.path.isdir(os.path.join(methods_dir, m)):
            ax.axis('off'); ax.set_title(title); continue
        pred = load_frames(os.path.join(methods_dir, m))[frame_idx].astype(np.float32) / 255.0
        err = np.abs(pred - gt).mean(axis=2)
        im = ax.imshow(err, cmap='inferno', vmin=0, vmax=0.15)
        ax.set_title(f'{title}  (MAE {err.mean()*255:.1f}/255)', fontsize=11)
        ax.axis('off')
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01, label='|error|')
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches='tight')
    plt.close(fig)


def best_crops(frame, n=2, size=200):
    """Pick crop windows with the most texture, away from letterbox borders."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    energy = cv2.boxFilter(gx * gx + gy * gy, -1, (size, size))
    h, w = gray.shape
    valid = np.zeros_like(energy, dtype=bool)
    margin_y, margin_x = int(h * 0.10), int(w * 0.08)
    valid[margin_y:h - margin_y - size, margin_x:w - margin_x - size] = True
    # reject windows that are mostly black (letterbox / dark sky)
    mean_map = cv2.boxFilter(gray, -1, (size, size))
    valid &= mean_map > 25
    score = np.where(valid, energy, -1)
    boxes = []
    for _ in range(n):
        yi, xi = np.unravel_index(np.argmax(score), score.shape)
        boxes.append((int(xi), int(yi), size))
        score[max(0, yi - size):yi + 2 * size, max(0, xi - size):xi + 2 * size] = -1
    return boxes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clip', default='jellyfish')
    ap.add_argument('--frame', type=int, default=12)
    ap.add_argument('--methods_dir', default=None)
    ap.add_argument('--gt_dir', default=None)
    ap.add_argument('--out', default='results/figures')
    args = ap.parse_args()
    md = args.methods_dir or f'results/frames/{args.clip}'
    gd = args.gt_dir or f'data/clips/{args.clip}/HR'
    os.makedirs(args.out, exist_ok=True)

    # crop boxes placed on the most textured regions of the chosen frame
    crops = best_crops(load_frames(gd)[args.frame])

    fig_qualitative(gd, md, args.frame, crops, os.path.join(args.out, 'fig_qualitative_full.png'))
    fig_zoom(gd, md, args.frame, crops, os.path.join(args.out, 'fig_zoom_patches.png'))
    summary = read_summary(f'results/metrics/summary_{args.clip}.csv')
    fig_metrics(summary, os.path.join(args.out, 'fig_metrics.png'))
    fig_metrics(summary, os.path.join(args.out, 'fig_metrics_sq.png'), ncol=2)
    fig_temporal(f'results/metrics/per_frame_{args.clip}.csv', summary,
                 os.path.join(args.out, 'fig_temporal.png'))
    fig_psnr_curve(f'results/metrics/per_frame_{args.clip}.csv',
                   os.path.join(args.out, 'fig_psnr_curve.png'))
    fig_tconsistency(summary, os.path.join(args.out, 'fig_tconsistency.png'))
    fig_spectrum(gd, md, args.frame, os.path.join(args.out, 'fig_spectrum.png'))
    fig_error(gd, md, args.frame, os.path.join(args.out, 'fig_error_maps.png'))
    print('[done] figures ->', args.out)


if __name__ == '__main__':
    main()
