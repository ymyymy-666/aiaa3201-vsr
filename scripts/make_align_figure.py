"""Alignment demo: show the crop where unaligned averaging and flow-aligned
fusion differ the most, so the effect of alignment is actually visible."""
import argparse
import os
import sys

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.video_io import load_frames  # noqa: E402

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clip', default='sintel_b')
    ap.add_argument('--frame', type=int, default=None)
    ap.add_argument('--crop', default=None, help='x,y,w,h — default: auto')
    ap.add_argument('--zoom', type=float, default=4.0)
    ap.add_argument('--out', default='results/figures/fig_align_demo.png')
    args = ap.parse_args()

    root = f'results/frames/{args.clip}'
    gts = load_frames(f'data/clips/{args.clip}/HR')
    bic = load_frames(os.path.join(root, 'bicubic'))
    ed = load_frames(os.path.join(root, 'edsr_lite'))
    ed_avg = load_frames(os.path.join(root, 'edsr_temporal'))
    ed_flow = load_frames(os.path.join(root, 'edsr_flow'))

    size = 96
    best = (-1, 0, 0, 0)
    for i in range(1, len(gts) - 1):
        d = np.abs(ed_avg[i].astype(np.float32) - ed_flow[i].astype(np.float32)).mean(axis=2)
        d = cv2.GaussianBlur(d, (0, 0), 3)
        m = cv2.boxFilter(d, -1, (size, size))
        h, w = d.shape
        m[:20] = -1; m[h - 20:] = -1; m[:, :20] = -1; m[:, w - 20:] = -1
        y, x = np.unravel_index(np.argmax(m), m.shape)
        if m[y, x] > best[0]:
            best = (float(m[y, x]), i, int(x), int(y))
    score, idx, x, y = best
    if args.frame is not None:
        idx = args.frame
    if args.crop:
        x, y = [int(v) for v in args.crop.split(',')[:2]]
    print(f'[align] frame {idx}, crop ({x},{y}) size {size}, disagreement {score:.2f}/255')

    x = max(4, min(x, gts[idx].shape[1] - size - 4))
    y = max(4, min(y, gts[idx].shape[0] - size - 4))
    panels = [
        ('EDSR-lite (frame-wise)', ed[idx]),
        ('+ 1-2-1 average\n(no alignment)', ed_avg[idx]),
        ('+ flow-aligned fusion', ed_flow[idx]),
        ('Ground truth', gts[idx]),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.5))
    for ax, (title, im) in zip(axes, panels):
        crop = im[y:y + size, x:x + size]
        big = cv2.resize(crop, None, fx=args.zoom, fy=args.zoom, interpolation=cv2.INTER_NEAREST)
        ax.imshow(cv2.cvtColor(big, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=11.5, pad=8)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor('#c8cede')
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, bbox_inches='tight', dpi=170)
    print(f'[done] {args.out}')


if __name__ == '__main__':
    main()
