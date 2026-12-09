"""Compute the full metric set for arbitrary prediction folders against GT."""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.metrics import PerceptualMetrics, psnr, ssim  # noqa: E402
from src.video_io import load_frames  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gt_dir', required=True)
    ap.add_argument('--pred', nargs='+', required=True, help='name=dir pairs')
    ap.add_argument('--tag', required=True)
    ap.add_argument('--scale', type=int, default=4)
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    gts = load_frames(args.gt_dir)
    pm = PerceptualMetrics('cuda')
    rows = []
    for spec in args.pred:
        name, d = spec.split('=', 1)
        preds = load_frames(d)
        n = min(len(preds), len(gts))
        preds, gt = preds[:n], gts[:n]
        p = [psnr(a, b) for a, b in zip(preds, gt)]
        s = [ssim(a, b) for a, b in zip(preds, gt)]
        lp, tl, fl = pm.sequence(preds, gt)
        rows.append([name, np.mean(p), np.mean(s), lp, tl, fl])
        print(f'{name:22s} PSNR={np.mean(p):6.2f} SSIM={np.mean(s):.4f} '
              f'LPIPS={lp:.4f} tLPIPS={tl:.4f} flicker={fl:.4f}')

    out = args.out or os.path.join('results', 'metrics', f'extra_{args.tag}.csv')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['method', 'psnr', 'ssim', 'lpips', 't_lpips', 'flicker'])
        w.writerows([[r[0], f'{r[1]:.3f}', f'{r[2]:.4f}', f'{r[3]:.4f}', f'{r[4]:.4f}', f'{r[5]:.4f}']
                     for r in rows])
    print(f'[done] -> {out}')


if __name__ == '__main__':
    main()
