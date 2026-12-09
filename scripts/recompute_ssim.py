"""Recompute the SSIM column of the summary CSV with the Gaussian SSIM."""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.metrics import ssim  # noqa: E402
from src.video_io import load_frames  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

for clip in ['sintel_b', 'wild']:
    gt = load_frames(os.path.join(ROOT, 'data', 'clips', clip, 'HR'))
    path = os.path.join(ROOT, 'results', 'metrics', f'summary_{clip}.csv')
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        preds = load_frames(os.path.join(ROOT, 'results', 'frames', clip, r['method']))
        r['ssim'] = f'{np.mean([ssim(p, g) for p, g in zip(preds, gt)]):.6f}'
        print(f'[{clip}] {r["method"]:18s} PSNR={float(r["psnr"]):6.2f} SSIM={float(r["ssim"]):.4f} '
              f'LPIPS={float(r["lpips"]):.4f} tLPIPS={float(r["t_lpips"]):.4f}')
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
print('[done]')
