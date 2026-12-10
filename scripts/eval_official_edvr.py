"""Evaluate the released pretrained EDVR checkpoint on Vid4 and REDS4.

This keeps our from-scratch EDVR-lite row separate from the official REDS-trained
EDVR checkpoint. Predictions are scored in memory; only metric CSVs are written.
Frames are read one window at a time so REDS4's 100-frame 720p clips do not
require holding the whole clip (and all HR frames) in RAM.
"""
import argparse
import csv
import os
import sys

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
DATA_ROOT = os.environ.get('BENCH_DATA_ROOT', os.path.join(ROOT, 'data', 'clips'))

from src.metrics import PerceptualMetrics, _flow, psnr, ssim, warp  # noqa: E402
from src.models.edvr_official import EDVROfficial  # noqa: E402

BENCH = {
    'vid4': ['calendar', 'city', 'foliage', 'walk'],
    'reds4': ['000', '011', '015', '020'],
    'redsval': [f'{i:03d}' for i in range(30)],
    'vimeo90k_proxy': [f'seq{i:03d}' for i in range(24)],
}
METHOD = 'edvr_official'
METRICS = ('psnr', 'ssim', 'lpips', 't_lpips', 'flicker')
CKPT = os.environ.get('OFFICIAL_EDVR_CKPT', os.path.join(ROOT, 'checkpoints',
                                                          'edvr_official_reds.pth'))
OFFICIAL_URL = ('https://download.openmmlab.com/mmediting/restorers/edvr/'
                'edvrm_wotsa_x4_8x4_600k_reds_20200522-0570e567.pth')


def _names(frame_dir):
    return sorted(n for n in os.listdir(frame_dir)
                  if n.lower().endswith(('.png', '.jpg', '.jpeg')))


def _read(frame_dir, name):
    bgr = cv2.imread(os.path.join(frame_dir, name))
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', choices=['all', *BENCH], default='all')
    args = ap.parse_args()
    selected = list(BENCH) if args.bench == 'all' else [args.bench]
    if not os.path.exists(CKPT):
        raise FileNotFoundError(
            f'Official EDVR checkpoint not found at {CKPT}. Download it from {OFFICIAL_URL} '
            'or set OFFICIAL_EDVR_CKPT to its local path; this external checkpoint is not '
            'shipped in the course submission bundle.')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, missing, unexpected = EDVROfficial.load_release(CKPT, map_location=device)
    model.eval().to(device)
    print(f'[official EDVR] missing={len(missing)} unexpected={len(unexpected)}', flush=True)
    pm = PerceptualMetrics(device)

    for bench in selected:
        clips = BENCH[bench]
        aggregated = {k: 0.0 for k in METRICS}
        for clip in clips:
            tag = f'{bench}_{clip}'
            lr_dir = os.path.join(DATA_ROOT, tag, 'LR_x4')
            gt_dir = os.path.join(DATA_ROOT, tag, 'HR')
            lr_names, gt_names = _names(lr_dir), _names(gt_dir)
            n = min(len(lr_names), len(gt_names))

            psnr_vals, ssim_vals, flicker_vals = [], [], []
            preds, gts, warped_preds = [], [], []
            prev_pred, prev_gt = None, None

            with torch.no_grad():
                for i in range(n):
                    idx = [min(max(i + d, 0), n - 1) for d in (-2, -1, 0, 1, 2)]
                    lr_window = [_read(lr_dir, lr_names[j]) for j in idx]
                    gt = _read(gt_dir, gt_names[i])

                    x = torch.from_numpy(np.stack(lr_window))
                    x = x.permute(0, 3, 1, 2).float().div(255.0)[None].to(device)
                    y = model(x)[0].permute(1, 2, 0).cpu().numpy()
                    pred = (y.clip(0, 1) * 255).round().astype(np.uint8)

                    psnr_vals.append(psnr(pred, gt))
                    ssim_vals.append(ssim(pred, gt))
                    preds.append(pred)
                    gts.append(gt)

                    if prev_pred is not None:
                        flow = _flow(cv2.cvtColor(prev_gt, cv2.COLOR_RGB2GRAY),
                                      cv2.cvtColor(gt, cv2.COLOR_RGB2GRAY))
                        warped = warp(prev_pred, flow)
                        warped_preds.append(warped)
                        flicker_vals.append(float(np.mean(
                            np.abs(pred.astype(np.float32) / 255.0 -
                                   warped.astype(np.float32) / 255.0))))

                    prev_pred, prev_gt = pred, gt
                    del lr_window, x, y, pred, gt

            lpips_vals = pm._lpips_batch(preds, gts)
            tlpips_vals = pm._lpips_batch(warped_preds, preds[1:]) if warped_preds else []
            row = {
                'psnr': float(np.mean(psnr_vals)),
                'ssim': float(np.mean(ssim_vals)),
                'lpips': float(np.mean(lpips_vals)),
                't_lpips': float(np.mean(tlpips_vals)) if tlpips_vals else 0.0,
                'flicker': float(np.mean(flicker_vals)) if flicker_vals else 0.0,
            }
            print(f'[{tag}] PSNR={row["psnr"]:.2f} SSIM={row["ssim"]:.4f} '
                  f'LPIPS={row["lpips"]:.4f} tLPIPS={row["t_lpips"]:.4f} '
                  f'flicker={row["flicker"]:.4f}', flush=True)

            os.makedirs(os.path.join(ROOT, 'results', 'metrics'), exist_ok=True)
            per = os.path.join(ROOT, 'results', 'metrics',
                               f'extra_official_edvr_{bench}_{clip}.csv')
            with open(per, 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['method', *METRICS])
                w.writerow([METHOD, *(f'{row[k]:.4f}' for k in METRICS)])
            for k in METRICS:
                aggregated[k] += row[k] / len(clips)

        agg = os.path.join(ROOT, 'results', 'metrics', f'extra_official_edvr_{bench}.csv')
        with open(agg, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['method', *METRICS])
            w.writerow([METHOD, *(f'{aggregated[k]:.4f}' for k in METRICS)])
        print(f'[done] {agg}', flush=True)


if __name__ == '__main__':
    main()
