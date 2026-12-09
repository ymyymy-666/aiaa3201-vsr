"""Low-memory REDS4 baseline preparation.

The external REDS4 report table needs only bicubic and EDSR-lite summary numbers;
EDSR+flow frames are retained for Part 3 pre/post fusion. The other classical
variants are intentionally not reconstructed or dumped, which keeps a 720p 100-frame
clip from retaining nine HR frame arrays in RAM.
"""
import argparse
import csv
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.baselines.flow_fusion import flow_aligned_fusion_hr  # noqa: E402
from src.baselines.interp import upsample_bicubic  # noqa: E402
from src.metrics import PerceptualMetrics, psnr, ssim  # noqa: E402
from src.models.edsr import EDSRLite  # noqa: E402
from src.video_io import load_frames, save_frames  # noqa: E402


def score(name, frames, gts, pm):
    ps = [psnr(f, g) for f, g in zip(frames, gts)]
    ss = [ssim(f, g) for f, g in zip(frames, gts)]
    lp, tl, fl = pm.sequence(frames, gts)
    print(f"{name:18s} PSNR={np.mean(ps):6.2f} SSIM={np.mean(ss):.4f} "
          f"LPIPS={lp:.4f} tLPIPS={tl:.4f} flicker={fl:.4f}", flush=True)
    return [name, np.mean(ps), np.mean(ss), lp, tl, fl]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lr_dir', required=True)
    ap.add_argument('--gt_dir', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--clip', required=True)
    ap.add_argument('--edsr_ckpt', required=True)
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    lrs = load_frames(args.lr_dir)
    gts = load_frames(args.gt_dir)
    n = min(len(lrs), len(gts))
    lrs, gts = lrs[:n], gts[:n]
    print(f'[{args.clip}] {n} frames, LR {lrs[0].shape}, GT {gts[0].shape}', flush=True)

    pm = PerceptualMetrics(device)
    rows = []

    bicubic = [upsample_bicubic(f, 4) for f in lrs]
    rows.append(score('bicubic', bicubic, gts, pm))
    del bicubic

    ck = torch.load(args.edsr_ckpt, map_location=device, weights_only=False)
    a = ck['args']
    model = EDSRLite(scale=a.get('scale', 4), n_feat=a.get('n_feat', 64),
                     n_resblocks=a.get('n_res', 8),
                     image_residual=a.get('image_residual', False)).to(device).eval()
    model.load_state_dict(ck['state_dict'])
    edsr = []
    with torch.no_grad():
        for f in lrs:
            x = torch.from_numpy(f.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(device)
            edsr.append((model(x).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255)
                        .round().astype(np.uint8))
    rows.append(score('edsr_lite', edsr, gts, pm))

    edsr_flow = flow_aligned_fusion_hr(edsr, k=2)
    del edsr
    os.makedirs(os.path.join(args.out_dir, 'edsr_flow'), exist_ok=True)
    save_frames(edsr_flow, os.path.join(args.out_dir, 'edsr_flow'), ext='png', quality=95)
    del edsr_flow

    os.makedirs(os.path.join(ROOT, 'results', 'metrics'), exist_ok=True)
    with open(os.path.join(ROOT, 'results', 'metrics', f'summary_{args.clip}.csv'), 'w',
              newline='') as f:
        w = csv.writer(f)
        w.writerow(['method', 'psnr', 'ssim', 'lpips', 't_lpips', 'flicker'])
        w.writerows(rows)
    print('[done]', flush=True)


if __name__ == '__main__':
    main()
