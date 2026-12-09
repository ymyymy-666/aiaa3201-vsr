"""Run all Part-1 baselines on a clip and dump frames + metrics."""
import argparse
import csv
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.baselines.flow_fusion import flow_aligned_fusion, flow_aligned_fusion_hr  # noqa: E402
from src.baselines.interp import (upsample_bicubic, upsample_lanczos,  # noqa: E402
                                  temporal_average, unsharp_mask)
from src.metrics import PerceptualMetrics, psnr, ssim  # noqa: E402
from src.models.edsr import EDSRLite  # noqa: E402
from src.video_io import load_frames, save_frames  # noqa: E402


def load_edsr(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    a = ck['args']
    m = EDSRLite(scale=a.get('scale', 4), n_feat=a.get('n_feat', 64),
                 n_resblocks=a.get('n_res', 8),
                 image_residual=a.get('image_residual', False)).to(device).eval()
    m.load_state_dict(ck['state_dict'])
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lr_dir', required=True)
    ap.add_argument('--gt_dir', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--edsr_ckpt', default='checkpoints/edsr_lite_x4.pth')
    ap.add_argument('--clip', default='clip')
    ap.add_argument('--scale', type=int, default=4)
    ap.add_argument('--skip_perceptual', action='store_true')
    ap.add_argument('--ext', default='jpg', help='frame dump format (jpg is lossy)')
    ap.add_argument('--save_methods', default=None,
                    help='comma-separated subset of methods to dump to frames; '
                         'metrics are still computed for every method')
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    lrs = load_frames(args.lr_dir)
    gts = load_frames(args.gt_dir)
    n = min(len(lrs), len(gts))
    lrs, gts = lrs[:n], gts[:n]
    print(f'[{args.clip}] {n} frames, LR {lrs[0].shape}, GT {gts[0].shape}')

    methods = {}
    t = time.time()
    methods['bicubic'] = [upsample_bicubic(f, args.scale) for f in lrs]

    t_lan = time.time()
    methods['lanczos'] = [upsample_lanczos(f, args.scale) for f in lrs]
    lan_sec = time.time() - t_lan
    bic_sec = t_lan - t

    t_edsr = time.time()
    if os.path.exists(args.edsr_ckpt):
        model = load_edsr(args.edsr_ckpt, device)
        outs = []
        with torch.no_grad():
            for f in lrs:
                x = torch.from_numpy(f.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(device)
                outs.append((model(x).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8))
        methods['edsr_lite'] = outs
        edsr_sec = time.time() - t_edsr
        print(f'[edsr] {n} frames in {edsr_sec:.1f}s ({edsr_sec/n*1000:.0f} ms/frame)')
    else:
        print('[warn] no EDSR checkpoint, skipping')
        edsr_sec = float('nan')

    t_tmp = time.time()
    avg = temporal_average(methods['bicubic'], (1, 2, 1))
    methods['temporal_avg'] = avg
    methods['temporal_avg_usm'] = [unsharp_mask(f, radius=1.2, amount=0.55) for f in avg]
    tmp_sec = time.time() - t_tmp

    t_flow = time.time()
    aligned = flow_aligned_fusion(lrs, args.scale, k=2)
    methods['flow_aligned'] = aligned
    methods['flow_aligned_usm'] = [unsharp_mask(f, radius=1.2, amount=0.55) for f in aligned]
    flow_sec = time.time() - t_flow
    print(f'[flow] aligned fusion in {flow_sec:.1f}s ({flow_sec/n*1000:.0f} ms/frame)')

    # ---- temporal fusion applied to the CNN output (the useful combination) ----
    if 'edsr_lite' in methods:
        t_edsr_tmp = time.time()
        methods['edsr_temporal'] = temporal_average(methods['edsr_lite'], (1, 2, 1))
        edsr_tmp_sec = time.time() - t_edsr_tmp

        t_edsr_flow = time.time()
        methods['edsr_flow'] = flow_aligned_fusion_hr(methods['edsr_lite'], k=2)
        edsr_flow_sec = time.time() - t_edsr_flow
        print(f'[edsr+flow] {edsr_flow_sec:.1f}s ({edsr_flow_sec/n*1000:.0f} ms/frame)')

    save_set = None if args.save_methods is None else set(args.save_methods.split(','))
    for name, frames in methods.items():
        if save_set is not None and name not in save_set:
            continue
        save_frames(frames, os.path.join(args.out_dir, name), ext=args.ext, quality=95)

    # ---- metrics ----
    rows = []
    curve_rows = []
    pm = None if args.skip_perceptual else PerceptualMetrics(device)
    for name, frames in methods.items():
        ps = [psnr(f, g) for f, g in zip(frames, gts)]
        ss = [ssim(f, g) for f, g in zip(frames, gts)]
        if pm is not None:
            lp, tl, fl = pm.sequence(frames, gts)
        else:
            lp = tl = fl = float('nan')
        rows.append([name, np.mean(ps), np.mean(ss), lp, tl, fl])
        for i, (p, s) in enumerate(zip(ps, ss)):
            curve_rows.append([name, i, p, s])
        print(f'{name:18s} PSNR={np.mean(ps):6.2f} SSIM={np.mean(ss):.4f} '
              f'LPIPS={lp:.4f} tLPIPS={tl:.4f} flicker={fl:.4f}')

    os.makedirs(os.path.join('results', 'metrics'), exist_ok=True)
    tag = args.clip
    with open(os.path.join('results', 'metrics', f'summary_{tag}.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['method', 'psnr', 'ssim', 'lpips', 't_lpips', 'flicker'])
        w.writerows(rows)
    with open(os.path.join('results', 'metrics', f'per_frame_{tag}.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['method', 'frame', 'psnr', 'ssim'])
        w.writerows(curve_rows)
    with open(os.path.join('results', 'metrics', f'runtime_{tag}.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['method', 'ms_per_frame'])
        w.writerow(['bicubic', f'{bic_sec/n*1000:.1f}'])
        w.writerow(['lanczos', f'{lan_sec/n*1000:.1f}'])
        if not np.isnan(edsr_sec):
            w.writerow(['edsr_lite', f'{edsr_sec/n*1000:.1f}'])
        w.writerow(['temporal_avg', f'{tmp_sec/n*1000:.1f}'])
        w.writerow(['flow_aligned', f'{flow_sec/n*1000:.1f}'])
        if 'edsr_flow' in methods:
            w.writerow(['edsr_temporal', f'{edsr_tmp_sec/n*1000:.1f}'])
            w.writerow(['edsr_flow', f'{edsr_flow_sec/n*1000:.1f}'])
    print('[done]')


if __name__ == '__main__':
    main()
