"""Run the Part-3 uncertainty-aware blender on a clip and evaluate variants."""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.baselines.uncertainty import (blend, blend_maps, confidence_maps,  # noqa: E402
                                      instability_maps)
from src.metrics import PerceptualMetrics, psnr, ssim  # noqa: E402
from src.video_io import load_frames, save_frames  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lr_dir', required=True)
    ap.add_argument('--base_dir', required=True, help='sharp single-frame predictions')
    ap.add_argument('--fused_dir', required=True, help='aligned multi-frame predictions')
    ap.add_argument('--gt_dir', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--mode', choices=['conf', 'inst'], default='inst')
    ap.add_argument('--k', type=int, default=2)
    ap.add_argument('--tau', type=float, nargs='+', default=[0.03])
    ap.add_argument('--conf_gate', type=float, default=0.0,
                    help='>0 multiplies the instability weight by conf**conf_gate')
    ap.add_argument('--gamma', type=float, nargs='+', default=[1.0], help='conf mode only')
    args = ap.parse_args()

    lrs = load_frames(args.lr_dir)
    base = load_frames(args.base_dir)
    fused = load_frames(args.fused_dir)
    gt = load_frames(args.gt_dir)
    n = min(len(lrs), len(base), len(fused), len(gt))
    lrs, base, fused, gt = lrs[:n], base[:n], fused[:n], gt[:n]
    conf = confidence_maps(lrs, k=args.k)

    pm = PerceptualMetrics('cuda')
    print(f'{"mode":5s} {"tau/g":>6s} {"PSNR":>7s} {"SSIM":>7s} {"LPIPS":>7s} '
          f'{"tLPIPS":>7s} {"flick":>7s}')
    if args.mode == 'conf':
        for g in args.gamma:
            out = blend(base, fused, conf, gamma=g)
            _report(out, gt, f'hybrid_conf_g{g:g}', args, pm)
    else:
        for tau in args.tau:
            inst = instability_maps(base, lrs, k=args.k, tau=tau)
            w = inst
            if args.conf_gate > 0:
                w = [wi * (ci ** args.conf_gate) for wi, ci in zip(inst, conf)]
            out = blend_maps(base, fused, w)
            _report(out, gt, f'hybrid_inst_t{tau:g}', args, pm)


def _report(out, gt, tag, args, pm):
    save_frames(out, os.path.join(args.out_dir, tag), ext='png')
    p = np.mean([psnr(a, b) for a, b in zip(out, gt)])
    s = np.mean([ssim(a, b) for a, b in zip(out, gt)])
    lp, tl, fl = pm.sequence(out, gt)
    print(f'{tag:20s} {p:7.2f} {s:7.4f} {lp:7.4f} {tl:7.4f} {fl:7.4f}')
    with open(os.path.join(args.out_dir, f'{tag}.csv'), 'w') as f:
        f.write('method,psnr,ssim,lpips,t_lpips,flicker\n')
        f.write(f'{tag},{p:.3f},{s:.4f},{lp:.4f},{tl:.4f},{fl:.4f}\n')


if __name__ == '__main__':
    main()
