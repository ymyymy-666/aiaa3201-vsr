"""Apply the learned Part-3 arbiter to a clip and report the full metric set."""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.baselines.uncertainty import confidence_maps  # noqa: E402
from src.metrics import PerceptualMetrics, psnr, ssim  # noqa: E402
from src.models.blender import Blender  # noqa: E402
from src.video_io import load_frames, save_frames  # noqa: E402


def to01(img):
    return img.astype(np.float32) / 255.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lr_dir', required=True)
    ap.add_argument('--base_dir', required=True)
    ap.add_argument('--fused_dir', required=True)
    ap.add_argument('--gt_dir', required=True)
    ap.add_argument('--ckpt', default='checkpoints/blender.pth')
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--tag', default='hybrid_learned')
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = Blender().to(device).eval()
    model.load_state_dict(ck['state_dict'])

    lrs = load_frames(args.lr_dir)
    base = load_frames(args.base_dir)
    fused = load_frames(args.fused_dir)
    gt = load_frames(args.gt_dir)
    n = min(len(lrs), len(base), len(fused), len(gt))
    conf = confidence_maps(lrs[:n], k=2)

    outs, weights = [], []
    for t in range(n):
        b = torch.from_numpy(to01(base[t])).permute(2, 0, 1)[None].to(device)
        f = torch.from_numpy(to01(fused[t])).permute(2, 0, 1)[None].to(device)
        c = torch.from_numpy(conf[t][None, None]).float().to(device)
        c = torch.nn.functional.interpolate(c, size=b.shape[-2:], mode='bilinear',
                                            align_corners=False)
        d = (b - f).abs().mean(1, keepdim=True)
        with torch.no_grad():
            out, w = model(b, f, c, d)
        outs.append((out.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8))
        weights.append(w[0, 0].cpu().numpy())

    save_frames(outs, os.path.join(args.out_dir, args.tag), ext='png')
    np.save(os.path.join(args.out_dir, f'{args.tag}_weights.npy'), np.stack(weights))

    pm = PerceptualMetrics('cuda')
    p = np.mean([psnr(a, b) for a, b in zip(outs, gt[:n])])
    s = np.mean([ssim(a, b) for a, b in zip(outs, gt[:n])])
    lp, tl, fl = pm.sequence(outs, gt[:n])
    print(f'{args.tag:20s} PSNR={p:6.2f} SSIM={s:.4f} LPIPS={lp:.4f} '
          f'tLPIPS={tl:.4f} flicker={fl:.4f} w_mean={np.mean(weights):.3f}')
    with open(os.path.join(args.out_dir, f'{args.tag}.csv'), 'w') as f:
        f.write('method,psnr,ssim,lpips,t_lpips,flicker\n')
        f.write(f'{args.tag},{p:.3f},{s:.4f},{lp:.4f},{tl:.4f},{fl:.4f}\n')


if __name__ == '__main__':
    main()
