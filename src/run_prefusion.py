"""Part 3 (variant B): fuse before super-resolution.

Post-fusion (Part 1 `edsr_flow`) averages HR estimates: it stabilises the video
but softens detail, because averaging happens after the network has committed
to high frequencies.  Pre-fusion instead averages the *inputs*: neighbouring
LR frames are warped onto frame t and combined, and a single SR pass then
reconstructs detail from a cleaner, less noisy LR frame.

Both variants are evaluated on the same protocol; the uncertainty map decides
per pixel which of the two to keep (see src/baselines/uncertainty.py).
"""
import argparse
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.baselines.uncertainty import blend_maps, confidence_maps  # noqa: E402
from src.baselines.flow_fusion import flow_aligned_fusion_hr  # noqa: E402
from src.metrics import PerceptualMetrics, psnr, ssim  # noqa: E402
from src.models.edsr import EDSRLite  # noqa: E402
from src.video_io import load_frames, save_frames  # noqa: E402


def _to01(img):
    return img.astype(np.float32) / 255.0


def fused_lr(lrs, k=2, tau=0.06, sigma=1.0):
    """Temporally fuse the LR frames themselves (flow estimated on the LR grid)."""
    n = len(lrs)
    out = []
    for t in range(n):
        ref = _to01(lrs[t])
        ref_gray = cv2.cvtColor(lrs[t], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        acc = ref.copy()
        wsum = np.ones(ref.shape[:2], np.float32)
        for d in list(range(-k, 0)) + list(range(1, k + 1)):
            j = t + d
            if j < 0 or j >= n:
                continue
            mov_gray = cv2.cvtColor(lrs[j], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
            flow = cv2.calcOpticalFlowFarneback(ref_gray, mov_gray, None, 0.5, 3, 15, 5, 7, 1.5, 0)
            h, w = ref.shape[:2]
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            warped = cv2.remap(_to01(lrs[j]), xx + flow[..., 0], yy + flow[..., 1],
                               interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            diff = np.abs(cv2.GaussianBlur(warped, (0, 0), sigma) -
                          cv2.GaussianBlur(ref, (0, 0), sigma)).mean(axis=2)
            wgt = np.exp(-diff / tau)[..., None]
            acc += warped * wgt
            wsum += wgt[..., 0]
        out.append(acc / wsum[..., None])
    return out


def sr(model, lr01_list, device):
    outs = []
    for f in lr01_list:
        x = torch.from_numpy(np.clip(f, 0, 1)).permute(2, 0, 1)[None].float().to(device)
        with torch.no_grad():
            y = model(x).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
        outs.append((y * 255).round().astype(np.uint8))
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lr_dir', required=True)
    ap.add_argument('--gt_dir', required=True)
    ap.add_argument('--post_dir', required=True, help='frames of HR post-fusion (edsr_flow)')
    ap.add_argument('--edsr_ckpt', default='checkpoints/edsr_lite_x4_res.pth')
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--k', type=int, default=2)
    ap.add_argument('--tau', type=float, nargs='+', default=[0.06])
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    lrs = load_frames(args.lr_dir)
    gt = load_frames(args.gt_dir)
    post = load_frames(args.post_dir)
    n = min(len(lrs), len(gt), len(post))
    lrs, gt, post = lrs[:n], gt[:n], post[:n]

    ck = torch.load(args.edsr_ckpt, map_location=device, weights_only=False)
    a = ck['args']
    model = EDSRLite(scale=a.get('scale', 4), n_feat=a.get('n_feat', 64),
                     n_resblocks=a.get('n_res', 12),
                     image_residual=a.get('image_residual', True)).to(device).eval()
    model.load_state_dict(ck['state_dict'])
    pm = PerceptualMetrics('cuda')
    skip_recheck = os.environ.get('SKIP_BASE_RECHECK') == '1'
    skip_pred_save = os.environ.get('SKIP_PRED_SAVE') == '1'
    base_frames = None
    if not skip_recheck:
        base_lr = _to01(np.stack(lrs))
        base_frames = sr(model, base_lr, device)

    def score_frames(tag, frames):
        if not skip_pred_save:
            save_frames(frames, os.path.join(args.out_dir, tag), ext='png')
        p = np.mean([psnr(x, y) for x, y in zip(frames, gt)])
        s = np.mean([ssim(x, y) for x, y in zip(frames, gt)])
        lp, tl, fk = pm.sequence(frames, gt)
        print(f'{tag:22s} PSNR={p:6.2f} SSIM={s:.4f} LPIPS={lp:.4f} '
              f'tLPIPS={tl:.4f} flicker={fk:.4f}')
        with open(os.path.join(args.out_dir, f'{tag}.csv'), 'w') as f:
            f.write('method,psnr,ssim,lpips,t_lpips,flicker\n')
            f.write(f'{tag},{p:.3f},{s:.4f},{lp:.4f},{tl:.4f},{fk:.4f}\n')

    for tau in args.tau:
        fl = fused_lr(lrs, k=args.k, tau=tau)
        pre = sr(model, fl, device)
        del fl
        score_frames(f'prefusion_t{tau:g}', pre)
        conf = confidence_maps(lrs, k=args.k)
        # pre-fusion is stable but its detail comes from a smoothed LR frame;
        # post-fusion keeps the frame-wise detail.  Weight pre-fusion where the
        # LR frame agreed strongly, post-fusion where it did not.
        hyb = blend_maps(pre, post, conf)
        del pre, conf
        score_frames(f'prepost_t{tau:g}', hyb)
        del hyb
        if base_frames is not None:
            score_frames('edsr_recheck', base_frames)


if __name__ == '__main__':
    main()
