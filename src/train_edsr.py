"""Train the compact EDSR baseline on LR/HR patch pairs.

Self-supervised protocol: HR frames are taken from the training clip, LR
patches are produced on the fly with the MATLAB bicubic kernel (x4). The
model therefore only ever sees the degradation it is evaluated on.
"""
import argparse
import csv
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.degradation import matlab_bicubic  # noqa: E402
from src.models.edsr import EDSRLite  # noqa: E402
from src.video_io import load_frames  # noqa: E402


def build_pairs(frames, n_patches, patch, scale, rng):
    xs, ys = [], []
    n = 0
    tries = 0
    while n < n_patches and tries < n_patches * 20:
        tries += 1
        f = frames[rng.integers(len(frames))]
        h, w = f.shape[:2]
        # sample on a grid aligned to the scale factor, otherwise the phase of the
        # bicubic down-sampling grid differs from the one used at evaluation time
        py = int(rng.integers(0, (h - patch) // scale + 1)) * scale
        px = int(rng.integers(0, (w - patch) // scale + 1)) * scale
        hr = f[py:py + patch, px:px + patch].astype(np.float32) / 255.0
        lr = matlab_bicubic(hr, scale)[: patch // scale, : patch // scale]
        xs.append(lr.transpose(2, 0, 1))
        ys.append(hr.transpose(2, 0, 1))
        n += 1
    return np.stack(xs), np.stack(ys)


def augment(x, y):
    if random.random() < 0.5:
        x, y = x[:, ::-1], y[:, ::-1]
    if random.random() < 0.5:
        x, y = x[:, :, ::-1], y[:, :, ::-1]
    k = random.randint(0, 3)
    if k:
        x, y = np.rot90(x, k, (1, 2)), np.rot90(y, k, (1, 2))
    return x, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train_frames', required=True)
    ap.add_argument('--val_frames', required=True)
    ap.add_argument('--scale', type=int, default=4)
    ap.add_argument('--patch', type=int, default=192)
    ap.add_argument('--n_patches', type=int, default=3000)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--iters', type=int, default=3000)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--n_feat', type=int, default=64)
    ap.add_argument('--n_res', type=int, default=8)
    ap.add_argument('--out', default='checkpoints/edsr_lite_x4.pth')
    ap.add_argument('--image_residual', action='store_true',
                    help='predict a residual on top of bicubic upsampling')
    ap.add_argument('--log', default='results/metrics/train_log.csv')
    args = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print('[data] loading frames ...')
    tr_frames = load_frames(args.train_frames)
    va_frames = load_frames(args.val_frames)
    rng = np.random.default_rng(0)
    xs, ys = build_pairs(tr_frames, args.n_patches, args.patch, args.scale, rng)
    vx, vy = build_pairs(va_frames, 60, args.patch, args.scale, rng)
    print(f'[data] train pairs {xs.shape}, val pairs {vx.shape}')

    model = EDSRLite(scale=args.scale, n_feat=args.n_feat, n_resblocks=args.n_res,
                     image_residual=args.image_residual).to(device)
    print(f'[model] EDSR-lite params: {model.n_params()/1e6:.2f}M, device={device}')

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters, eta_min=args.lr / 20)
    crit = nn.L1Loss()
    os.makedirs(os.path.dirname(args.log), exist_ok=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    logf = open(args.log, 'w', newline='')
    writer = csv.writer(logf)
    writer.writerow(['iter', 'loss', 'val_psnr', 'lr', 'sec'])

    t0 = time.time()
    best = -1
    for it in range(1, args.iters + 1):
        idx = rng.integers(0, len(xs), args.batch)
        pairs = [augment(xs[i], ys[i]) for i in idx]
        xb = np.stack([p[0] for p in pairs])
        yb = np.stack([p[1] for p in pairs])
        xt = torch.from_numpy(xb).float().to(device)
        yt = torch.from_numpy(yb).float().to(device)
        out = model(xt)
        loss = crit(out, yt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

        if it % 300 == 0 or it == 1:
            model.eval()
            with torch.no_grad():
                ps = []
                for i in range(0, len(vx), 8):
                    xt = torch.from_numpy(vx[i:i + 8]).float().to(device)
                    pr = model(xt).clamp(0, 1).cpu().numpy()
                    gt = vy[i:i + 8]
                    for a, b in zip(pr, gt):
                        mse = np.mean((a - b) ** 2)
                        ps.append(10 * np.log10(1.0 / max(mse, 1e-10)))
            vp = float(np.mean(ps))
            print(f'[iter {it:5d}] loss={loss.item():.4f} val_PSNR={vp:.2f}dB '
                  f'({time.time()-t0:.0f}s)')
            writer.writerow([it, f'{loss.item():.4f}', f'{vp:.3f}',
                             f'{opt.param_groups[0]["lr"]:.2e}', f'{time.time()-t0:.1f}'])
            logf.flush()
            if vp > best:
                best = vp
                torch.save({'state_dict': model.state_dict(), 'args': vars(args), 'val_psnr': best},
                           args.out)
            model.train()

    logf.close()
    print(f'[done] best val PSNR {best:.2f} dB -> {args.out}')


if __name__ == '__main__':
    main()
