"""Train TecoGAN-lite: recurrent generator + PatchGAN + ping-pong consistency."""
import argparse
import csv
import os
import random
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.degradation import matlab_bicubic  # noqa: E402
from src.models.tecogan import Discriminator, Generator, warp_hr  # noqa: E402
from src.video_io import load_frames  # noqa: E402


def farneback(cur_lr, src_lr):
    """Flow on the LR grid of `cur` pointing to `src` (so src can be warped onto cur)."""
    a = cv2.cvtColor(cur_lr, cv2.COLOR_RGB2GRAY)
    b = cv2.cvtColor(src_lr, cv2.COLOR_RGB2GRAY)
    return cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 5, 7, 1.5, 0)


def sample_sequence(clips, batch, t_len, patch, scale, rng, augment=True):
    """Return LR crops (B,T,3,h,w), HR target (B,3,H,W), and flows (B,T-1,2,h,w)."""
    lrs, hrs, flows = [], [], []
    for _ in range(batch):
        clip = clips[rng.integers(len(clips))]
        t = int(rng.integers(2, len(clip) - 2 - t_len))
        h, w = clip[t].shape[:2]
        py = int(rng.integers(0, (h - patch) // scale + 1)) * scale
        px = int(rng.integers(0, (w - patch) // scale + 1)) * scale
        seq_lr, seq_f = [], []
        for k in range(t_len):
            hr = clip[t + k][py:py + patch, px:px + patch].astype(np.float32) / 255.0
            lr = matlab_bicubic(hr, scale)[: patch // scale, : patch // scale]
            seq_lr.append(lr)
            if k:
                seq_f.append(farneback((seq_lr[k] * 255).astype(np.uint8),
                                       (seq_lr[k - 1] * 255).astype(np.uint8)))
        target = clip[t + t_len - 1][py:py + patch, px:px + patch].astype(np.float32) / 255.0
        lrs.append(np.stack(seq_lr).transpose(0, 3, 1, 2))
        flows.append(np.stack(seq_f).transpose(0, 3, 1, 2))
        hrs.append(target.transpose(2, 0, 1))
    return (np.stack(lrs), np.stack(hrs), np.stack(flows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train_clips', nargs='+', required=True)
    ap.add_argument('--scale', type=int, default=4)
    ap.add_argument('--patch', type=int, default=64)
    ap.add_argument('--batch', type=int, default=2)
    ap.add_argument('--t_len', type=int, default=3)
    ap.add_argument('--iters', type=int, default=6000)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--adv', type=float, default=0.01)
    ap.add_argument('--pp', type=float, default=0.02)
    ap.add_argument('--n_feat', type=int, default=16)
    ap.add_argument('--out', default='checkpoints/tecogan_lite_x4.pth')
    ap.add_argument('--log', default='results/metrics/train_log_tecogan.csv')
    ap.add_argument('--smoke', type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    clips = [load_frames(d) for d in args.train_clips]

    G = Generator(scale=args.scale, n_feat=args.n_feat).to(device)
    D = Discriminator().to(device)
    print(f'[model] G {G.n_params()/1e6:.2f}M  D {sum(p.numel() for p in D.parameters())/1e6:.2f}M')

    optG = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    optD = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(0.5, 0.999))
    schedG = torch.optim.lr_scheduler.CosineAnnealingLR(optG, T_max=args.iters, eta_min=args.lr / 50)
    bce = nn.BCEWithLogitsLoss()
    l1 = nn.L1Loss()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    os.makedirs(os.path.dirname(args.log), exist_ok=True)
    logf = open(args.log, 'w', newline='')
    writer = csv.writer(logf)
    writer.writerow(['iter', 'loss_g', 'loss_d', 'l1', 'adv', 'pp', 'sec'])

    rng = np.random.default_rng(0)
    t0 = time.time()
    todo = args.smoke if args.smoke else args.iters
    for it in range(1, todo + 1):
        lrs, hr_t, flows = sample_sequence(clips, args.batch, args.t_len, args.patch,
                                           args.scale, rng)
        lr = torch.from_numpy(lrs).float().to(device)      # B,T,3,h,w
        hr = torch.from_numpy(hr_t).float().to(device)
        fl = torch.from_numpy(flows).float().to(device)    # B,T-1,2,h,w

        # ---- generator: recurrent rollout over the sequence ----
        prev = torch.zeros_like(hr)
        outs = []
        for k in range(args.t_len):
            if k:
                prev = warp_hr(outs[-1], fl[:, k - 1], args.scale)
            outs.append(G(lr[:, k], prev))
        fake = outs[-1]

        # ---- discriminator ----
        real_logit = D(hr)
        fake_logit = D(fake.detach())
        loss_d = 0.5 * (bce(real_logit, torch.ones_like(real_logit)) +
                        bce(fake_logit, torch.zeros_like(fake_logit)))
        optD.zero_grad(set_to_none=True)
        loss_d.backward()
        optD.step()

        # ---- generator losses ----
        adv = bce(D(fake), torch.ones_like(D(fake)))
        rec = l1(fake, hr)
        pp = torch.zeros((), device=device)
        if args.t_len > 1:
            # ping-pong: warping the estimate of frame t forward must match frame t+1
            for k in range(args.t_len - 1):
                w = warp_hr(outs[k], fl[:, k], args.scale)
                pp = pp + l1(w, outs[k + 1])
            pp = pp / (args.t_len - 1)
        loss_g = rec + args.adv * adv + args.pp * pp
        optG.zero_grad(set_to_none=True)
        loss_g.backward()
        optG.step()
        schedG.step()

        if it % 100 == 0 or it == 1:
            print(f'[iter {it:5d}] G={loss_g.item():.4f} D={loss_d.item():.4f} '
                  f'l1={rec.item():.4f} adv={args.adv*adv.item():.4f} '
                  f'pp={args.pp*pp.item():.4f} ({time.time()-t0:.0f}s)')
            writer.writerow([it, f'{loss_g.item():.4f}', f'{loss_d.item():.4f}',
                             f'{rec.item():.4f}', f'{args.adv*adv.item():.4f}',
                             f'{args.pp*pp.item():.4f}', f'{time.time()-t0:.1f}'])
            logf.flush()
            if not args.smoke:
                torch.save({'state_dict': G.state_dict(),
                            'disc': D.state_dict(), 'args': vars(args)}, args.out)

    logf.close()
    print(f'[done] -> {args.out}')


if __name__ == '__main__':
    main()
