"""Train EDVR-lite on 5-frame sequences drawn from the training clips."""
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
from src.models.edvr import EDVRLite  # noqa: E402
from src.video_io import load_frames  # noqa: E402


def make_sequences(clips, n_frames, skip_range=None):
    """Return a list of (clip_index, centre_index) that have a full frame window."""
    seqs = []
    half = n_frames // 2
    for ci, frames in enumerate(clips):
        for t in range(half, len(frames) - half):
            if skip_range and skip_range[0] <= t < skip_range[1]:
                continue
            seqs.append((ci, t))
    return seqs


def sample_batch(clips, seqs, batch, patch, scale, rng, augment=True):
    xs, ys = [], []
    for _ in range(batch):
        ci, t = seqs[rng.integers(len(seqs))]
        clip = clips[ci]
        h, w = clip[0].shape[:2]
        py = int(rng.integers(0, (h - patch) // scale + 1)) * scale
        px = int(rng.integers(0, (w - patch) // scale + 1)) * scale
        hr = clip[t][py:py + patch, px:px + patch].astype(np.float32) / 255.0
        lrs = []
        for k in range(-2, 3):
            f = clip[t + k][py:py + patch, px:px + patch].astype(np.float32) / 255.0
            lrs.append(matlab_bicubic(f, scale)[: patch // scale, : patch // scale])
        x = np.stack(lrs)                                  # T,H,W,C
        y = hr
        if augment:
            if random.random() < 0.5:
                x, y = x[:, :, ::-1], y[:, ::-1]
            if random.random() < 0.5:
                x, y = x[:, :, :, ::-1], y[:, :, ::-1]
            k = random.randint(0, 3)
            if k:
                x, y = np.rot90(x, k, (1, 2)), np.rot90(y, k, (0, 1))
        xs.append(x.transpose(0, 3, 1, 2))
        ys.append(y.transpose(2, 0, 1))
    return np.stack(xs), np.stack(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train_clips', nargs='+', required=True)
    ap.add_argument('--monitor_clip', required=True)
    ap.add_argument('--monitor_range', type=int, nargs=2, default=[40, 48])
    ap.add_argument('--scale', type=int, default=4)
    ap.add_argument('--patch', type=int, default=64, help='LR patch size')
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--iters', type=int, default=8000)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--n_feat', type=int, default=64)
    ap.add_argument('--n_res', type=int, default=8)
    ap.add_argument('--n_frames', type=int, default=5)
    ap.add_argument('--out', default='checkpoints/edvr_lite_x4.pth')
    ap.add_argument('--log', default='results/metrics/train_log_edvr.csv')
    ap.add_argument('--smoke', type=int, default=0, help='run only N iterations to time it')
    args = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    clips = [load_frames(d) for d in args.train_clips]
    mon = load_frames(args.monitor_clip)[args.monitor_range[0]:args.monitor_range[1]]
    seqs = make_sequences(clips, args.n_frames)
    mon_seqs = [(0, t) for t in range(args.n_frames // 2,
                                     len(mon) - args.n_frames // 2)]
    print(f'[data] {sum(len(c) for c in clips)} frames, {len(seqs)} train windows, '
          f'{len(mon)} monitor frames')

    model = EDVRLite(scale=args.scale, n_feat=args.n_feat, n_res=args.n_res,
                     n_frames=args.n_frames).to(device)
    print(f'[model] EDVR-lite params: {model.n_params()/1e6:.2f}M on {device}')

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters, eta_min=args.lr / 50)
    crit = nn.L1Loss()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    os.makedirs(os.path.dirname(args.log), exist_ok=True)
    logf = open(args.log, 'w', newline='')
    writer = csv.writer(logf)
    writer.writerow(['iter', 'loss', 'monitor_psnr', 'lr', 'sec', 'mem_gb'])

    rng = np.random.default_rng(0)
    t0 = time.time()
    best = -1
    todo = args.smoke if args.smoke else args.iters
    for it in range(1, todo + 1):
        xb, yb = sample_batch(clips, seqs, args.batch, args.patch, args.scale, rng)
        xt = torch.from_numpy(xb).float().to(device)
        yt = torch.from_numpy(yb).float().to(device)
        out, _ = model(xt)
        loss = crit(out, yt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

        if it % 200 == 0 or it == 1 or it == todo:
            model.eval()
            ps = []
            with torch.no_grad():
                steps = max(1, len(mon_seqs) // 2)
                for i in range(0, len(mon_seqs), steps):
                    mx, my = sample_batch([mon], mon_seqs[i:i + steps], min(steps, 3),
                                          args.patch, args.scale, rng, augment=False)
                    pred, _ = model(torch.from_numpy(mx).float().to(device))
                    pred = pred.clamp(0, 1).cpu().numpy()
                    for a, b in zip(pred, my):
                        ps.append(10 * np.log10(1.0 / max(np.mean((a - b) ** 2), 1e-10)))
            mp = float(np.mean(ps))
            mem = torch.cuda.max_memory_allocated() / 1e9 if device == 'cuda' else 0
            print(f'[iter {it:5d}] loss={loss.item():.4f} monitor={mp:.2f}dB '
                  f'({time.time()-t0:.0f}s, {mem:.1f}GB)')
            writer.writerow([it, f'{loss.item():.4f}', f'{mp:.3f}',
                             f'{opt.param_groups[0]["lr"]:.2e}',
                             f'{time.time()-t0:.1f}', f'{mem:.2f}'])
            logf.flush()
            if mp > best and not args.smoke:
                best = mp
                torch.save({'state_dict': model.state_dict(), 'args': vars(args),
                            'monitor_psnr': best}, args.out)
            model.train()

    logf.close()
    print(f'[done] best monitor PSNR {best:.2f} dB -> {args.out}')


if __name__ == '__main__':
    main()
