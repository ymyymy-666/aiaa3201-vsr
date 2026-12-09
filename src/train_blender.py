"""Train the Part-3 arbiter on the training clips only."""
import argparse
import os
import random
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.baselines.uncertainty import confidence_maps  # noqa: E402
from src.models.blender import Blender  # noqa: E402
from src.video_io import load_frames  # noqa: E402


def to01(img):
    return img.astype(np.float32) / 255.0


def sample(frames, patch, rng):
    """Return a patch (base, fused, gt, conf) from one random frame."""
    base, fused, gt, conf = frames
    h = min(base.shape[0], fused.shape[0], gt.shape[0], conf.shape[0])
    w = min(base.shape[1], fused.shape[1], gt.shape[1], conf.shape[1])
    py = int(rng.integers(0, h - patch + 1))
    px = int(rng.integers(0, w - patch + 1))
    out = []
    for img in (base, fused, gt):
        out.append(img[py:py + patch, px:px + patch].transpose(2, 0, 1))
    c = conf[py:py + patch, px:px + patch][None]
    return np.concatenate(out + [c], 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred_dirs', nargs='+', required=True,
                    help='dirs holding edsr_lite/ and edsr_flow/')
    ap.add_argument('--data_dirs', nargs='+', required=True,
                    help='dirs holding HR/ and LR_x4/, paired with --pred_dirs')
    ap.add_argument('--patch', type=int, default=96)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--iters', type=int, default=3000)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--out', default='checkpoints/blender.pth')
    args = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    data = []
    for pred, raw in zip(args.pred_dirs, args.data_dirs):
        base = [to01(f) for f in load_frames(os.path.join(pred, 'edsr_lite'))]
        fused = [to01(f) for f in load_frames(os.path.join(pred, 'edsr_flow'))]
        gt = [to01(f) for f in load_frames(os.path.join(raw, 'HR'))]
        lrs = load_frames(os.path.join(raw, 'LR_x4'))
        conf = confidence_maps(lrs, k=2)
        conf = [cv2.resize(c, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_LINEAR)
                for c, g in zip(conf, gt)]
        n = min(len(base), len(fused), len(gt), len(conf))
        data += list(zip(base[:n], fused[:n], gt[:n], conf[:n]))
    print(f'[data] {len(data)} frames')

    model = Blender().to(device)
    print(f'[model] Blender params {model.n_params()}')
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    crit = nn.L1Loss()
    rng = np.random.default_rng(0)

    for it in range(1, args.iters + 1):
        batch = [sample(data[rng.integers(len(data))], args.patch, rng) for _ in range(args.batch)]
        arr = torch.from_numpy(np.stack(batch)).float().to(device)
        base, fused, gt, conf = arr[:, :3], arr[:, 3:6], arr[:, 6:9], arr[:, 9:10]
        diff = (base - fused).abs().mean(1, keepdim=True)
        out, w = model(base, fused, conf, diff)
        loss = crit(out, gt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if it % 200 == 0 or it == 1:
            print(f'[iter {it:5d}] L1={loss.item():.4f} w_mean={w.mean().item():.3f}')

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({'state_dict': model.state_dict(), 'args': vars(args)}, args.out)
    print(f'[done] -> {args.out}')


if __name__ == '__main__':
    main()
