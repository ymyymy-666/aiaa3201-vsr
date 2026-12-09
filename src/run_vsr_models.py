"""Run a multi-frame model (EDVR-lite / TecoGAN-lite) over a clip and dump frames."""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.edvr import EDVRLite  # noqa: E402
from src.models.tecogan import Generator, warp_hr  # noqa: E402
from src.video_io import load_frames, save_frames  # noqa: E402


def load_edvr(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    a = ck['args']
    m = EDVRLite(scale=a.get('scale', 4), n_feat=a.get('n_feat', 64), n_res=a.get('n_res', 8),
                 n_frames=a.get('n_frames', 5)).to(device).eval()
    m.load_state_dict(ck['state_dict'])
    return m


def load_tecogan(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    a = ck['args']
    m = Generator(scale=a.get('scale', 4), n_feat=a.get('n_feat', 16)).to(device).eval()
    m.load_state_dict(ck['state_dict'])
    return m


def run_edvr(model, lrs, scale, device):
    n = len(lrs)
    half = model.n_frames // 2
    outs = []
    for t in range(n):
        idx = [min(max(t + d, 0), n - 1) for d in range(-half, half + 1)]
        x = np.stack([lrs[i] for i in idx]).astype(np.float32) / 255.0
        xt = torch.from_numpy(x).permute(0, 3, 1, 2)[None].to(device)
        with torch.no_grad():
            out, _ = model(xt)
        outs.append((out.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8))
    return outs


def run_tecogan(model, lrs, scale, device):
    outs = []
    prev = None
    for t, f in enumerate(lrs):
        if prev is not None:
            cur_gray = cv2.cvtColor(lrs[t], cv2.COLOR_RGB2GRAY)
            prev_gray = cv2.cvtColor(lrs[t - 1], cv2.COLOR_RGB2GRAY)
            flow = cv2.calcOpticalFlowFarneback(cur_gray, prev_gray, None, 0.5, 3, 15, 5, 7, 1.5, 0)
            ft = torch.from_numpy(flow).permute(2, 0, 1)[None].float().to(device)
            prev = warp_hr(prev, ft, scale)
        x = torch.from_numpy(f.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(device)
        with torch.no_grad():
            out = model(x, prev if prev is not None else torch.zeros_like(
                torch.nn.functional.interpolate(x, scale_factor=scale, mode='bicubic',
                                                align_corners=False)))
        prev = out.clamp(0, 1)
        outs.append((prev[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8))
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['edvr', 'tecogan'], required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--lr_dir', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--scale', type=int, default=4)
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    lrs = load_frames(args.lr_dir)
    print(f'[{args.model}] {len(lrs)} frames, LR {lrs[0].shape}')
    model = load_edvr(args.ckpt, device) if args.model == 'edvr' else load_tecogan(args.ckpt, device)
    t0 = time.time()
    outs = (run_edvr(model, lrs, args.scale, device) if args.model == 'edvr'
            else run_tecogan(model, lrs, args.scale, device))
    dt = time.time() - t0
    save_frames(outs, args.out_dir, ext='png')
    print(f'[done] {len(outs)} frames -> {args.out_dir} ({dt/len(outs)*1000:.0f} ms/frame)')


if __name__ == '__main__':
    main()
