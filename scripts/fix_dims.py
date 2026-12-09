"""Crop HR frames to dimensions divisible by the scale factor, then regenerate LR.

A test clip whose width is not a multiple of 4 produces an LR frame of width w//4,
so 4x upsampling gives 4*(w//4) != w. Cropping 2 px makes GT and SR grids identical,
which is what every metric assumes.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.degradation import matlab_bicubic  # noqa: E402
from src.video_io import load_frames, save_frames  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clip_dir', required=True)
    ap.add_argument('--scale', type=int, default=4)
    args = ap.parse_args()

    hr_dir = os.path.join(args.clip_dir, 'HR')
    lr_dir = os.path.join(args.clip_dir, f'LR_x{args.scale}')
    frames = load_frames(hr_dir)
    h, w = frames[0].shape[:2]
    nh, nw = (h // args.scale) * args.scale, (w // args.scale) * args.scale
    if (nh, nw) != (h, w):
        top, left = (h - nh) // 2, (w - nw) // 2
        frames = [f[top:top + nh, left:left + nw] for f in frames]
        save_frames(frames, hr_dir, ext='png')
        print(f'[crop] {h}x{w} -> {nh}x{nw} ({len(frames)} frames)')

    lrs = []
    for f in frames:
        lr = matlab_bicubic(f.astype(np.float32) / 255.0, args.scale)
        lrs.append((np.clip(lr, 0, 1) * 255).round().astype(np.uint8))
    save_frames(lrs, lr_dir, ext='png')
    print(f'[lr] {len(lrs)} frames -> {lr_dir}, LR {lrs[0].shape}')


if __name__ == '__main__':
    main()
