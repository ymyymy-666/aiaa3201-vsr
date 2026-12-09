"""Extract HR frame folders and generate x4 bicubic LR counterparts."""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.degradation import matlab_bicubic  # noqa: E402
from src.video_io import read_video, save_frames, load_frames  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', default='')
    ap.add_argument('--name', required=True)
    ap.add_argument('--out_root', default='data/clips')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--frames', type=int, default=60)
    ap.add_argument('--scale', type=int, default=4)
    ap.add_argument('--width', type=int, default=1920)
    ap.add_argument('--height', type=int, default=1080)
    ap.add_argument('--skip_hr', action='store_true', help='reuse existing HR frames')
    args = ap.parse_args()

    hr_dir = os.path.join(args.out_root, args.name, 'HR')
    lr_dir = os.path.join(args.out_root, args.name, f'LR_x{args.scale}')
    if args.skip_hr:
        frames = load_frames(hr_dir)[:args.frames]
        print(f'[reuse] {len(frames)} HR frames from {hr_dir}')
    else:
        frames = read_video(args.video, args.start, args.frames, (args.width, args.height))
        print(f'[read] {len(frames)} frames @ {frames[0].shape}')
        save_frames(frames, hr_dir)

    os.makedirs(lr_dir, exist_ok=True)
    import cv2
    for i, f in enumerate(frames):
        lr = matlab_bicubic(f.astype(np.float32) / 255.0, args.scale)
        lr_u8 = (np.clip(lr, 0, 1) * 255).round().astype(np.uint8)
        cv2.imwrite(os.path.join(lr_dir, f'frame_{i:04d}.png'),
                    cv2.cvtColor(lr_u8, cv2.COLOR_RGB2BGR))
    print(f'[write] HR -> {hr_dir}\n[write] LR -> {lr_dir}')


if __name__ == '__main__':
    main()
