"""Build side-by-side comparison videos for the presentation."""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.video_io import load_frames, write_video  # noqa: E402

PANELS = [('GROUND TRUTH', None), ('BICUBIC', 'bicubic'),
          ('EDSR-LITE (ours)', 'edsr_lite'), ('EDSR + ALIGNED FUSION', 'edsr_flow')]


def label(img, text, color=(255, 255, 255)):
    out = img.copy()
    h = out.shape[0]
    scale = h / 900
    cv2.rectangle(out, (0, 0), (int(len(text) * 14 * scale + 24), int(34 * scale)),
                  (10, 10, 10), -1)
    cv2.putText(out, text, (int(10 * scale), int(24 * scale)), cv2.FONT_HERSHEY_SIMPLEX,
                0.55 * scale, color, max(1, int(1.4 * scale)), cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clip', default='jellyfish')
    ap.add_argument('--methods_dir', default=None)
    ap.add_argument('--gt_dir', default=None)
    ap.add_argument('--out', default='results/videos/comparison_full.mp4')
    ap.add_argument('--fps', type=float, default=10)
    ap.add_argument('--crop', type=int, nargs=3, default=None, help='x y size')
    ap.add_argument('--zoom', type=int, default=2)
    ap.add_argument('--loop', type=int, default=3, help='repeat the sequence N times')
    ap.add_argument('--label', default=None, help='optional caption prefix')
    args = ap.parse_args()
    md = args.methods_dir or f'results/frames/{args.clip}'
    gd = args.gt_dir or f'data/clips/{args.clip}/HR'

    gts = load_frames(gd)
    n = min(len(gts), min(len(load_frames(os.path.join(md, p[1]))) for p in PANELS if p[1]))
    gts = gts[:n]

    # letterbox-aware crop: never include the black bars in a zoom window
    if args.crop:
        x, y, s = args.crop
        gray = cv2.cvtColor(gts[0], cv2.COLOR_BGR2GRAY)
        rows = np.where(gray.mean(axis=1) > 12)[0]
        cols = np.where(gray.mean(axis=0) > 12)[0]
        top, bot = rows[0], rows[-1]
        left, right = cols[0], cols[-1]
        x = max(left, min(x, right - s + 1))
        y = max(top, min(y, bot - s + 1))
        print(f'[crop] content bbox x[{left},{right}] y[{top},{bot}] -> using ({x},{y},{s})')

    frames_out = []
    for i in range(n):
        gt = gts[i]
        if args.crop:
            gt = gt[y:y + s, x:x + s]
        tiles = [label(gt, PANELS[0][0])]
        for t, m in PANELS[1:]:
            img = load_frames(os.path.join(md, m))[i]
            if args.crop:
                img = img[y:y + s, x:x + s]
            tiles.append(label(img, t))
        th, tw = 540, 960
        tiles = [cv2.resize(t, (tw, th), interpolation=cv2.INTER_AREA if not args.crop
                            else cv2.INTER_NEAREST) for t in tiles]
        top = np.hstack(tiles[:2])
        bot = np.hstack(tiles[2:4])
        frames_out.append(np.vstack([top, bot]))

    frames_out = frames_out * max(1, args.loop)

    write_video(frames_out, args.out, fps=args.fps)
    print(f'[done] {args.out} ({len(frames_out)} frames)')


if __name__ == '__main__':
    main()
