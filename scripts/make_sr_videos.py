"""Render the produced HR videos (per method) and a labelled comparison grid.

Outputs go to results/videos/:
  <clip>_<method>.mp4        one 4x output video per method
  <clip>_compare.mp4         side-by-side grid (LR-bicubic | EDSR | EDVR | ours | GT)
"""
import argparse
import os
import re
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np

FF = imageio_ffmpeg.get_ffmpeg_exe()


def encode(frames_dir, out_mp4, fps):
    files = sorted(f for f in os.listdir(frames_dir) if re.match(r'frame_\d{4}\.png$', f))
    if not files:
        raise SystemExit('no frames in ' + frames_dir)
    cmd = [FF, '-y', '-framerate', str(fps), '-i', os.path.join(frames_dir, 'frame_%04d.png'),
           '-c:v', 'libx264', '-preset', 'medium', '-crf', '18',
           '-pix_fmt', 'yuv420p', '-r', str(fps), out_mp4]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr[-2000:])
    return len(files)


def tile(frames_dirs, names, out_mp4, fps):
    lists = [sorted(f for f in os.listdir(d) if re.match(r'frame_\d{4}\.png$', f)) for d in frames_dirs]
    n = min(len(l) for l in lists)
    imgs0 = [cv2.imread(os.path.join(d, l[0])) for d, l in zip(frames_dirs, lists)]
    h, w = imgs0[0].shape[:2]
    scale = 1.0
    if w * len(names) > 2200:
        scale = 2200.0 / (w * len(names))
    tw, th = int(w * scale) // 2 * 2, int(h * scale) // 2 * 2
    tmp = os.path.join(os.path.dirname(out_mp4), '_tile_tmp')
    if os.path.isdir(tmp):
        for f in os.listdir(tmp):
            os.remove(os.path.join(tmp, f))
    os.makedirs(tmp, exist_ok=True)
    for i in range(n):
        row = []
        for d, l, nm in zip(frames_dirs, lists, names):
            img = cv2.imread(os.path.join(d, l[i]))
            img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
            cv2.rectangle(img, (0, 0), (tw - 1, 26), (20, 20, 20), -1)
            cv2.putText(img, nm, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (245, 245, 245), 1, cv2.LINE_AA)
            row.append(img)
        frame = np.hstack(row)
        cv2.imwrite(os.path.join(tmp, 'f_%04d.png' % i), frame)
    cmd = [FF, '-y', '-framerate', str(fps), '-i', os.path.join(tmp, 'f_%04d.png'),
           '-c:v', 'libx264', '-preset', 'medium', '-crf', '18',
           '-pix_fmt', 'yuv420p', out_mp4]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr[-2000:])
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='results/frames_png')
    ap.add_argument('--out', default='results/videos')
    ap.add_argument('--fps', type=int, default=15)
    ap.add_argument('--methods', nargs='+',
                    default=['bicubic', 'edsr_lite', 'edvr_lite', 'tecogan_lite', 'prefusion_t0.06'])
    ap.add_argument('--clips', nargs='+', default=['wild', 'sintel_b'])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    for clip in args.clips:
        present = [m for m in args.methods
                   if os.path.isdir(os.path.join(args.root, clip, m))]
        for m in present:
            out = os.path.join(args.out, '%s_%s.mp4' % (clip, m))
            nf = encode(os.path.join(args.root, clip, m), out, args.fps)
            print('%-34s %d frames' % (os.path.basename(out), nf))
        if present:
            dirs = [os.path.join(args.root, clip, m) for m in present]
            dirs.append(os.path.join('data/clips', clip, 'HR'))
            names = [m.replace('_', ' ').replace('prefusion t0.06', 'Ours (pre-fusion)')
                     for m in present] + ['Ground truth']
            out = os.path.join(args.out, '%s_compare.mp4' % clip)
            nf = tile(dirs, names, out, args.fps)
            print('%-34s %d frames' % (os.path.basename(out), nf))
    print('[done] -> %s' % args.out)


if __name__ == '__main__':
    main()
