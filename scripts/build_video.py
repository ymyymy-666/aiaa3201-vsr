"""Assemble the checkpoint video from rendered slides + per-slide narration.

Usage:
  python scripts/build_video.py --slides results/slides --audio results/audio \
        --out results/videos/AIAA3201_midterm_checkpoint.mp4
Each slide N uses <audio>/nar_<NN>.wav (missing audio -> fixed 12 s slot).
"""
import argparse
import os
import re
import subprocess
import tempfile
import wave

import imageio_ffmpeg

FF = imageio_ffmpeg.get_ffmpeg_exe()


def wav_duration(path):
    with wave.open(path, 'rb') as w:
        return w.getnframes() / float(w.getframerate())


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f'ffmpeg failed: {p.stderr[-3000:]}')
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--slides', default='results/slides')
    ap.add_argument('--audio', default='results/audio')
    ap.add_argument('--out', default='results/videos/AIAA3201_midterm_checkpoint.mp4')
    ap.add_argument('--fps', type=int, default=15)
    ap.add_argument('--pad', type=float, default=0.45, help='silence after each narration')
    ap.add_argument('--demo', default=None, help='optional movie inserted into one slide')
    ap.add_argument('--demo_slide', type=int, default=9)
    ap.add_argument('--demo_still', type=float, default=2.5)
    args = ap.parse_args()

    pngs = sorted(f for f in os.listdir(args.slides) if re.match(r'slide_\d+\.png$', f))
    if not pngs:
        raise SystemExit('no rendered slides found')

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    tmp = tempfile.mkdtemp(prefix='vsl_')
    segments = []
    total = 0.0
    for i, png in enumerate(pngs, start=1):
        wav = os.path.join(args.audio, f'nar_{i:02d}.wav')
        if os.path.exists(wav):
            dur = wav_duration(wav) + args.pad
        else:
            dur = 12.0
            wav = None
        seg = os.path.join(tmp, f'seg_{i:02d}.mp4')
        if wav and args.demo and i == args.demo_slide:
            still = min(args.demo_still, dur - 3.0)
            mov = max(3.0, dur - still)
            cmd = [FF, '-y', '-loop', '1', '-framerate', str(args.fps), '-t', f'{still:.2f}',
                   '-i', os.path.join(args.slides, png),
                   '-i', args.demo, '-i', wav,
                   '-filter_complex',
                   (f'[0:v]scale=1920:1080,fps={args.fps},setsar=1[v0];'
                    f'[1:v]scale=1920:1080,fps={args.fps},setsar=1,trim=duration={mov:.2f}[v1];'
                    f'[v0][v1]concat=n=2:v=1:a=0[v];'
                    f'[2:a]apad,atrim=0:{dur:.2f}[a]'),
                   '-map', '[v]', '-map', '[a]',
                   '-c:v', 'libx264', '-preset', 'medium', '-crf', '20',
                   '-pix_fmt', 'yuv420p', '-r', str(args.fps),
                   '-c:a', 'aac', '-b:a', '160k', '-ar', '44100', '-ac', '2',
                   '-t', f'{dur:.3f}', seg]
        elif wav:
            cmd = [FF, '-y', '-loop', '1', '-framerate', str(args.fps),
                   '-i', os.path.join(args.slides, png), '-i', wav,
                   '-c:v', 'libx264', '-preset', 'medium', '-crf', '20',
                   '-pix_fmt', 'yuv420p', '-r', str(args.fps),
                   '-vf', f'fade=t=in:st=0:d=0.35,scale=1920:1080',
                   '-c:a', 'aac', '-b:a', '160k', '-ar', '44100', '-ac', '2',
                   '-af', f'apad,atrim=0:{dur:.3f}',
                   '-t', f'{dur:.3f}', seg]
        else:
            cmd = [FF, '-y', '-loop', '1', '-framerate', str(args.fps),
                   '-i', os.path.join(args.slides, png), '-f', 'lavfi',
                   '-i', 'anullsrc=channel_layout=stereo:sample_rate=44100',
                   '-c:v', 'libx264', '-preset', 'medium', '-crf', '20',
                   '-pix_fmt', 'yuv420p', '-r', str(args.fps),
                   '-vf', f'fade=t=in:st=0:d=0.35,scale=1920:1080',
                   '-c:a', 'aac', '-b:a', '160k', '-shortest',
                   '-t', f'{dur:.3f}', seg]
        run(cmd)
        segments.append(seg)
        total += dur
        print(f'[seg {i:02d}] {png}  {dur:.2f}s')

    listfile = os.path.join(tmp, 'list.txt')
    with open(listfile, 'w', encoding='utf-8') as f:
        for s in segments:
            f.write("file '%s'\n" % s.replace('\\', '/'))

    run([FF, '-y', '-f', 'concat', '-safe', '0', '-i', listfile,
         '-c', 'copy', '-movflags', '+faststart', args.out])
    print(f'[done] {args.out}  total {total:.1f}s ({total/60:.2f} min)')
    if total > 300:
        print('[WARN] longer than the 5-minute limit')


if __name__ == '__main__':
    main()
