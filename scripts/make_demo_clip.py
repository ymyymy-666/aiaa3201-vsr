"""Build the 1920x1080 four-panel motion demo used inside the checkpoint video."""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.video_io import load_frames, write_video  # noqa: E402

METHODS = [('GROUND TRUTH', None), ('BICUBIC', 'bicubic'),
           ('EDSR-LITE (ours)', 'edsr_lite'), ('EDSR + ALIGNED FUSION', 'edsr_flow')]
TILE = (960, 540)


def content_box(img, thr=12):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    rows = np.where(g.mean(axis=1) > thr)[0]
    cols = np.where(g.mean(axis=0) > thr)[0]
    return int(cols[0]), int(cols[-1]), int(rows[0]), int(rows[-1])


def label(img, text):
    out = img.copy()
    h = out.shape[0]
    s = h / 540.0
    w = int(len(text) * 9 * s + 18)
    cv2.rectangle(out, (0, 0), (w, int(28 * s)), (12, 12, 12), -1)
    cv2.putText(out, text, (int(10 * s), int(20 * s)), cv2.FONT_HERSHEY_SIMPLEX,
                0.5 * s, (255, 255, 255), max(1, int(1.2 * s)), cv2.LINE_AA)
    return out


def main():
    clip = sys.argv[1] if len(sys.argv) > 1 else 'sintel_b'
    out = sys.argv[2] if len(sys.argv) > 2 else 'results/videos/demo_align_sintel.mp4'
    csec = int(sys.argv[3]) if len(sys.argv) > 3 else 320   # crop side (source px)
    frames = int(sys.argv[4]) if len(sys.argv) > 4 else 200  # output frame count
    fps = 10

    md = f'results/frames/{clip}'
    gts = load_frames(f'data/clips/{clip}/HR')
    srcs = {name: (gts if m is None else load_frames(os.path.join(md, m)))
            for name, m in METHODS}
    n = min(min(len(v) for v in srcs.values()), len(gts))

    x0, x1, y0, y1 = content_box(gts[0])
    side = min(csec, (x1 - x0 + 1) * 9 // 16, y1 - y0 + 1)
    h = side
    w = int(round(side * 16 / 9))
    # centre the window on the middle of the content area
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    x = max(x0, min(cx - w // 2, x1 - w + 1))
    y = max(y0, min(cy - h // 2, y1 - h + 1))
    print(f'[demo] {clip}: content x[{x0},{x1}] y[{y0},{y1}] crop ({x},{y},{w},{h})')

    tiles = []
    for name, _ in METHODS:
        seq = srcs[name]
        for i in range(n):
            crop = seq[i][y:y + h, x:x + w]
            t = label(cv2.resize(crop, TILE, interpolation=cv2.INTER_NEAREST), name)
            assert t.shape == (540, 960, 3), t.shape
            tiles.append(t)

    grid = []
    for i in range(n):
        p = [tiles[k * n + i] for k in range(4)]
        assert all(q.shape == (540, 960, 3) for q in p)
        grid.append(np.vstack([np.hstack(p[:2]), np.hstack(p[2:4])]))
    assert grid[0].shape == (1080, 1920, 3), grid[0].shape

    if len(grid) < frames:
        grid = (grid * (frames // len(grid) + 1))[:frames]

    write_video(grid, out, fps=fps)
    print(f'[done] {out}  {len(grid)} frames @ {fps} fps = {len(grid)/fps:.1f}s')


if __name__ == '__main__':
    main()
