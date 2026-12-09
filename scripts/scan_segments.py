"""Pick informative segments (bright + textured + moving) from raw videos."""
import os
import sys

import numpy as np
import cv2

VIDEOS = {
    'sintel': r'data/raw/trailer.mp4',
    'wild': r'C:\Users\asus\Pictures\Camera Roll\WIN_20250111_09_03_21_Pro.mp4',
}

for name, path in VIDEOS.items():
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f'--- {name}: {n} frames')
    rows = []
    for start in range(0, n, max(1, n // 20)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        vals = []
        for _ in range(4):
            ok, f = cap.read()
            if not ok:
                break
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            vals.append((g.mean(), cv2.Laplacian(g, cv2.CV_64F).var()))
        if vals:
            rows.append((start, np.mean([v[0] for v in vals]), np.mean([v[1] for v in vals])))
    cap.release()
    for s, m, l in rows:
        print(f'   start={s:4d} mean={m:6.1f} lapvar={l:8.0f}')
