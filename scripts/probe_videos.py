"""Probe candidate clips: resolution, fps, frames, brightness/texture, save thumbnails."""
import os
import sys

import numpy as np
import cv2

CANDIDATES = [
    r'C:\Users\asus\Desktop\CVproject\data\raw\Big_Buck_Bunny_1080_10s_5MB.mp4',
    r'C:\Users\asus\Desktop\CVproject\data\raw\Jellyfish_1080_10s_5MB.mp4',
    r'C:\Users\asus\Desktop\CVproject\data\raw\trailer.mp4',
    r'C:\Users\asus\Pictures\Camera Roll\WIN_20250111_09_03_21_Pro.mp4',
    r'C:\Users\asus\Pictures\Camera Roll\WIN_20250111_09_03_56_Pro.mp4',
    r'C:\Users\asus\Videos\Captures\VocabBridge - 港科广学术英语词汇学习 _ GPUnion .mp4',
]

out_dir = 'results/figures/_probe'
os.makedirs(out_dir, exist_ok=True)

for i, p in enumerate(CANDIDATES):
    if not os.path.exists(p):
        print(f'[{i}] missing: {p}')
        continue
    cap = cv2.VideoCapture(p)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for _ in range(3):
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if frames:
        f = frames[-1]
        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        lap = cv2.Laplacian(gray, cv2.CV_64F).var()
        print(f'[{i}] {os.path.basename(p)[:40]}: {w}x{h} fps={fps:.1f} n={n} '
              f'mean={gray.mean():.1f} lapvar={lap:.0f}')
        small = cv2.resize(frames[0], (480, int(480 * h / w)))
        cv2.imwrite(os.path.join(out_dir, f'probe_{i}.jpg'), small)
    else:
        print(f'[{i}] cannot read {p}')
