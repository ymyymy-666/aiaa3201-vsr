"""Check dataset sanity: frame statistics, LR/HR pairing, save a preview crop."""
import os
import sys

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.degradation import matlab_bicubic  # noqa: E402
from src.video_io import load_frames  # noqa: E402


def psnr(a, b):
    mse = np.mean((a - b) ** 2)
    return 10 * np.log10(1.0 / max(mse, 1e-12))


for clip in ['bbb', 'jellyfish', 'sintel']:
    d = f'data/clips/{clip}/HR'
    if not os.path.isdir(d):
        print(clip, 'missing')
        continue
    fr = load_frames(d)
    a = fr[0]
    print(f'{clip}: n={len(fr)} shape={a.shape} mean={a.mean():.1f} std={a.std():.1f} '
          f'min={a.min()} max={a.max()}')
    # frame-to-frame difference (is there real motion?)
    if len(fr) > 1:
        print('   mean |f1-f0| =', np.abs(fr[1].astype(np.int16) - fr[0].astype(np.int16)).mean().round(2))

    # LR consistency: upsample the stored LR and compare with HR
    lrd = f'data/clips/{clip}/LR_x4'
    if os.path.isdir(lrd):
        lr = load_frames(lrd)[0]
        up = cv2.resize(lr, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_CUBIC)
        print('   stored-LR upstream PSNR %.2f dB' % psnr(up.astype(np.float64) / 255, a.astype(np.float64) / 255))
        print('   stored-LR vs fresh-degradation maxdiff',
              int(np.abs(lr.astype(np.int16) - (np.clip(matlab_bicubic(a.astype(np.float32) / 255), 0, 1) * 255).round().astype(np.int16)).max()))

    if clip == 'jellyfish':
        cv2.imwrite('results/figures/_check_hr.png', cv2.cvtColor(a, cv2.COLOR_RGB2BGR))
        if os.path.isdir(lrd):
            cv2.imwrite('results/figures/_check_lr.png', cv2.cvtColor(lr, cv2.COLOR_RGB2BGR))
