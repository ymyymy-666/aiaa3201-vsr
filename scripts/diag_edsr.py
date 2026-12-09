"""Diagnostics: bicubic baseline PSNR on validation patches vs. the EDSR-lite checkpoint."""
import os
import sys
import glob

import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.degradation import matlab_bicubic  # noqa: E402
from src.models.edsr import EDSRLite  # noqa: E402
from src.video_io import load_frames  # noqa: E402


def psnr_np(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 10 * np.log10(1.0 / max(mse, 1e-12))


frames = load_frames('data/clips/jellyfish/HR')[:12]
rng = np.random.default_rng(1)
patch = 192
bic_ps, hr_list, lr_list = [], [], []
for f in frames:
    h, w = f.shape[:2]
    for _ in range(5):
        y, x = rng.integers(0, h - patch), rng.integers(0, w - patch)
        hr = f[y:y + patch, x:x + patch].astype(np.float32) / 255.0
        lr = matlab_bicubic(hr, 4)
        up = cv2.resize(lr, (patch, patch), interpolation=cv2.INTER_CUBIC)
        bic_ps.append(psnr_np(up, hr))
        hr_list.append(hr.transpose(2, 0, 1))
        lr_list.append(lr.transpose(2, 0, 1))
print(f'[bicubic] val patch PSNR = {np.mean(bic_ps):.2f} dB')

ckpts = sorted(glob.glob('checkpoints/*.pth'))
print('[ckpts]', ckpts)
for cp in ckpts:
    ck = torch.load(cp, map_location='cpu', weights_only=False)
    a = ck['args']
    m = EDSRLite(scale=4, n_feat=a.get('n_feat', 64), n_resblocks=a.get('n_res', 8)).eval()
    m.load_state_dict(ck['state_dict'])
    with torch.no_grad():
        x = torch.from_numpy(np.stack(lr_list)).float()
        y = m(x).clamp(0, 1).numpy()
    ps = [psnr_np(p.transpose(1, 2, 0), g.transpose(1, 2, 0)) for p, g in zip(y, hr_list)]
    print(f'[edsr] {os.path.basename(cp)} saved_val={ck.get("val_psnr"):.2f} '
          f'-> patch PSNR now {np.mean(ps):.2f} dB')
