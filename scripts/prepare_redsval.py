"""Prepare the official REDS validation set for test-only evaluation.

The official REDS validation archives are large regenerable benchmark files; they
are intentionally excluded from the course submission bundle. Set ``REDS_VAL_REF_DIR``
to the directory containing ``val_sharp.zip`` and ``val_sharp_bicubic.zip``, and
``REDS_VAL_CLIP_ROOT`` to a writable local directory for extracted PNG clips.

Only evaluation/inference uses these frames. No project-trained model reads them
during training or hyper-parameter tuning.
"""
import csv
import io
import os
import sys
import zipfile

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF_DIR = os.environ.get('REDS_VAL_REF_DIR', r'D:\cv_env\ref_data')
CLIP_ROOT = os.environ.get('REDS_VAL_CLIP_ROOT', r'D:\cv_env\reds_val')
HR_ZIP = os.path.join(REF_DIR, 'val_sharp.zip')
LR_ZIP = os.path.join(REF_DIR, 'val_sharp_bicubic.zip')
HR_URL = 'https://hf-mirror.com/datasets/snah/REDS/resolve/main/val_sharp.zip'
LR_URL = 'https://hf-mirror.com/datasets/snah/REDS/resolve/main/val_sharp_bicubic.zip'
REDS_PAGE = 'https://seungjunnah.github.io/Datasets/reds'
CLIPS = [f'{i:03d}' for i in range(30)]


def _clip_key(name):
    parts = name.split('/')
    digits = [p for p in parts if len(p) == 3 and p.isdigit()]
    return digits[0] if digits else None


def _read_zip_image(zf, name):
    data = np.frombuffer(zf.read(name), dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f'Cannot decode {name}')
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _group(zf):
    groups = {}
    for name in zf.namelist():
        if not name.lower().endswith('.png'):
            continue
        clip = _clip_key(name)
        if clip:
            groups.setdefault(clip, []).append(name)
    for clip in groups:
        groups[clip].sort(key=lambda n: os.path.basename(n))
    return groups


def prepare():
    if not os.path.exists(HR_ZIP) or not os.path.exists(LR_ZIP):
        raise FileNotFoundError(
            'Official REDS validation archives not found. Download test-only archives '
            f'from {REDS_PAGE}; expected:\n  {HR_ZIP}\n  {LR_ZIP}')

    manifest_rows = []
    with zipfile.ZipFile(HR_ZIP) as hrz, zipfile.ZipFile(LR_ZIP) as lrz:
        hr_groups, lr_groups = _group(hrz), _group(lrz)
        missing = [c for c in CLIPS if c not in hr_groups or c not in lr_groups]
        if missing:
            raise FileNotFoundError(f'Missing official REDS validation clips: {missing}')

        for clip in CLIPS:
            tag = f'redsval_{clip}'
            hr_dir = os.path.join(CLIP_ROOT, tag, 'HR')
            lr_dir = os.path.join(CLIP_ROOT, tag, 'LR_x4')
            os.makedirs(hr_dir, exist_ok=True)
            os.makedirs(lr_dir, exist_ok=True)

            hr_names, lr_names = hr_groups[clip], lr_groups[clip]
            n = min(len(hr_names), len(lr_names))
            hr_img = None
            lr_img = None
            for i, (hr_name, lr_name) in enumerate(zip(hr_names[:n], lr_names[:n])):
                hr_img = _read_zip_image(hrz, hr_name) if hr_img is None else None
                lr_img = _read_zip_image(lrz, lr_name) if lr_img is None else None
                if i == 0:
                    hr_shape = f'{hr_img.shape[1]}x{hr_img.shape[0]}'
                    lr_shape = f'{lr_img.shape[1]}x{lr_img.shape[0]}'
                if hr_img is None:
                    hr_img = _read_zip_image(hrz, hr_name)
                if lr_img is None:
                    lr_img = _read_zip_image(lrz, lr_name)
                cv2.imwrite(os.path.join(hr_dir, f'frame_{i:04d}.png'),
                            cv2.cvtColor(hr_img, cv2.COLOR_RGB2BGR))
                cv2.imwrite(os.path.join(lr_dir, f'frame_{i:04d}.png'),
                            cv2.cvtColor(lr_img, cv2.COLOR_RGB2BGR))
                hr_img, lr_img = None, None

            manifest_rows.append({
                'source_dataset': 'REDS official validation',
                'clip': clip,
                'frames': str(n),
                'hr_resolution': hr_shape,
                'lr_resolution': lr_shape,
                'hr_source': HR_URL,
                'lr_source': LR_URL,
                'usage_note': 'test-only benchmark; no training or tuning',
                'local_hr_dir': hr_dir,
                'local_lr_dir': lr_dir,
            })
            print(f'[{tag}] {n} frames, HR {hr_shape}, LR {lr_shape}', flush=True)

    manifest = os.path.join(ROOT, 'results', 'metrics', 'redsval_manifest.csv')
    os.makedirs(os.path.dirname(manifest), exist_ok=True)
    with open(manifest, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        w.writeheader()
        w.writerows(manifest_rows)
    print(f'[done] manifest -> {manifest}')


if __name__ == '__main__':
    sys.exit(prepare())
