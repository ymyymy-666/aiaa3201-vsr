"""Prepare a fixed-size Vimeo-90K held-out proxy sample for the AIAA3201 VSR project.

The official septuplet Vimeo-90K SR test archive was not reachable from the
evaluation machine.  This preparation script uses the public Hugging Face mirror
of the Vimeo-90K triplet test sequences, decodes the three HR frames in each
selected sequence, and synthesizes the paired x4 LR with the same MATLAB-style
bicubic kernel used by the internal project clips.

Output layout:
  data/clips/vimeo90k_proxy_seqNNN/{HR,LR_x4}/frame_0000.png
  results/metrics/vimeo90k_proxy_manifest.csv

The mirror and locally synthesized LR are recorded in the manifest; no sequence
is used for training or tuning.
"""
import argparse
import csv
import io
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.degradation import matlab_bicubic  # noqa: E402

MIRROR_URL = ('https://hf-mirror.com/datasets/paschalc24/vimeo-90k-test-full/'
              'resolve/main/data/test-00000-of-00004.parquet')

try:
    import pyarrow.parquet as pq
except ImportError as e:
    raise SystemExit('pyarrow is required for this preparation script: pip install pyarrow') from e


def decode_image(value):
    if isinstance(value, dict) and 'bytes' in value and value['bytes'] is not None:
        img = Image.open(io.BytesIO(value['bytes']))
    elif isinstance(value, Image.Image):
        img = value
    else:
        raise TypeError(f'unsupported image record: {type(value)!r}')
    return np.asarray(img.convert('RGB'), dtype=np.uint8)


def save_frames(frames, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for i, frame in enumerate(frames):
        Image.fromarray(frame).save(os.path.join(out_dir, f'frame_{i:04d}.png'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parquet', default=os.environ.get(
        'VIMEO_PARQUET', r'D:\cv_env\ref_data\vimeo_triplet_test_0.parquet'))
    ap.add_argument('--num-sequences', type=int, default=24)
    ap.add_argument('--scale', type=int, default=4)
    args = ap.parse_args()

    if not os.path.exists(args.parquet):
        raise FileNotFoundError(f'Vimeo parquet not found: {args.parquet}')

    table = pq.read_table(args.parquet, columns=['im1', 'im2', 'im3', 'sequence_id'])
    rows = table.to_pylist()
    if args.num_sequences > len(rows):
        args.num_sequences = len(rows)
    idx = np.linspace(0, len(rows) - 1, args.num_sequences).round().astype(int)

    manifest = os.path.join(ROOT, 'results', 'metrics', 'vimeo90k_proxy_manifest.csv')
    os.makedirs(os.path.dirname(manifest), exist_ok=True)
    with open(manifest, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['tag', 'sequence_id', 'source_parquet', 'source_url', 'frames',
                    'height', 'width', 'lr_height', 'lr_width', 'degradation', 'note'])
        for order, i in enumerate(idx):
            row = rows[i]
            seq_id = str(row['sequence_id']).replace('/', '_')
            tag = f'vimeo90k_proxy_seq{order:03d}'
            hr = [decode_image(row[k]) for k in ('im1', 'im2', 'im3')]
            lr = []
            for h in hr:
                lr01 = matlab_bicubic(h.astype(np.float32) / 255.0, scale=args.scale)
                lr.append(np.clip(lr01 * 255.0, 0, 255).round().astype(np.uint8))
            base = os.path.join(ROOT, 'data', 'clips', tag)
            save_frames(hr, os.path.join(base, 'HR'))
            save_frames(lr, os.path.join(base, 'LR_x4'))
            h, w = hr[0].shape[:2]
            writer.writerow([tag, seq_id, os.path.abspath(args.parquet), MIRROR_URL, len(hr), h, w,
                         h // args.scale, w // args.scale,
                         f'MATLAB-style bicubic x{args.scale}, synthesized locally',
                         'Vimeo-90K triplet held-out proxy; not official septuplet SR test archive'])
            print(f'[{tag}] {seq_id}: HR {h}x{w}, LR {h // args.scale}x{w // args.scale}')
    print(f'[done] manifest -> {manifest}')


if __name__ == '__main__':
    main()
