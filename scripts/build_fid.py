"""Compute the Frechet-distance (FID-style) column for both test clips.

Everything is done in-process so that no long shell argument lists are needed.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import fid_eval as F  # noqa: E402

METHODS = ['bicubic', 'lanczos', 'edsr_lite', 'temporal_avg', 'temporal_avg_usm',
           'flow_aligned', 'flow_aligned_usm', 'edsr_temporal', 'edsr_flow',
           'edvr_lite', 'tecogan_lite', 'tecogan_lite_long', 'hybrid_inst_t0.03',
           'prefusion_t0.06', 'prepost_t0.06', 'hybrid_learned']


def main():
    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = F.build('resnet18', device)
    size = F.SIZE['resnet18']
    for clip in ['sintel_b', 'wild']:
        gt_dir = 'data/clips/%s/HR' % clip
        root = 'results/frames_png/%s' % clip
        gts = F.load_frames(gt_dir)
        f_gt = F.features(model, gts, device, size)
        present = [m for m in METHODS if os.path.isdir(os.path.join(root, m))]
        feats, names = [], []
        for m in present:
            d = os.path.join(root, m)
            feats.append(F.features(model, F.load_frames(d)[:len(gts)], device, size))
            names.append(m)
        f_gt_p, pred_p = F.pca_project(f_gt, feats, 24)
        out = 'results/metrics/fid_%s.csv' % clip
        with open(out, 'w') as fh:
            fh.write('method,tag,backbone,fd\n')
            for m, fp in zip(names, pred_p):
                v = F.frechet(f_gt_p, fp, mode='diag')
                fh.write('%s,%s,resnet18-pca24-diag,%.2f\n' % (m, clip, v))
                print('%-22s %-26s FD=%.2f' % (clip, m, v))
        print('[done] -> ' + out)


if __name__ == '__main__':
    main()
