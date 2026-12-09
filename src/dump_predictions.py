"""Dump single-frame and flow-fused predictions for a clip (no metrics)."""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.baselines.flow_fusion import flow_aligned_fusion_hr  # noqa: E402
from src.models.edsr import EDSRLite  # noqa: E402
from src.video_io import load_frames, save_frames  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lr_dir', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--edsr_ckpt', default='checkpoints/edsr_lite_x4_res.pth')
    ap.add_argument('--scale', type=int, default=4)
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ck = torch.load(args.edsr_ckpt, map_location=device, weights_only=False)
    a = ck['args']
    model = EDSRLite(scale=a.get('scale', 4), n_feat=a.get('n_feat', 64),
                     n_resblocks=a.get('n_res', 12),
                     image_residual=a.get('image_residual', True)).to(device).eval()
    model.load_state_dict(ck['state_dict'])

    lrs = load_frames(args.lr_dir)
    outs = []
    for f in lrs:
        x = torch.from_numpy(f.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(device)
        with torch.no_grad():
            y = model(x).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
        outs.append((y * 255).round().astype(np.uint8))
    save_frames(outs, os.path.join(args.out_dir, 'edsr_lite'), ext='png')
    fused = flow_aligned_fusion_hr(outs, k=2)
    save_frames(fused, os.path.join(args.out_dir, 'edsr_flow'), ext='png')
    print(f'[done] {len(outs)} frames -> {args.out_dir}')


if __name__ == '__main__':
    main()
