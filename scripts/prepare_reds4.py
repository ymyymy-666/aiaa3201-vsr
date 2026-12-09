"""Dump the EvTexture REDS4 HDF5 test set into the project HR / LR_x4 PNG layout.

Source: DachunKai/EvTexture GitHub release v0.0, file test_sets_REDS4_h5.zip.
Only the RGB HR and LRx4 image tracks are used; event voxel groups are ignored.

Output:
  data/clips/reds4_<clip>/HR/frame_0000.png
  data/clips/reds4_<clip>/LR_x4/frame_0000.png
"""
import os
import sys

import cv2
import h5py
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H5_ROOT = os.environ.get(
    "REDS4_H5_ROOT",
    os.path.join(ROOT, "data", "reds4_h5", "REDS4_h5"),
)
CLIPS = ["000", "011", "015", "020"]


def dump(h5_path, out_dir, tag):
    os.makedirs(out_dir, exist_ok=True)
    with h5py.File(h5_path, "r") as f:
        grp = f["images"]
        keys = sorted(grp.keys())
        for i, k in enumerate(keys):
            rgb = np.asarray(grp[k], dtype=np.uint8)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(os.path.join(out_dir, f"frame_{i:04d}.png"), bgr)
    print(f"[{tag}] {len(keys)} frames -> {out_dir}")


def main():
    for clip in CLIPS:
        base = os.path.join(ROOT, "data", "clips", f"reds4_{clip}")
        dump(os.path.join(H5_ROOT, "HR", "test", f"{clip}.h5"),
             os.path.join(base, "HR"), f"{clip}-HR")
        dump(os.path.join(H5_ROOT, "LRx4", "test", f"{clip}.h5"),
             os.path.join(base, "LR_x4"), f"{clip}-LR")


if __name__ == "__main__":
    sys.exit(main())
