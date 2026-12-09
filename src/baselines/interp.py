"""Part 1 baselines: classic interpolation and temporal fusion."""
import cv2
import numpy as np


def upsample_bicubic(lr, scale=4):
    return cv2.resize(lr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


def upsample_lanczos(lr, scale=4):
    return cv2.resize(lr, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)


def upsample_nearest(lr, scale=4):
    return cv2.resize(lr, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)


def temporal_average(frames_up, weights=(1, 2, 1)):
    """Weighted average of already-upsampled neighbours (no motion compensation).

    This is the naive temporal baseline required by the roadmap: it reduces
    random noise / aliasing flicker but ghosts whatever moves.
    """
    n = len(frames_up)
    w = np.asarray(weights, dtype=np.float32)
    w = w / w.sum()
    half = len(w) // 2
    out = []
    for i in range(n):
        acc = np.zeros_like(frames_up[i], dtype=np.float32)
        for k, wk in enumerate(w):
            j = min(max(i + k - half, 0), n - 1)
            acc += wk * frames_up[j].astype(np.float32)
        out.append(np.clip(acc, 0, 255).astype(np.uint8))
    return out


def unsharp_mask(img, radius=1.5, amount=0.6, threshold=0):
    """Classic USM on the averaged result (advanced idea of the roadmap)."""
    blur = cv2.GaussianBlur(img, (0, 0), radius)
    sharp = cv2.addWeighted(img, 1 + amount, blur, -amount, 0)
    return np.clip(sharp, 0, 255).astype(np.uint8)
