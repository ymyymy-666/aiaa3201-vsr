"""Synthetic degradation pipeline for video super-resolution.

Implements the standard MATLAB bicubic downsampling kernel (as used in
BasicVSR / EDVR / most VSR benchmarks) so that LR frames are consistent
with the literature, instead of OpenCV's default bicubic resize.
"""
import functools
import numpy as np


def _cubic(x):
    x = np.abs(x)
    x2 = x * x
    x3 = x2 * x
    out = np.zeros_like(x, dtype=np.float64)
    m1 = x <= 1
    m2 = (x > 1) & (x <= 2)
    out[m1] = 1.5 * x3[m1] - 2.5 * x2[m1] + 1
    out[m2] = -0.5 * x3[m2] + 2.5 * x2[m2] - 4 * x[m2] + 2
    return out


@functools.lru_cache(maxsize=16)
def _build_weights(in_size, out_size, kernel_width=4):
    k = kernel_width
    centers = (np.arange(out_size).astype(np.float64) + 0.5) * (in_size / out_size) - 0.5
    weights = np.zeros((out_size, in_size), dtype=np.float64)
    for i, ctr in enumerate(centers):
        base = int(np.floor(ctr))
        for j in range(base - k // 2 + 1, base + k // 2 + 1):
            if 0 <= j < in_size:
                weights[i, j] = _cubic(np.array([ctr - j]))[0]
    s = weights.sum(axis=1, keepdims=True)
    return weights / np.maximum(s, 1e-8)


def matlab_bicubic(img, scale=4, kernel_width=4):
    """Downsample an HxWxC float image by `scale` with the MATLAB bicubic kernel."""
    h, w, c = img.shape
    out_h, out_w = h // scale, w // scale
    wx = _build_weights(w, out_w, kernel_width)      # (out_w, w)
    wy = _build_weights(h, out_h, kernel_width)      # (out_h, h)
    x = img.astype(np.float64).reshape(h, w * c)
    tmp = (wy @ x).reshape(out_h, w, c)              # vertical pass
    tmp = np.ascontiguousarray(tmp.transpose(1, 0, 2)).reshape(w, out_h * c)
    out = (wx @ tmp).reshape(out_w, out_h, c).transpose(1, 0, 2)
    return out.astype(np.float32)


def add_noise(img, sigma=0.0, rng=None):
    if sigma <= 0:
        return img
    rng = rng or np.random.default_rng(0)
    noise = rng.normal(0, sigma, size=img.shape)
    return np.clip(img + noise, 0, 1)
