"""Sanity check: fast separable bicubic == naive reference implementation."""
import sys
import time
import os

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.degradation import matlab_bicubic, _build_weights  # noqa: E402


def naive(img, scale=4, kw=4):
    h, w, c = img.shape
    oh, ow = h // scale, w // scale
    wx = _build_weights(w, ow, kw)
    wy = _build_weights(h, oh, kw)
    out = np.zeros((oh, ow, c))
    for ch in range(c):
        out[..., ch] = wy @ img[..., ch] @ wx.T
    return out.astype(np.float32)


rng = np.random.default_rng(0)
img = rng.random((64, 64, 3)).astype(np.float32)
a = matlab_bicubic(img)
b = naive(img)
print('shape', a.shape, a.dtype, 'maxdiff', float(np.abs(a - b).max()))

big = rng.random((1080, 1920, 3)).astype(np.float32)
t = time.time()
r = matlab_bicubic(big)
print('1080p-frame-time', round(time.time() - t, 3), 's', r.shape, float(r.min()), float(r.max()))
