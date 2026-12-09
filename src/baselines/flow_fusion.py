"""Motion-compensated temporal fusion (Part-2 warm-up, classical version).

For frame t we take +-K neighbouring LR frames, upsample them, estimate a
dense flow towards frame t (Farneback, on the LR grid -> cheap) and warp
them onto t.  Instead of averaging blindly we weight every neighbour by
its photometric consistency after warping, so occluded / badly aligned
pixels are suppressed instead of being smeared into the result.

This isolates the *alignment* ingredient that PCD alignment in EDVR adds
on top, without any learned parameters.
"""
import cv2
import numpy as np


def _to01(img):
    return img.astype(np.float32) / 255.0


def _flow(ref_gray, mov_gray):
    return cv2.calcOpticalFlowFarneback(ref_gray, mov_gray, None, 0.5, 3, 15, 5, 7, 1.5, 0)


def _warp(img, flow):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return cv2.remap(img, xx + flow[..., 0], yy + flow[..., 1],
                     interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def flow_aligned_fusion(lrs, scale=4, k=2, tau=0.06, sigma=1.0, base_weight=1.0):
    """lrs: list of LR uint8 frames. Returns list of HR uint8 frames."""
    ups = [cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) for f in lrs]
    return flow_aligned_fusion_hr(ups, k=k, tau=tau, sigma=sigma, base_weight=base_weight)


def flow_aligned_fusion_hr(hrs, k=2, tau=0.06, sigma=1.0, base_weight=1.0):
    """Fuse an already upsampled HR sequence, warping neighbours onto each frame.

    Used both for the interpolation baseline and on top of the CNN output, so
    that 'is alignment worth it' can be answered at either quality level.
    """
    n = len(hrs)
    out = []
    for t in range(n):
        ref = hrs[t]
        ref01 = _to01(ref)
        ref_gray = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        acc = ref01 * base_weight
        wsum = np.full(ref01.shape[:2], base_weight, np.float32)
        for d in list(range(-k, 0)) + list(range(1, k + 1)):
            j = t + d
            if j < 0 or j >= n:
                continue
            mov_gray = cv2.cvtColor(hrs[j], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
            flow = _flow(ref_gray, mov_gray)      # motion that maps j -> t
            warped = _to01(_warp(hrs[j], flow))
            # photometric consistency, measured on a slightly blurred signal
            diff = np.abs(cv2.GaussianBlur(warped, (0, 0), sigma) -
                          cv2.GaussianBlur(ref01, (0, 0), sigma)).mean(axis=2)
            w = np.exp(-diff / tau)[..., None]
            acc += warped * w
            wsum += w[..., 0]
        res = acc / np.maximum(wsum[..., None], 1e-6)
        out.append((np.clip(res, 0, 1) * 255).round().astype(np.uint8))
    return out
