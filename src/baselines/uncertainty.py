"""Part 3: uncertainty-aware spatio-temporal blending.

Motivation.  The ablation in Part 2 gives two complementary failure modes:
frame-wise CNN output is sharp but flickers, flow-aligned fusion is stable but
soft where the flow field is wrong (occlusions, fast motion, motion blur).
Rather than picking one, we estimate *where* the flow can be trusted and blend
per pixel.

The confidence signal is free: after warping the neighbours onto frame t we
already measure photometric disagreement for the fusion weights.  Low
disagreement => many independent measurements agree => temporal fusion is
reliable; high disagreement => the fusion is about to smear something, so fall
back to the single-frame prediction.
"""
import cv2
import numpy as np


def _to01(img):
    return img.astype(np.float32) / 255.0


def _flow(cur_gray, src_gray):
    return cv2.calcOpticalFlowFarneback(cur_gray, src_gray, None, 0.5, 3, 15, 5, 7, 1.5, 0)


def _warp(img, flow):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return cv2.remap(img, xx + flow[..., 0], yy + flow[..., 1],
                     interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def confidence_maps(lrs, k=2, tau=0.06, sigma=1.0, upsample=1):
    """Per-frame agreement map in [0, 1]: 1 = all neighbours agree after warping."""
    n = len(lrs)
    out = []
    for t in range(n):
        ref = _to01(lrs[t])
        ref_gray = cv2.cvtColor(lrs[t], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        wsum = np.zeros(ref.shape[:2], np.float32)
        cnt = 0
        for d in list(range(-k, 0)) + list(range(1, k + 1)):
            j = t + d
            if j < 0 or j >= n:
                continue
            mov_gray = cv2.cvtColor(lrs[j], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
            flow = _flow(ref_gray, mov_gray)          # maps t -> j, so j is warped onto t
            warped = _to01(_warp(lrs[j], flow))
            diff = np.abs(cv2.GaussianBlur(warped, (0, 0), sigma) -
                          cv2.GaussianBlur(ref, (0, 0), sigma)).mean(axis=2)
            wsum += np.exp(-diff / tau)
            cnt += 1
        conf = wsum / max(cnt, 1)
        conf = cv2.GaussianBlur(conf, (0, 0), 1.5)
        out.append(np.clip(conf, 0, 1))
    return out


def blend(base_hrs, fused_hrs, conf_lr, gamma=1.0, scale=4):
    """out = c^gamma * fused + (1 - c^gamma) * base, with c upsampled to HR."""
    out = []
    for b, f, c in zip(base_hrs, fused_hrs, conf_lr):
        H, W = b.shape[:2]
        c_up = cv2.resize(c ** gamma, (W, H), interpolation=cv2.INTER_LINEAR)
        c3 = c_up[..., None]
        res = c3 * _to01(f) + (1 - c3) * _to01(b)
        out.append((np.clip(res, 0, 1) * 255).round().astype(np.uint8))
    return out


def instability_maps(bases, lrs, k=2, tau=0.03, scale=4, blur=1.5):
    """How much the single-frame output flickers locally after motion compensation.

    This is a *test-time* signal: it never needs the ground truth.  A pixel whose
    frame-wise prediction is not reproduced one frame later is exactly the pixel
    where a temporally fused estimate is worth more than a sharp but unstable one.
    """
    n = len(bases)
    out = []
    for t in range(n):
        ref = _to01(bases[t])
        ref_gray = cv2.cvtColor(lrs[t], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        acc = np.zeros(ref.shape[:2], np.float32)
        cnt = 0
        for d in list(range(-k, 0)) + list(range(1, k + 1)):
            j = t + d
            if j < 0 or j >= n:
                continue
            mov_gray = cv2.cvtColor(lrs[j], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
            flow = _flow(ref_gray, mov_gray)             # LR flow, maps t -> j
            H, W = bases[t].shape[:2]
            flow = cv2.resize(flow, (W, H), interpolation=cv2.INTER_LINEAR) * scale
            warped = _to01(_warp(bases[j], flow))
            acc += np.abs(warped - ref).mean(axis=2)
            cnt += 1
        u = acc / max(cnt, 1)
        u = cv2.GaussianBlur(u, (0, 0), blur)
        out.append(1.0 - np.exp(-u / tau))
    return out


def blend_maps(base_hrs, fused_hrs, weight_lr, scale=4):
    """Blend with an explicit per-frame weight map (HR upsample of `weight_lr`)."""
    out = []
    for b, f, w in zip(base_hrs, fused_hrs, weight_lr):
        H, W = b.shape[:2]
        w_up = np.clip(cv2.resize(w, (W, H), interpolation=cv2.INTER_LINEAR), 0, 1)[..., None]
        res = w_up * _to01(f) + (1 - w_up) * _to01(b)
        out.append((np.clip(res, 0, 1) * 255).round().astype(np.uint8))
    return out

