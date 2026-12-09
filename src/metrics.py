"""Evaluation metrics: PSNR, SSIM, LPIPS, tLPIPS (temporal LPIPS)."""
import numpy as np
import cv2
from skimage.metrics import structural_similarity


def _to01(img):
    a = img.astype(np.float32)
    return a / 255.0 if a.max() > 1.5 else a


def psnr(a, b, data_range=1.0):
    a, b = _to01(a), _to01(b)
    mse = np.mean((a - b) ** 2)
    if mse == 0:
        return float('inf')
    return float(10 * np.log10(data_range ** 2 / mse))


def ssim(a, b, data_range=1.0):
    """Gaussian-window SSIM on the luma channel.

    Matches the MATLAB / BasicVSR convention (11x11 Gaussian, sigma 1.5,
    Y channel of BT.601) rather than skimage's default 7x7 uniform window,
    which penalises sharpened reconstructions very differently.
    """
    a, b = _to01(a), _to01(b)
    ya = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) if a.ndim == 3 else a
    yb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY) if b.ndim == 3 else b
    return float(structural_similarity(ya, yb, data_range=data_range,
                                       gaussian_weights=True, sigma=1.5,
                                       use_sample_covariance=False))


def ssim_rgb_uniform(a, b, data_range=1.0):
    """Legacy skimage-default RGB SSIM, kept for reference only."""
    a, b = _to01(a), _to01(b)
    return float(structural_similarity(a, b, channel_axis=2, data_range=data_range))


def _flow(prev_gray, cur_gray, down=2):
    h, w = prev_gray.shape
    p = cv2.resize(prev_gray, (w // down, h // down), interpolation=cv2.INTER_AREA)
    c = cv2.resize(cur_gray, (w // down, h // down), interpolation=cv2.INTER_AREA)
    f = cv2.calcOpticalFlowFarneback(p, c, None, 0.5, 3, 21, 5, 7, 1.5, 0)
    f = cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR)
    f[..., 0] *= down
    f[..., 1] *= down
    return f


def warp(img, flow):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    map_x = xx + flow[..., 0]
    map_y = yy + flow[..., 1]
    return cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class PerceptualMetrics:
    """LPIPS + temporal LPIPS (TecoGAN-style, flow approximated with Farneback)."""

    def __init__(self, device='cuda'):
        import torch
        import lpips
        self.torch = torch
        self.device = device
        self.model = lpips.LPIPS(net='alex', verbose=False).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad = False

    def lpips(self, a, b):
        torch = self.torch
        with torch.no_grad():
            xa = torch.from_numpy(_to01(a)).permute(2, 0, 1)[None].float().to(self.device) * 2 - 1
            xb = torch.from_numpy(_to01(b)).permute(2, 0, 1)[None].float().to(self.device) * 2 - 1
            return float(self.model(xa, xb).item())

    def sequence(self, preds, gts):
        """Returns (mean LPIPS, mean tLPIPS, flicker) for a whole sequence."""
        assert len(preds) == len(gts)
        lp = [self.lpips(p, g) for p, g in zip(preds, gts)]
        tl, flick = [], []
        for i in range(1, len(preds)):
            g_prev = cv2.cvtColor(gts[i - 1], cv2.COLOR_RGB2GRAY)
            g_cur = cv2.cvtColor(gts[i], cv2.COLOR_RGB2GRAY)
            flow = _flow(g_prev, g_cur)
            warped = warp(preds[i - 1], flow)
            tl.append(self.lpips(warped, preds[i]))
            flick.append(float(np.mean(np.abs(_to01(preds[i]) - _to01(warped)))))
        return float(np.mean(lp)), float(np.mean(tl)) if tl else 0.0, float(np.mean(flick)) if flick else 0.0
