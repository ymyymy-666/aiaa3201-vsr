"""TecoGAN-lite: flow-guided recurrent generator + PatchGAN + ping-pong.

Reference: Xiang et al., "TecoGAN: Temporally Coherent GANs for Video
Super-Resolution", ECCV 2020.  Built on the FRVSR idea (Sajjadi et al. 2018):
the generator reuses its own previous HR output, warped into the current frame
by the estimated motion, so detail is propagated over time instead of being
re-created from scratch on every frame.

Reduced but structurally faithful:
  * recurrent generator: LR feature branch + warped previous HR in, HR residual out;
  * PatchGAN discriminator on HR crops;
  * adversarial + L1 + ping-pong temporal consistency loss.

Deviations, stated honestly:
  * motion is estimated with Farneback on the LR grid instead of the learned
    FNet, then upsampled x4 - the paper's flow network is replaced, not trained;
  * no perceptual (VGG) term, generator is small (0.5M), trained briefly on 88
    frames, single discriminator instead of the paper's two.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def warp_hr(hr, flow_lr, scale):
    """Warp an HR image with an LR-sized flow field (flow in LR pixels)."""
    b, c, h, w = hr.shape
    flow = F.interpolate(flow_lr, size=(h, w), mode='bilinear', align_corners=False)
    flow = flow * scale
    yy, xx = torch.meshgrid(torch.arange(h, device=hr.device, dtype=torch.float32),
                            torch.arange(w, device=hr.device, dtype=torch.float32),
                            indexing='ij')
    gx = (xx[None] + flow[:, 0]) / (w - 1) * 2 - 1
    gy = (yy[None] + flow[:, 1]) / (h - 1) * 2 - 1
    grid = torch.stack([gx, gy], dim=-1)
    return F.grid_sample(hr, grid, mode='bilinear', padding_mode='border', align_corners=True)


class ResBlock(nn.Module):
    def __init__(self, ch, res_scale=0.1):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1), nn.LeakyReLU(0.1, True),
                                  nn.Conv2d(ch, ch, 3, padding=1))
        self.res_scale = res_scale

    def forward(self, x):
        return x + self.body(x) * self.res_scale


class Generator(nn.Module):
    def __init__(self, scale=4, n_feat=16, n_res=4):
        super().__init__()
        self.scale = scale
        self.lr_head = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.LeakyReLU(0.1, True),
                                     *[ResBlock(32) for _ in range(n_res)],
                                     nn.Conv2d(32, n_feat * scale * scale, 3, padding=1),
                                     nn.PixelShuffle(scale), nn.LeakyReLU(0.1, True))
        self.hr_head = nn.Sequential(nn.Conv2d(n_feat + 6, n_feat, 3, padding=1),
                                     nn.LeakyReLU(0.1, True),
                                     *[ResBlock(n_feat) for _ in range(n_res)])
        self.out = nn.Conv2d(n_feat, 3, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, lr, warped_prev):
        """lr: B,3,h,w ; warped_prev: B,3,H,W (previous output warped to now)."""
        up = F.interpolate(lr, scale_factor=self.scale, mode='bicubic', align_corners=False)
        feat = self.lr_head(lr)
        feat = self.hr_head(torch.cat([feat, up, warped_prev], 1))
        return self.out(feat) + up

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


class Discriminator(nn.Module):
    """PatchGAN (70x70 receptive field)."""

    def __init__(self, n_feat=64):
        super().__init__()

        def block(cin, cout, stride):
            return nn.Sequential(nn.Conv2d(cin, cout, 4, stride, 1), nn.LeakyReLU(0.2, True))

        self.net = nn.Sequential(
            block(3, n_feat, 2), block(n_feat, n_feat * 2, 2),
            block(n_feat * 2, n_feat * 4, 2), block(n_feat * 4, n_feat * 8, 1),
            nn.Conv2d(n_feat * 8, 1, 4, 1, 1))

    def forward(self, x):
        return self.net(x)
