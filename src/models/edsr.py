"""Compact EDSR baseline (Lim et al., CVPRW 2017).

Differences from the official EDSR:
  - smaller depth / width (8 residual blocks, 64 features) so it trains
    from scratch on a single GPU in minutes;
  - x4 upsampling with a single PixelShuffle(4) tail.

The model is intentionally frame-wise: it never looks at neighbouring
frames, which is exactly the Property we want to contrast against the
multi-frame methods in Part 2.
"""
import torch
import torch.nn as nn


class ResBlock(nn.Module):
    def __init__(self, n_feat, res_scale=0.1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feat, n_feat, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(n_feat, n_feat, 3, padding=1),
        )
        self.res_scale = res_scale

    def forward(self, x):
        return x + self.body(x) * self.res_scale


class EDSRLite(nn.Module):
    def __init__(self, scale=4, n_feat=64, n_resblocks=8, in_ch=3, out_ch=3,
                 image_residual=False):
        super().__init__()
        self.scale = scale
        self.image_residual = image_residual
        self.head = nn.Conv2d(in_ch, n_feat, 3, padding=1)
        self.body = nn.Sequential(*[ResBlock(n_feat) for _ in range(n_resblocks)])
        self.body_tail = nn.Conv2d(n_feat, n_feat, 3, padding=1)
        tail = []
        if scale == 4:
            for _ in range(2):
                tail += [nn.Conv2d(n_feat, n_feat * 4, 3, padding=1),
                         nn.PixelShuffle(2),
                         nn.ReLU(inplace=True)]
        else:
            tail += [nn.Conv2d(n_feat, n_feat * scale * scale, 3, padding=1),
                     nn.PixelShuffle(scale)]
        tail += [nn.Conv2d(n_feat, out_ch, 3, padding=1)]
        self.tail = nn.Sequential(*tail)
        self._init_weights()
        if image_residual:
            # start as a pure bicubic upsampler: the network only has to learn the residual
            nn.init.zeros_(self.tail[-1].weight)
            nn.init.zeros_(self.tail[-1].bias)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        feat = self.head(x)
        res = self.body_tail(self.body(feat))
        out = self.tail(feat + res)
        if self.image_residual:
            base = nn.functional.interpolate(x, scale_factor=self.scale, mode='bicubic',
                                             align_corners=False)
            out = out + base
        return out

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
