"""Learned per-pixel arbiter between a sharp single-frame and a stable fused estimate.

The two branches fail in different places (Part 1/2 showed exactly where), so a
fixed formula cannot capture the boundary.  This tiny network takes the two
candidates plus cheap test-time evidence (flow agreement, disagreement between
the branches) and predicts a blending weight.  It has no access to the ground
truth at inference time; the weight is learned once on the training clips.
"""
import torch
import torch.nn as nn


class Blender(nn.Module):
    def __init__(self, ch=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(8, ch, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(ch, 1, 3, padding=1))

    def forward(self, base, fused, conf, diff):
        x = torch.cat([base, fused, conf, diff], 1)
        w = torch.sigmoid(self.net(x))
        return w * base + (1 - w) * fused, w

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
