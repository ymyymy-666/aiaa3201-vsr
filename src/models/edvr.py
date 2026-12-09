"""EDVR-lite: Pyramid, Cascading and Deformable alignment + TSA fusion.

Reference: Wang et al., "EDVR: Video Restoration with Enhanced Deformable
Convolutional Networks", CVPRW 2019 (NTIRE19 winner).

This is a reduced but structurally faithful re-implementation, sized to train
from scratch on one laptop GPU:

  * PCD alignment is kept: a 3-level pyramid, offsets predicted per level from
    [reference feature, neighbour feature, upsampled offsets of the level below],
    applied with torchvision `deform_conv2d` (modulated deformable convolution).
  * TSA fusion is kept: per-frame spatial attention, softmax temporal attention.
  * Reconstruction is a residual stack + pixelshuffle, with a global residual on
    top of bicubic(centre frame), so the network starts at the bicubic solution.

Deviations from the paper, stated honestly:
  - width 64 instead of 128, 8 residual blocks instead of 40, 5 input frames;
  - one deformable conv per pyramid level instead of two stacked ones;
  - trained on 88 frames instead of REDS/Vimeo-90K, so absolute numbers are not
    comparable with the published ones. What we report is the *relative* gain
    over our own frame-wise EDSR-lite under an identical protocol.
"""
import torch
import torch.nn as nn
from torchvision.ops import deform_conv2d


def _conv(cin, cout, k=3):
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2), nn.ReLU(inplace=True))


class _Res(nn.Module):
    def __init__(self, ch, res_scale=0.1):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(inplace=True),
                                  nn.Conv2d(ch, ch, 3, padding=1))
        self.res_scale = res_scale

    def forward(self, x):
        return x + self.body(x) * self.res_scale


class PCDAlign(nn.Module):
    """Align one neighbour feature map to the reference map, coarse to fine."""

    def __init__(self, levels=(16, 32, 64), k=3):
        super().__init__()
        self.k = k
        self.levels = list(levels)
        self.offset = nn.ModuleList()
        self.deform = nn.ModuleList()
        self.merge = nn.ModuleList()
        for i, ch in enumerate(self.levels):
            cin = ch * 2 + (2 * k * k if i else 0)
            self.offset.append(nn.Sequential(_conv(cin, 64), _conv(64, 64),
                                             nn.Conv2d(64, 3 * k * k, 1)))
            self.deform.append(nn.Conv2d(ch, ch, k, padding=k // 2))
            self.merge.append(nn.Conv2d(ch * 2, ch, 1))

    def forward(self, ref_pyr, nbr_pyr):
        """ref_pyr / nbr_pyr: lists ordered coarsest -> finest."""
        prev_offset = None
        warped = None
        for i, ch in enumerate(self.levels):
            r, n = ref_pyr[i], nbr_pyr[i]
            if prev_offset is None:
                off_in = torch.cat([r, n], 1)
            else:
                up = nn.functional.interpolate(prev_offset, size=n.shape[-2:],
                                               mode='bilinear', align_corners=False)
                off_in = torch.cat([r, n, up], 1)
            off = self.offset[i](off_in)
            offset = off[:, :2 * self.k * self.k]
            mask = torch.sigmoid(off[:, 2 * self.k * self.k:])
            warped = deform_conv2d(n, offset, self.deform[i].weight, self.deform[i].bias,
                                   stride=(1, 1), padding=(self.k // 2, self.k // 2),
                                   mask=mask)
            merged = self.merge[i](torch.cat([r, warped], 1))
            prev_offset = offset
        return merged


class TSAFusion(nn.Module):
    """Spatial attention per frame, then softmax temporal attention."""

    def __init__(self, n_feat, n_frames):
        super().__init__()
        self.n_frames = n_frames
        self.feat = _conv(n_feat, n_feat)
        self.spatial = nn.Conv2d(n_feat, 1, 3, padding=1)
        self.temporal = nn.Sequential(nn.Conv2d(n_feat, n_feat, 1), nn.ReLU(inplace=True),
                                      nn.Conv2d(n_feat, 1, 1))
        self.fuse = _conv(n_feat, n_feat)

    def forward(self, feats):
        stacked = torch.stack([self.feat(f) for f in feats], 1)          # B,T,C,H,W
        b, t, c, h, w = stacked.shape
        att_s = torch.sigmoid(self.spatial(stacked.flatten(0, 1))).unflatten(0, (b, t))
        att_t = torch.softmax(self._temporal_logits(stacked), dim=1)      # B,T
        fused = (stacked * att_s * att_t[:, :, None, None, None]).sum(1)
        return self.fuse(fused), att_t

    def _temporal_logits(self, stacked):
        pooled = stacked.mean(dim=(3, 4))                                # B,T,C
        x = self.temporal(pooled.mean(dim=1)[:, :, None, None]).squeeze(-1).squeeze(-1)
        return (pooled * x[:, None, :]).sum(-1)                          # B,T


class EDVRLite(nn.Module):
    def __init__(self, scale=4, n_feat=64, n_res=8, n_frames=5, levels=(16, 32, 64)):
        super().__init__()
        self.scale = scale
        self.n_frames = n_frames
        self.levels = tuple(levels)
        self.pre = nn.ModuleDict({str(ch): _conv(3, ch) for ch in self.levels})
        self.align = PCDAlign(self.levels)
        self.tsa = TSAFusion(n_feat, n_frames)
        self.body = nn.Sequential(*[_Res(n_feat) for _ in range(n_res)])
        self.body_tail = nn.Conv2d(n_feat, n_feat, 3, padding=1)
        tail = []
        for _ in range(2 if scale == 4 else 1):
            tail += [nn.Conv2d(n_feat, n_feat * 4, 3, padding=1), nn.PixelShuffle(2),
                     nn.ReLU(inplace=True)]
        tail += [nn.Conv2d(n_feat, 3, 3, padding=1)]
        self.tail = nn.Sequential(*tail)
        nn.init.zeros_(self.tail[-1].weight)
        nn.init.zeros_(self.tail[-1].bias)

    def forward(self, x):
        """x: B, T, 3, H, W with the reference frame at T // 2."""
        b, t, c, h, w = x.shape
        mid = t // 2
        ref = x[:, mid]
        flat = x.reshape(b * t, c, h, w)
        # pyramid: coarsest (1/4 res, 16ch) -> finest (full res, 64ch)
        feats = {}
        for ch in self.levels:
            f = self.pre[str(ch)](flat).reshape(b * t, ch, h, w)
            feats[ch] = f
        # coarse levels live at lower resolution, as in the PCD pyramid
        feats[self.levels[0]] = nn.functional.avg_pool2d(feats[self.levels[0]], 4)
        if len(self.levels) > 1:
            feats[self.levels[1]] = nn.functional.avg_pool2d(feats[self.levels[1]], 2)
        feats = {ch: feats[ch].reshape(b, t, feats[ch].shape[1],
                                       feats[ch].shape[2], feats[ch].shape[3])
                 for ch in self.levels}
        aligned = []
        for j in range(t):
            ref_pyr = [feats[ch][:, mid] for ch in self.levels]
            nbr_pyr = [feats[ch][:, j] for ch in self.levels]
            aligned.append(self.align(ref_pyr, nbr_pyr))
        fused, att_t = self.tsa(aligned)
        out = self.tail(fused + self.body_tail(self.body(fused)))
        base = nn.functional.interpolate(ref, scale_factor=self.scale, mode='bicubic',
                                         align_corners=False)
        return out + base, att_t

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
