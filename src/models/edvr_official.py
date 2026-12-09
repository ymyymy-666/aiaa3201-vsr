"""Compatibility wrapper for the released MMEditing EDVR-REDS checkpoint.

The architecture follows the public EDVR description: feature extraction,
three-level feature pyramid, PCD deformable alignment, plain frame concatenation
fusion, residual reconstruction and two PixelShuffle upsamplers. Weight names
follow the released checkpoint's `generator.*` convention so the official REDS
pretrained state dict can be loaded without retraining.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import deform_conv2d


class ResidualBlockNoBN(nn.Module):
    def __init__(self, nf=64, res_scale=1.0):
        super().__init__()
        self.conv1 = nn.Conv2d(nf, nf, 3, padding=1)
        self.conv2 = nn.Conv2d(nf, nf, 3, padding=1)
        self.res_scale = res_scale
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.conv2(self.relu(self.conv1(x)))
        return x + out * self.res_scale


class ConvPack(nn.Module):
    """Conv2d wrapper whose parameter is named `conv`, matching the released ckpt."""
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, stride=stride, padding=1)

    def forward(self, x):
        return self.conv(x)


class DCNPack(nn.Module):
    def __init__(self, nf=64, groups=8):
        super().__init__()
        self.groups = groups
        self.weight = nn.Conv2d(nf, nf, 3, padding=1).weight
        self.bias = nn.Parameter(torch.zeros(nf))
        self.conv_offset = nn.Conv2d(nf, groups * 3 * 3 * 3, 3, padding=1)

    def forward(self, x, offset_feat):
        o1, o2, mask = torch.chunk(self.conv_offset(offset_feat), 3, dim=1)
        offset = torch.cat((o1, o2), dim=1)
        mask = torch.sigmoid(mask)
        return deform_conv2d(x, offset, self.weight, self.bias, padding=1, mask=mask)


class PCDAlignment(nn.Module):
    def __init__(self, nf=64, groups=8):
        super().__init__()
        self.offset_conv1 = nn.ModuleDict({l: ConvPack(nf * 2, nf) for l in ('l1', 'l2', 'l3')})
        self.offset_conv2 = nn.ModuleDict({l: ConvPack(nf if l == 'l3' else nf * 2, nf)
                                           for l in ('l1', 'l2', 'l3')})
        self.offset_conv3 = nn.ModuleDict({l: ConvPack(nf, nf) for l in ('l1', 'l2')})
        self.dcn_pack = nn.ModuleDict({l: DCNPack(nf, groups) for l in ('l1', 'l2', 'l3')})
        self.feat_conv = nn.ModuleDict({l: ConvPack(nf * 2, nf) for l in ('l1', 'l2')})
        self.cas_offset_conv1 = ConvPack(nf * 2, nf)
        self.cas_offset_conv2 = ConvPack(nf, nf)
        self.cas_dcnpack = DCNPack(nf, groups)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.lrelu = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, nbr, ref):
        up_off, up_feat = None, None
        feat = None
        for level, idx in (('l3', 2), ('l2', 1), ('l1', 0)):
            off = self.lrelu(self.offset_conv1[level].conv(torch.cat([nbr[idx], ref[idx]], 1)))
            if level == 'l3':
                off = self.lrelu(self.offset_conv2[level].conv(off))
            else:
                off = self.lrelu(self.offset_conv2[level].conv(torch.cat([off, up_off], 1)))
                off = self.lrelu(self.offset_conv3[level].conv(off))
            feat = self.dcn_pack[level](nbr[idx], off)
            if level != 'l3':
                feat = self.feat_conv[level].conv(torch.cat([feat, up_feat], 1))
            if level != 'l1':
                feat = self.lrelu(feat)
                up_off = self.upsample(off) * 2
                up_feat = self.upsample(feat)
        off = self.lrelu(self.cas_offset_conv2.conv(self.lrelu(self.cas_offset_conv1.conv(torch.cat([feat, ref[0]], 1)))))
        feat = self.lrelu(self.cas_dcnpack(feat, off))
        return feat


class UpsamplePack(nn.Module):
    def __init__(self, nf=64):
        super().__init__()
        self.upsample_conv = nn.Conv2d(nf, nf * 4, 3, padding=1)
        self.shuffle = nn.PixelShuffle(2)

    def forward(self, x):
        return self.shuffle(self.upsample_conv(x))


class EDVROfficial(nn.Module):
    def __init__(self, num_frame=5, num_extract_block=5, num_reconstruct_block=10):
        super().__init__()
        self.center = num_frame // 2
        self.conv_first = nn.Conv2d(3, 64, 3, padding=1)
        self.feature_extraction = nn.Sequential(
            *[ResidualBlockNoBN() for _ in range(num_extract_block)])
        self.feat_l2_conv1 = ConvPack(64, 64, stride=2)
        self.feat_l2_conv2 = ConvPack(64, 64)
        self.feat_l3_conv1 = ConvPack(64, 64, stride=2)
        self.feat_l3_conv2 = ConvPack(64, 64)
        self.pcd_alignment = PCDAlignment()
        self.fusion = nn.Conv2d(num_frame * 64, 64, 1)
        self.reconstruction = nn.Sequential(
            *[ResidualBlockNoBN() for _ in range(num_reconstruct_block)])
        self.upsample1 = UpsamplePack(64)
        self.upsample2 = UpsamplePack(64)
        self.conv_hr = nn.Conv2d(64, 64, 3, padding=1)
        self.conv_last = nn.Conv2d(64, 3, 3, padding=1)
        self.lrelu = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x):
        b, t, c, h, w = x.shape
        center = x[:, self.center]
        flat = x.reshape(b * t, c, h, w)
        f1 = self.lrelu(self.conv_first(flat))
        f1 = self.feature_extraction(f1)
        f2 = self.lrelu(self.feat_l2_conv2.conv(self.lrelu(self.feat_l2_conv1.conv(f1))))
        f3 = self.lrelu(self.feat_l3_conv2.conv(self.lrelu(self.feat_l3_conv1.conv(f2))))
        f1 = f1.reshape(b, t, 64, h, w)
        f2 = f2.reshape(b, t, 64, h // 2, w // 2)
        f3 = f3.reshape(b, t, 64, h // 4, w // 4)
        ref = [f1[:, self.center], f2[:, self.center], f3[:, self.center]]
        aligned = []
        for j in range(t):
            nbr = [f1[:, j], f2[:, j], f3[:, j]]
            aligned.append(self.pcd_alignment(nbr, ref))
        aligned = torch.stack(aligned, 1).reshape(b, -1, h, w)
        feat = self.fusion(aligned)
        out = self.reconstruction(feat)
        out = self.lrelu(self.upsample1(out))
        out = self.lrelu(self.upsample2(out))
        out = self.lrelu(self.conv_hr(out))
        out = self.conv_last(out)
        base = F.interpolate(center, scale_factor=4, mode='bicubic', align_corners=False)
        return out + base

    @staticmethod
    def load_release(path, map_location='cpu'):
        ck = torch.load(path, map_location=map_location, weights_only=False)
        sd = ck.get('state_dict', ck) if isinstance(ck, dict) else ck
        sd = {k[10:] if k.startswith('generator.') else k: v for k, v in sd.items()}
        model = EDVROfficial()
        missing, unexpected = model.load_state_dict(sd, strict=False)
        return model, missing, unexpected
