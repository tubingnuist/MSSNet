"""Dual-guided upsampling and feature fusion."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class DualGuidedUpsamplingFusionBlock(nn.Module):
    """Dual-guided upsampling and feature fusion."""
    def __init__(self, channels, upsample_mode='bilinear', align_corners=True):
        super().__init__()
        if channels < 1:
            raise ValueError('channels must be positive')
        self.upsample_mode = upsample_mode
        self.align_corners = align_corners
        groups = math.gcd(channels, 8)
        if channels > 1 and channels // groups < 2:
            groups = max(1, groups // 2)

        self.up_conv = nn.Conv2d(channels, channels, 3, padding=1)
        self.up_norm = nn.GroupNorm(groups, channels)
        self.up_act = nn.GELU()
        self.scale_map = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1),
            nn.Sigmoid(),
        )
        self.shift_map = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1),
            nn.Tanh(),
        )
        self.spatial_map = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, 1, 1),
            nn.Sigmoid(),
        )
        self.affine_norm = nn.GroupNorm(groups, channels)
        self.output_conv = nn.Conv2d(channels, channels, 3, padding=1)
        self.output_act = nn.GELU()

    def forward(self, guide, x):
        if guide.ndim != 4 or x.ndim != 4:
            raise ValueError('DUFB expects NCHW guide and reconstruction tensors')
        if guide.shape[0] != x.shape[0] or guide.shape[1] != x.shape[1]:
            raise ValueError('DUFB guide and reconstruction feature dimensions do not match')
        kwargs = {'size': guide.shape[-2:], 'mode': self.upsample_mode}
        if self.upsample_mode in ('linear', 'bilinear', 'bicubic', 'trilinear'):
            kwargs['align_corners'] = self.align_corners
        x_up = F.interpolate(x, **kwargs)
        x_up = self.up_act(self.up_norm(self.up_conv(x_up)))
        scale = self.scale_map(guide)
        shift = self.shift_map(guide)
        attention = self.spatial_map(guide)
        fused = self.affine_norm(x_up * scale + shift)
        return self.output_act(self.output_conv(fused * attention))
