import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PriorConsistencyExtractor(nn.Module):
    def __init__(self, channels, alpha_hf=0.5, reduction=8, smooth_laplacian=True):
        super().__init__()
        if channels < 1:
            raise ValueError("channels must be positive")
        self.alpha_hf = float(alpha_hf)
        self.smooth_laplacian = smooth_laplacian
        groups = math.gcd(channels, 8)
        hidden = max(channels // reduction, 4)
        self.local = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.GroupNorm(groups, channels),
            nn.GELU(),
        )
        self.spatial_gate = nn.Conv2d(4, 1, 7, padding=3)
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, channels, 1),
        )
        self.detail_projection = nn.Conv2d(channels, channels, 1)
        self.spatial_gain = nn.Parameter(torch.zeros(()))
        self.channel_gain = nn.Parameter(torch.zeros(()))
        self.detail_gain = nn.Parameter(torch.zeros(()))
        sobel_x = torch.tensor(
            [[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], dtype=torch.float32
        ) / 8.0
        sobel_y = sobel_x.T.contiguous()
        laplacian = torch.tensor(
            [[0., -1., 0.], [-1., 4., -1.], [0., -1., 0.]], dtype=torch.float32
        )
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3))
        self.register_buffer("laplacian", laplacian.view(1, 1, 3, 3))

    @staticmethod
    def normalize_spatial(x, eps=1e-6):
        low = x.amin(dim=(-2, -1), keepdim=True)
        high = x.amax(dim=(-2, -1), keepdim=True)
        return (x - low) / (high - low + eps)

    def forward(self, x, return_local=False):
        local = self.local(x)
        avg = local.mean(dim=1, keepdim=True)
        maximum = local.amax(dim=1, keepdim=True)
        gx = F.conv2d(avg, self.sobel_x, padding=1)
        gy = F.conv2d(avg, self.sobel_y, padding=1)
        gradient = F.avg_pool2d(torch.sqrt(gx.square() + gy.square() + 1e-12), 3, 1, 1)
        laplacian = F.conv2d(avg, self.laplacian, padding=1).abs()
        if self.smooth_laplacian:
            laplacian = F.avg_pool2d(laplacian, 3, 1, 1)
        descriptors = torch.cat(
            [
                self.normalize_spatial(avg),
                self.normalize_spatial(maximum),
                self.normalize_spatial(gradient),
                self.alpha_hf * self.normalize_spatial(laplacian),
            ],
            dim=1,
        )
        spatial = torch.sigmoid(self.spatial_gate(descriptors))
        edge_target = self.normalize_spatial(gradient).detach()
        tv_h = (spatial[:, :, 1:, :] - spatial[:, :, :-1, :]).abs().mean() if spatial.shape[-2] > 1 else spatial.new_zeros(())
        tv_w = (spatial[:, :, :, 1:] - spatial[:, :, :, :-1]).abs().mean() if spatial.shape[-1] > 1 else spatial.new_zeros(())
        self.auxiliary_loss = F.smooth_l1_loss(spatial, edge_target) + 0.05 * (tv_h + tv_w)
        channel = torch.sigmoid(self.channel_gate(local))
        modulated = (
            local
            * (1.0 + torch.tanh(self.spatial_gain) * (2.0 * spatial - 1.0))
            * (1.0 + torch.tanh(self.channel_gain) * (2.0 * channel - 1.0))
        )
        output = modulated + torch.tanh(self.detail_gain) * self.detail_projection(local * spatial)
        return (output, local) if return_local else output
