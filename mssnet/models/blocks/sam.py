"""Guide-conditioned spatial modulation."""
import torch
import torch.nn as nn
from .common import act, bn, conv


class SAM(nn.Module):
    def __init__(self, features_channels, act_fun='LeakyReLU'):
        super().__init__()
        self.gen_se_weights = nn.Sequential(
            conv(features_channels, features_channels, 3, bias=True, pad='reflection'),
            act(act_fun),
            conv(features_channels, features_channels, 1, bias=True, pad='reflection'),
            nn.Sigmoid()
        )
        self.conv_1 = conv(features_channels, features_channels, 1, bias=True, pad='reflection')
        self.norm_1 = bn(features_channels)
        self.conv_2 = nn.Sequential(
            conv(features_channels, features_channels, 3, bias=True, pad='reflection'),
            bn(features_channels),
            act(act_fun)
        )

    def forward(self, guide, x):
        w = self.gen_se_weights(guide)
        dx = self.conv_1(x)
        dx = torch.mul(dx, w)
        dx = self.norm_1(dx)
        return self.conv_2(dx)
