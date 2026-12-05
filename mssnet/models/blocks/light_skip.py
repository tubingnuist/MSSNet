"""Lightweight residual skip refinement."""
import torch
import torch.nn as nn
from .common import act, bn, conv


class LightSkip(nn.Module):
    def __init__(self, channels, act_fun='LeakyReLU'):
        super().__init__()
        self.refine = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            act(act_fun),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels)
        )
        self.act = act(act_fun)

    def forward(self, x):
        return self.act(self.refine(x) + x)
