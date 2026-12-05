"""Spatial attention."""
import torch
import torch.nn as nn


class SpatialAttention(nn.Module):
    """Spatial attention."""
    def __init__(self, channels, kernel_size=7, initial_bias=4.0):
        super().__init__()
        if channels < 1:
            raise ValueError("channels must be positive")
        if kernel_size not in (3, 7):
            raise ValueError("kernel_size must be 3 or 7")
        self.embedding = nn.Conv2d(channels, channels, 3, padding=1)
        self.attention = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2)
        nn.init.normal_(self.attention.weight, mean=0.0, std=1e-3)
        nn.init.constant_(self.attention.bias, initial_bias)

    def forward(self, x):
        features = self.embedding(x)
        statistics = torch.cat(
            (features.mean(dim=1, keepdim=True), features.amax(dim=1, keepdim=True)),
            dim=1,
        )
        mask = torch.sigmoid(self.attention(statistics))
        return x * mask
