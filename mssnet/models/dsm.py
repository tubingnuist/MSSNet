import math

import torch
import torch.nn as nn




class DualStreamMamba(nn.Module):
    def __init__(self, channels, d_state=32, d_conv=4, expand=2, alpha_flow=0.3, gain_init=0.1, mamba_factory=None, use_local_embedding=True):
        super().__init__()
        if channels < 1:
            raise ValueError("channels must be positive")
        groups = math.gcd(channels, 8)
        if channels // groups < 2 and channels > 1:
            groups = max(1, groups // 2)
        self.local = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.GroupNorm(groups, channels),
            nn.GELU(),
        ) if use_local_embedding else None
        self.norm = nn.LayerNorm(channels)
        if mamba_factory is None:
            from mamba_ssm import Mamba
            mamba_factory = Mamba
        self.mamba_fwd = mamba_factory(d_model=channels, d_state=d_state, d_conv=d_conv, expand=expand)
        self.mamba_bwd = mamba_factory(d_model=channels, d_state=d_state, d_conv=d_conv, expand=expand)
        self.out_proj = nn.Conv2d(channels, channels, 1)
        self.alpha_flow = float(alpha_flow)
        self.gain = nn.Parameter(torch.tensor(float(gain_init)))

    def forward(self, x, *, residual=None, local=None):
        batch, channels, height, width = x.shape
        if local is None:
            if self.local is None:
                raise ValueError("Local structural feature is required.")
            local = self.local(x)
        if residual is None:
            residual = x
        sequence = self.norm(x.flatten(2).transpose(1, 2))
        forward = self.mamba_fwd(sequence)
        backward = torch.flip(self.mamba_bwd(torch.flip(sequence, dims=(1,))), dims=(1,))
        context = ((forward + backward) * 0.5).transpose(1, 2).reshape(batch, channels, height, width)
        return residual + torch.tanh(self.gain) * self.out_proj(local + self.alpha_flow * context)
