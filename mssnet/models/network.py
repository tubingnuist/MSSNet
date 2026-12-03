import math
import torch
from torch import nn
from torch.nn import functional as F
from .pce import PriorConsistencyExtractor
from .spa import SpatialAttention
from .dsm import DualStreamMamba
from .dufb import DualGuidedUpsamplingFusionBlock


def conv_block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1),
                         nn.GroupNorm(math.gcd(cout, 8), cout), nn.GELU())


class MSSNet(nn.Module):
    def __init__(self, noise_channels: int, guide_channels: int, rank: int,
                 features: int = 64, d_state: int = 32, d_conv: int = 4,
                 expand: int = 2, alpha_hf: float = 0.5, alpha_flow: float = 0.3,
                 mamba_factory=None):
        super().__init__()
        self.guide_stem = conv_block(guide_channels, features)
        self.encoder = nn.ModuleList([nn.Sequential(nn.AvgPool2d(2), conv_block(features, features))
                                      for _ in range(5)])
        self.pce = PriorConsistencyExtractor(features, alpha_hf=alpha_hf, smooth_laplacian=False)

        for module in (self.pce.spatial_gate, self.pce.channel_gate[-1], self.pce.detail_projection):
            nn.init.zeros_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        with torch.no_grad():
            self.pce.spatial_gain.fill_(0.1)
            self.pce.channel_gain.fill_(0.1)
            self.pce.detail_gain.fill_(0.1)
        self.spa = SpatialAttention(features)
        self.dsm = DualStreamMamba(features, d_state, d_conv, expand, alpha_flow,
                                   mamba_factory=mamba_factory, use_local_embedding=False)
        self.decoder = nn.ModuleList([conv_block(features, features) for _ in range(5)])
        self.noise_stem = conv_block(noise_channels, features)
        self.fusion = nn.ModuleList([DualGuidedUpsamplingFusionBlock(features) for _ in range(5)])
        self.output = nn.Conv2d(features, rank, 1)

    def forward(self, guide: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        h, w = guide.shape[-2:]
        ph, pw = (-h) % 32, (-w) % 32
        g = self.guide_stem(F.pad(guide, (0, pw, 0, ph), mode='replicate'))
        skips = [g]
        for down in self.encoder:
            g = down(g)
            skips.append(g)
        encoded = g
        pce_feature, local = self.pce(encoded, return_local=True)
        g = self.dsm(self.spa(pce_feature), residual=encoded, local=local)
        x = self.noise_stem(noise)
        if x.shape[-2:] != g.shape[-2:]:
            raise ValueError('Noise grid must match the coarsest guidance scale.')
        for decoder, fusion, skip in zip(self.decoder, self.fusion, reversed(skips[:-1])):
            g = decoder(F.interpolate(g, size=skip.shape[-2:], mode='bilinear', align_corners=True) + skip)
            x = fusion(g, x)
        return self.output(x)[..., :h, :w]


def transfer_parameters(previous: nn.Module, current: nn.Module) -> None:
    old = previous.state_dict()
    new = current.state_dict()
    with torch.no_grad():
        for key, value in new.items():
            if key not in old:
                continue
            source = old[key]
            if value.shape == source.shape:
                value.copy_(source)
            elif key in {'guide_stem.0.weight', 'output.weight', 'output.bias'}:
                slices = tuple(slice(0, min(a, b)) for a, b in zip(value.shape, source.shape))
                value[slices].copy_(source[slices])
    current.load_state_dict(new)
