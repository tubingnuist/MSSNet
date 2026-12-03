import numpy as np
import torch
from torch import nn


class DDCASSIOperator(nn.Module):
    def __init__(self, mask: np.ndarray, shape: tuple[int, int, int]):
        super().__init__()
        self.shape = tuple(map(int, shape))
        if len(self.shape) != 3 or min(self.shape) < 1:
            raise ValueError('Cube shape must be (H, W, C), all positive.')
        self.measurement_shape = self.shape[:2]
        self.architecture = 'dd'
        mask = np.asarray(mask, dtype=np.float64)
        if mask.shape != self.shape:
            raise ValueError(f'DD-CASSI needs an effective HWC mask of shape {self.shape}; got {mask.shape}. No shifted SD mask or automatic 2D tiling.')
        if not np.isfinite(mask).all() or np.any(mask < 0) or np.any(mask > 1):
            raise ValueError('Effective mask values must be finite and in [0,1].')
        if self.shape[-1] > 1 and np.all(mask == mask[..., :1]):
            raise ValueError('All spectral masks are identical. Supply a band-dependent effective DD mask.')
        self.mask_numpy = np.ascontiguousarray(mask.copy())
        self.register_buffer('mask', torch.from_numpy(mask.transpose(2, 0, 1).copy()).float()[None])

    def forward_numpy(self, x):
        if x.shape != self.shape:
            raise ValueError(f'Expected HWC cube {self.shape}, got {x.shape}.')
        return np.sum(x * self.mask_numpy, axis=-1)

    def adjoint_numpy(self, y):
        if y.shape != self.measurement_shape:
            raise ValueError(f'Expected measurement {self.measurement_shape}, got {y.shape}.')
        return y[..., None] * self.mask_numpy

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w, c = self.shape
        if x.ndim != 4 or x.shape[1:] != (c, h, w):
            raise ValueError(f'Expected NCHW cube (*,{c},{h},{w}), got {tuple(x.shape)}')
        return (x * self.mask).sum(dim=1)

    def adjoint(self, y: torch.Tensor) -> torch.Tensor:
        if y.ndim != 3 or tuple(y.shape[-2:]) != self.measurement_shape:
            raise ValueError('Expected NHW measurement.')
        return y[:, None] * self.mask

    def diagonal_numpy(self):
        diagonal = np.sum(self.mask_numpy**2, axis=-1)
        return np.where(diagonal > 0, diagonal, 1.0)
