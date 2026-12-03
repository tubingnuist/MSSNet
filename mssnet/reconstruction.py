from dataclasses import dataclass
import logging
import math
import random
import time
from typing import Callable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .config import ReconstructionConfig
from .data import Scene
from .models.network import MSSNet, transfer_parameters
from .subspace import adaptive_swop_svd

LOGGER = logging.getLogger(__name__)


@dataclass
class StageResult:
    stage: int
    rank: int
    guide_channels: int
    updates: int
    learning_rate: float
    objective: float
    relative_residual: float
    stopped_early: bool
    elapsed_seconds: float


@dataclass
class ReconstructionResult:
    reconstruction: np.ndarray
    stages: list[StageResult]
    elapsed_seconds: float
    model: nn.Module
    basis: np.ndarray
    coefficients: np.ndarray


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _cube_tensor(x, device):
    return torch.as_tensor(np.ascontiguousarray(x.transpose(2, 0, 1)), dtype=torch.float32, device=device)[None]


def _cube_numpy(x):
    return x.detach().squeeze(0).permute(1, 2, 0).cpu().numpy().copy()


def _basis(x, cfg):
    clean = adaptive_swop_svd(x, cfg.patch_size, cfg.patch_stride,
                             cfg.energy_threshold, cfg.local_min_rank, cfg.local_max_rank)
    matrix = clean.transpose(2, 0, 1).reshape(clean.shape[-1], -1)
    u, _, _ = np.linalg.svd(matrix, full_matrices=False)
    return clean, u


def _lift(z, basis):
    return torch.matmul(z.permute(0,2,3,1), basis.T).permute(0,3,1,2)


def _residual(operator, x, y):
    return float(np.linalg.norm(operator.forward_numpy(x) - y) / max(np.linalg.norm(y), 1e-12))


def _finite_loss(loss, stage, update):
    if not torch.isfinite(loss).item():
        raise FloatingPointError(f'Nonfinite loss at stage {stage}, update {update}')


def _paper_model(c, rank, cfg, factory):
    return MSSNet(c, rank, rank, cfg.features, cfg.d_state, cfg.d_conv, cfg.expand,
                  cfg.alpha_hf, cfg.alpha_flow, mamba_factory=factory)


def _paper(scene, cfg, device, x, noise, callback, factory):
    operator = scene.operator.to(device)
    y = torch.as_tensor(scene.measurement, dtype=torch.float32, device=device)[None]
    clean, vectors = _basis(x, cfg)
    history = []
    model = optimizer = None
    previous_rank = None
    for t, (rank, budget) in enumerate(zip(cfg.ranks, cfg.budgets), 1):
        start = time.perf_counter()
        e = vectors[:, :rank]
        basis = torch.as_tensor(e, dtype=torch.float32, device=device)
        guide = _cube_tensor(clean @ e, device)
        if rank != previous_rank:
            updated = _paper_model(scene.operator.shape[-1], rank, cfg, factory).to(device)
            if model is not None:
                transfer_parameters(model, updated)
            model = updated

            optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, betas=(0.9, 0.999))
            previous_rank = rank
        lr = cfg.lr
        for group in optimizer.param_groups:
            group['lr'] = lr
        model.train()
        last = None
        stable = 0
        stopped = False
        for j in range(1, budget + 1):
            optimizer.zero_grad(set_to_none=True)
            z = model(guide, noise)
            hsi = _lift(z, basis)
            measurement_loss = F.l1_loss(operator(hsi), y)
            loss = measurement_loss + cfg.pce_weight * model.pce.auxiliary_loss
            _finite_loss(loss, t, j)
            current = float(loss.detach())
            loss.backward()
            optimizer.step()
            if last is not None and abs(current - last) / max(abs(last), 1e-12) < cfg.tolerance:
                stable += 1
            else:
                stable = 0
            last = current
            if j % cfg.log_every == 0:
                LOGGER.info('stage %02d/%02d rank=%d update=%d/%d loss=%.7g', t, cfg.stages, rank, j, budget, current)
            if cfg.early_stop and stable >= cfg.patience:
                stopped = j < budget
                break

        model.eval()
        with torch.no_grad():
            z = model(guide, noise)
            hsi = _lift(z, basis)
            current = float(F.l1_loss(operator(hsi), y) + cfg.pce_weight * model.pce.auxiliary_loss)
            x = _cube_numpy(hsi)
        record = StageResult(t, rank, rank, j, lr, current, _residual(operator, x, scene.measurement), stopped, time.perf_counter()-start)
        history.append(record)
        if callback is not None:
            callback(record, x.copy())
    return x, history, model, e.copy(), _cube_numpy(z)


def reconstruct(scene: Scene, config: ReconstructionConfig | None = None,
                device: str | torch.device = 'cuda',
                callback: Callable[[StageResult, np.ndarray], None] | None = None,
                *, mamba_factory=None) -> ReconstructionResult:
    start = time.perf_counter()
    cfg = config or ReconstructionConfig()
    scene.validate()
    if scene.initial is None:
        raise ValueError('An external GAP-TV estimate is required. See docs/GAP_TV.md.')
    device = torch.device(device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Activate your CUDA-enabled PyTorch/Mamba environment.')
    if mamba_factory is None:
        try:
            from mamba_ssm import Mamba
        except ImportError as exc:
            raise RuntimeError('mamba_ssm is required. Install a build matching your PyTorch/CUDA environment.') from exc
    h, w, c = scene.operator.shape
    if max(cfg.ranks) > min(c, h*w):
        raise ValueError('Global rank schedule exceeds the available spectral dimension.')
    if min(h, w) < cfg.patch_size:
        raise ValueError('Image is smaller than the SWOP-SVD patch size.')
    seed_everything(cfg.seed)
    x = scene.initial.copy()
    shape = (1, c, math.ceil(h/32), math.ceil(w/32))
    generator = torch.Generator(device=device).manual_seed(cfg.seed)
    noise = torch.randn(shape, generator=generator, device=device, dtype=torch.float32)
    result = _paper(scene, cfg, device, x, noise, callback, mamba_factory)
    return ReconstructionResult(result[0], result[1], time.perf_counter()-start,
                                result[2], result[3], result[4])
