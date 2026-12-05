"""Explicit, single-dataset MAT configuration and validation."""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from scipy.io import loadmat

@dataclass(frozen=True)
class DatasetConfig:
    root: Path
    scenes: tuple[str, ...]
    step: int = 2
    mask: str = 'mask_3d_shift.mat'
    mask_key: str = 'mask_3d_shift'
    scene_pattern: str = '{scene}.mat'
    gap_pattern: str = '{scene}_gap.mat'
    reference_key: str = 'img'
    gap_key: str = '{scene}'

    @classmethod
    def read(cls, path, scenes=None):
        path = Path(path).resolve()
        values = json.loads(path.read_text(encoding='utf-8'))
        values['root'] = (path.parent / values['root']).resolve()
        values['scenes'] = tuple(scenes if scenes is not None else values['scenes'])
        if not values['scenes'] or any(not s or Path(s).name != s or s in ('.','..') for s in values['scenes']):
            raise ValueError('Provide at least one valid scene name.')
        return cls(**values)


def load_scene(config, scene):
    def read(filename, key):
        path = config.root / filename
        values = loadmat(path)
        if key not in values:
            raise KeyError(f'{path}: missing MAT variable {key!r}')
        array = values[key]
        if not np.isrealobj(array) or not np.isfinite(array).all():
            raise ValueError(f'{path}: expected finite real-valued array')
        return array
    truth = read(config.scene_pattern.format(scene=scene), config.reference_key)
    gap = read(config.gap_pattern.format(scene=scene), config.gap_key.format(scene=scene))
    mask = read(config.mask, config.mask_key)
    if truth.ndim != 3:
        raise ValueError('Ground truth must have HWC layout')
    h,w,c = truth.shape
    if c != 28 or min(h,w) < 64 or h % 32 or w % 32:
        raise ValueError('Round08 requires 28 bands and spatial dimensions divisible by 32, at least 64')
    if config.step <= 0 or gap.shape != truth.shape or mask.shape != (h,w+config.step*(c-1),c):
        raise ValueError(f'Incompatible truth/GAP/shifted mask: {truth.shape}, {gap.shape}, {mask.shape}')
    if truth.max() <= 0:
        raise ValueError('Ground truth maximum must be positive')
    return truth / truth.max(), gap, mask
