from dataclasses import dataclass, asdict, fields
from pathlib import Path
import json


@dataclass(frozen=True)
class ReconstructionConfig:
    stages: int = 15
    ranks: tuple[int, ...] = (7, 7, 7, 7, 10, 10, 10, 10, 13, 13, 13, 13, 16, 16, 16)
    budgets: tuple[int, ...] = (1000,) + (1400,) * 7 + (1800,) * 7
    lr: float = 0.005
    d_state: int = 32
    d_conv: int = 4
    expand: int = 2
    features: int = 64
    seed: int = 8888
    alpha_hf: float = 0.5
    alpha_flow: float = 0.3
    pce_weight: float = 0.3
    patch_size: int = 8
    patch_stride: int = 4
    energy_threshold: float = 0.95
    local_min_rank: int = 2
    local_max_rank: int = 15
    early_stop: bool = True
    tolerance: float = 1e-4
    patience: int = 50
    log_every: int = 100

    def __post_init__(self):
        if self.stages < 1 or len(self.ranks) != self.stages or len(self.budgets) != self.stages:
            raise ValueError('ranks and budgets must each contain stages entries')
        if any(r < 1 for r in self.ranks) or any(b < 1 for b in self.budgets):
            raise ValueError('ranks and budgets must be positive')
        if any(a > b for a, b in zip(self.ranks, self.ranks[1:])):
            raise ValueError('ranks must be nondecreasing')
        if min(self.lr, self.tolerance) <= 0 or min(self.d_state, self.d_conv, self.expand, self.features, self.patience, self.log_every) < 1:
            raise ValueError('invalid optimization or network configuration')
        if self.features < 2 or self.pce_weight < 0 or not 0 < self.energy_threshold <= 1:
            raise ValueError('invalid feature or loss configuration')
        if not 1 <= self.patch_stride <= self.patch_size or not 1 <= self.local_min_rank <= self.local_max_rank:
            raise ValueError('invalid SWOP-SVD configuration')

    @classmethod
    def from_json(cls, path: str | Path):
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f'Unknown configuration keys: {sorted(unknown)}')
        for key in ('ranks', 'budgets'):
            if key in data:
                data[key] = tuple(data[key])
        return cls(**data)

    def as_dict(self):
        return asdict(self)
