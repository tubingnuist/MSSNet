from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from .operators import DDCASSIOperator


def load_array(path: str | Path, key: str | None = None, layout: str = 'hwc') -> np.ndarray:
    path = Path(path).expanduser().resolve(strict=True)
    if path.suffix.lower() == '.npy':
        array = np.load(path, allow_pickle=False)
    elif path.suffix.lower() == '.mat':
        try:
            data = loadmat(path)
            values = {k: v for k, v in data.items() if not k.startswith('__')}
            if key is None and len(values) == 1:
                key = next(iter(values))
            if key not in values:
                raise KeyError(f'{path}: key {key!r} not found; available: {list(values)}')
            array = values[key]
        except NotImplementedError:
            raise ValueError(f'{path}: MATLAB v7.3 is unsupported; export to v7 or .npy') from None
    else:
        raise ValueError(f'Unsupported input file: {path}; use MAT v7 or NPY')
    array = np.asarray(array)
    if layout == 'chw' and array.ndim == 3:
        array = array.transpose(1, 2, 0)
    if array.ndim not in (2, 3) or not (np.issubdtype(array.dtype, np.number) or np.issubdtype(array.dtype, np.bool_)) or np.iscomplexobj(array) or not np.isfinite(array).all():
        raise ValueError(f'{path}: expected finite real-valued 2D/3D array')
    return array.astype(np.float64, copy=False)


@dataclass
class Scene:
    name: str
    measurement: np.ndarray
    operator: DDCASSIOperator
    initial: np.ndarray | None = None
    reference: np.ndarray | None = None

    def validate(self):
        if self.measurement.shape != self.operator.measurement_shape or not np.isfinite(self.measurement).all():
            raise ValueError(f'{self.name}: measurement must have shape {self.operator.measurement_shape}')
        for name in ('initial', 'reference'):
            value = getattr(self, name)
            if value is not None and (value.shape != self.operator.shape or not np.isfinite(value).all()):
                raise ValueError(f'{self.name}: {name} must have shape {self.operator.shape}')
        return self
