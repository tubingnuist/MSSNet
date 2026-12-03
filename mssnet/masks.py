import numpy as np


def effective_mask_from_aperture(aperture: np.ndarray, width: int,
                                 offsets: list[int] | tuple[int, ...]) -> np.ndarray:
    aperture = np.asarray(aperture)
    if aperture.ndim != 2 or not np.isfinite(aperture).all():
        raise ValueError('Aperture must be a finite 2-D array.')
    if np.any((aperture < 0) | (aperture > 1)):
        raise ValueError('Aperture transmittance must be in [0,1].')
    if width < 1 or not offsets or any(k < 0 or k + width > aperture.shape[1] for k in offsets):
        raise ValueError('All band windows must lie inside the extended aperture.')
    return np.stack([aperture[:, k:k+width] for k in offsets], axis=-1)
