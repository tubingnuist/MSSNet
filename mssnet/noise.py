import numpy as np


def add_measurement_noise(y: np.ndarray, kind: str = 'none', *, seed: int = 8888,
                          snr_db: float = 30.0, poisson_peak: float = 1000.0,
                          read_ratio: float = 0.005) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    if kind == 'none':
        return y.copy()
    rng = np.random.default_rng(seed)
    if kind == 'gaussian':
        sigma = np.sqrt(np.mean(y**2)) * 10**(-snr_db/20)
        return y + rng.normal(0, sigma, y.shape)
    peak = float(y.max())
    if peak <= 0:
        raise ValueError('Positive measurement maximum required for Poisson/read noise.')
    if kind == 'poisson':
        if poisson_peak <= 0 or np.any(y < 0):
            raise ValueError('Poisson noise requires a positive peak and nonnegative measurement.')
        return rng.poisson(y / peak * poisson_peak).astype(np.float64) * peak / poisson_peak
    if kind == 'read':
        if read_ratio < 0:
            raise ValueError('Read-noise ratio must be nonnegative.')
        return y + rng.normal(0, read_ratio*peak, y.shape)
    raise ValueError(f'Unknown noise type: {kind}')
