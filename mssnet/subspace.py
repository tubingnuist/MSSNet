import numpy as np


def _choose_rank(singular_values, energy_threshold=0.95, min_rank=2, max_rank=15):
    s = np.asarray(singular_values)
    if s.ndim != 1 or s.size == 0:
        raise ValueError("singular_values must be a nonempty vector")
    energy = np.square(s.astype(np.float64))
    total = float(energy.sum())
    if total <= 0.0:
        candidate = min_rank
    else:
        candidate = int(np.searchsorted(np.cumsum(energy), energy_threshold * total, side="left") + 1)
    return int(np.clip(candidate, min_rank, min(max_rank, s.size)))


def adaptive_swop_svd(x, patch_size=8, stride=4, energy_threshold=0.95, min_rank=2, max_rank=15):
    x = np.asarray(x)
    if x.ndim != 3:
        raise ValueError("x must have shape [H, W, C]")
    height, width, channels = x.shape
    if height < patch_size or width < patch_size:
        raise ValueError("image must be at least patch_size in both spatial dimensions")
    if patch_size < 1 or stride < 1:
        raise ValueError("patch_size and stride must be positive")
    if stride > patch_size:
        raise ValueError("stride cannot exceed patch_size")
    if not (0.0 < energy_threshold <= 1.0):
        raise ValueError("energy_threshold must be in (0, 1]")
    if min_rank < 1 or max_rank < min_rank:
        raise ValueError("require 1 <= min_rank <= max_rank")

    result = np.zeros_like(x)
    weights = np.zeros((height, width, 1), dtype=np.float64)
    w = np.hanning(patch_size + 2)[1:-1]
    window = np.outer(w, w)[..., None]

    ys = list(range(0, height - patch_size + 1, stride))
    if ys[-1] + patch_size < height:
        ys.append(height - patch_size)
    xs = list(range(0, width - patch_size + 1, stride))
    if xs[-1] + patch_size < width:
        xs.append(width - patch_size)

    for top in ys:
        for left in xs:
            patch = x[top:top + patch_size, left:left + patch_size, :]
            matrix = patch.reshape(-1, channels).T
            u, s, _ = np.linalg.svd(matrix, full_matrices=False)
            rank = _choose_rank(s, energy_threshold, min_rank, max_rank)
            subspace = u[:, :rank]
            recovered = (subspace @ (subspace.T @ matrix)).T.reshape(patch_size, patch_size, channels)
            result[top:top + patch_size, left:left + patch_size, :] += recovered * window
            weights[top:top + patch_size, left:left + patch_size, :] += window

    return result / (weights + 1e-8)
