import numpy as np
from skimage.metrics import structural_similarity


def evaluate(reference: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    ref = np.asarray(reference, dtype=np.float64)
    pred = np.asarray(prediction, dtype=np.float64)
    if ref.shape != pred.shape or ref.ndim != 3:
        raise ValueError('Metrics require matching HWC cubes.')
    mse = np.mean((ref-pred)**2, axis=(0,1))
    psnr = float(np.mean(-10*np.log10(np.maximum(mse, 1e-20))))
    win = min(7, ref.shape[0], ref.shape[1]); win -= (win+1)%2
    if win < 3:
        raise ValueError('SSIM requires spatial dimensions >= 3.')
    ssim = float(np.mean([structural_similarity(ref[...,k], pred[...,k], data_range=1.0, win_size=win)
                          for k in range(ref.shape[-1])]))
    denom = np.linalg.norm(ref, axis=-1)*np.linalg.norm(pred, axis=-1)
    valid = denom > 1e-12
    cosine = np.sum(ref*pred, axis=-1)[valid]/denom[valid]
    sam = float(np.mean(np.degrees(np.arccos(np.clip(cosine,-1,1))))) if valid.any() else float('nan')
    means = ref.mean(axis=(0,1))
    ergas = float(100*np.sqrt(np.mean(mse/np.maximum(means**2,1e-12))))
    return {'psnr_db':psnr, 'ssim':ssim, 'sam_deg':sam, 'ergas':ergas}
