import argparse
from pathlib import Path
import numpy as np
from scipy.io import savemat
from mssnet.masks import effective_mask_from_aperture
from mssnet.operators import DDCASSIOperator


def main():
    p = argparse.ArgumentParser(description='Create deterministic synthetic DD-CASSI inputs for interface smoke testing only.')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(8888)
    h = w = 64
    c = 31
    yy, xx = np.mgrid[0:1:complex(h), 0:1:complex(w)]
    spectral = np.linspace(0, 1, c)
    x = (0.15 + 0.35*xx[..., None]*(1-spectral) + 0.3*yy[..., None]*spectral + 0.15*np.sin(2*np.pi*xx[..., None]*spectral)**2)

    offsets = list(range(c))
    aperture = rng.random((h, w+max(offsets))) < 0.5
    mask = effective_mask_from_aperture(aperture, w, offsets)
    op = DDCASSIOperator(mask, x.shape)
    savemat(a.output/'scene1.mat', {'img':x.astype(np.float32)})
    savemat(a.output/'mask_dd.mat', {'mask':mask.astype(np.float32)})
    savemat(a.output/'measurement.mat', {'measurement':op.forward_numpy(x).astype(np.float32)})
    print('Synthetic demo only; not a CAVE benchmark or the manuscript mask.')


if __name__ == '__main__':
    main()
