import argparse
from pathlib import Path
import numpy as np
from scipy.io import savemat
from mssnet.data import load_array
from mssnet.masks import effective_mask_from_aperture
from mssnet.operators import DDCASSIOperator


def main():
    p = argparse.ArgumentParser(description='Build an effective DD mask from an extended aperture and known offsets.')
    p.add_argument('--aperture', type=Path, required=True)
    p.add_argument('--key', default=None)
    p.add_argument('--width', type=int, required=True)
    p.add_argument('--offsets', type=int, nargs='+', required=True,
                   help='Absolute column offsets in spectral-band order, from your optical calibration or simulation model')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    aperture = load_array(a.aperture, a.key)
    mask = effective_mask_from_aperture(aperture, a.width, a.offsets)
    DDCASSIOperator(mask, mask.shape)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    savemat(a.output, {'mask':mask.astype(np.float32), 'offsets':np.array(a.offsets)})
    print(f'Saved {a.output}: {mask.shape}, transmission={mask.mean():.4f}')


if __name__ == '__main__':
    main()
