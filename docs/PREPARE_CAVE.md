# CAVE data preparation

The reconstruction package expects a spectral cube rather than the original collection of band images. Perform this conversion outside the repository. There is no bundled CAVE conversion script and no required output directory.

## Required output

- One 512 × 512 × 31 array per CAVE scene, in HWC order.
- Preserve the original spectral-band order (typically filenames ending in `_01.png` through `_31.png`). Do not include RGB preview images.
- Store finite `float32` values in [0, 1]. Use the intensity scale appropriate to the source images and the experimental normalization protocol. For example, divide unsigned 16-bit intensities by 65535, or 8-bit intensities by 255, when that is the intended normalization. Do not normalize each band independently.
- Save as a non-v7.3 MAT file with variable `img`, or as an NPY file. Choose any filename and location.
- Keep the scene identities, band order, and normalization identical to those used when preparing the corresponding mask and GAP-TV estimate.

## External preprocessing prompt

The following brief can be used to implement a standalone conversion tool outside this repository:

> Write a Python command-line tool to convert one or more CAVE scenes into hyperspectral cubes. Accept explicit input and output paths and an intensity divisor; do not hard-code directories. Read the 31 spectral grayscale PNGs, identify band numbers from filename suffixes, reject missing or duplicate bands, and verify each image is 512 × 512. Ignore RGB preview files. Stack the bands in ascending order on the final axis, convert to float32, and apply a common intensity divisor consistent with the source data. Validate finite values in [0, 1]. Export a MATLAB-compatible MAT file with key `img`, or an NPY file. Report the scene name, shape, intensity range, and output path. Do not alter the band order or use per-band normalization.

Pass the resulting file to `--reference /your/path/cube.mat --reference-key img`. For a batch, use `--data-dir` and a matching `--scene-pattern` as described in [Data inputs](DATA_INPUTS.md).
