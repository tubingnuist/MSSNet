# Input files and paths

The repository does not impose a `data/` or `initial/` directory. Keep files anywhere accessible to Python and specify their paths at runtime. Absolute paths are recommended; relative paths are interpreted from the current working directory.

## Single-scene inputs

| Argument | Meaning |
|---|---|
| `--reference PATH` | Reference HSI for simulation, or optional evaluation in real mode |
| `--mask PATH` | Effective DD-CASSI mask |
| `--initial PATH` | External GAP-TV estimate, required |
| `--measurement PATH` | Acquired 2-D measurement, required in real mode |
| `--output-dir PATH` | Output location |

MAT files may contain arbitrary variable names. Specify `--reference-key`, `--mask-key`, `--initial-key`, or `--measurement-key` as appropriate. When a MAT file has exactly one array, the key can be inferred. For NPY files, no key is needed. Export MATLAB v7.3/HDF5 files to MAT v7 or NPY before use. HWC is the default cube layout; CHW is supported via the layout options listed by `python reconstruct.py --help`.

## Batch inputs

Choose any reference directory and any initialization directory, even on different drives. Supply `--data-dir PATH` and `--initial-dir PATH`. Select scene identifiers with `--scenes`. The default filename patterns are `{scene}.mat` and `{scene}_gap.mat`; override them with `--scene-pattern` and `--initial-pattern` if your files use different names. Quote patterns in shell commands. For example, scene `flowers` with patterns `cube_{scene}.mat` and `prior_{scene}.mat` resolves to `cube_flowers.mat` and `prior_flowers.mat` in the two supplied directories.

## Effective DD mask

The mask is a band-dependent HWC array in [0, 1], not an SD-CASSI shifted detector mask. Do not simply duplicate a 2-D aperture across all bands. If a calibrated effective mask is already available, supply it directly. For an extended aperture with known integer column offsets, the optional helper `prepare_mask.py` crops the corresponding valid window for each band:

```bash
python prepare_mask.py \
  --aperture /path/to/aperture.mat --key aperture \
  --width 512 --offsets $(cat /path/to/calibrated_offsets.txt) \
  --output /path/to/effective_mask.mat
```

The offsets must come from the actual optical model or calibration, be in spectral order, and define windows entirely inside the aperture. For CAVE there should be 31 offsets. The helper saves the mask under `mask` and the offsets separately; specify `--mask-key mask` when loading. Other optical geometries require an externally calibrated mask.

## Input preparation prompt

> Organize the reference HSI, calibrated effective DD-CASSI mask, measured or simulated 2-D image, and external GAP-TV estimate for a reconstruction experiment. Keep the original files in user-selected directories. Check that the cubes and mask share the same HWC dimensions and band order, that the reference and mask are in [0, 1], and that the initializer comes from the same measurement. Record the exact paths, MAT variable names, scene identifiers, filename patterns, and normalization/noise settings. Produce a command using explicit MSSNet input arguments; do not copy or rename files into a hard-coded repository layout.

Use `--validate-only` with your intended reconstruction command to check inputs before launching the optimizer. This checks shapes and file availability, but cannot establish that the external estimate was generated from the correct measurement; that provenance must be maintained by the experimenter.
