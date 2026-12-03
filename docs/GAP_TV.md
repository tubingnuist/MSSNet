# External GAP-TV initialization

MSSNet takes a coarse hyperspectral reconstruction as an input. This release does not include or execute a GAP-TV solver. Prepare the estimate using your existing GAP-TV implementation, then supply its output to MSSNet. Use the original experiment's solver and parameters when reproducing reported results.

## Input contract

For DD-CASSI, let `Phi` be the effective HWC mask and `Y` the 2-D measurement. The ideal forward and adjoint operators are

$$
\mathcal A(X)=\sum_{l=1}^{C}\Phi_l\odot X_l,\qquad
[\mathcal A^*(Y)]_l=\Phi_l\odot Y.
$$

For CAVE, the mask and reconstructed cube have shape 512 × 512 × 31 and the measurement has shape 512 × 512. The GAP-TV estimate must be derived from the **same** measurement, effective mask, spectral ordering, and intensity scale as the MSSNet run. If measurement noise is simulated, use the identical noise realization. No reference HSI should be used by the initialization solver.

## External implementation prompt

> Implement a standalone GAP-TV initializer for ideal dual-disperser CASSI. Accept explicit paths and variable names for the 2-D measurement and band-dependent HWC effective mask. Validate their dimensions and finite values. Use the DD-CASSI forward operator A(X) = sum(Phi * X, spectral axis) and adjoint A*(Y) = Phi * Y[..., None], without SD-CASSI detector-plane shifts. Form D = sum(Phi**2, spectral axis), with safe handling of zero entries. Initialize X with A*(Y / D_safe). Alternate a measurement projection X <- X + A*((Y - A(X)) / D_safe) and TV denoising of the spectral cube. Expose the TV solver, regularization weight, iteration budget, and stopping settings as explicit options; use the settings of the intended experiment. Do not use the ground-truth cube, silently change the measurement scale, or assume fixed directories. Save the final finite HWC estimate as float32 in a MAT file under the key `coarse` or as an NPY file. Report the shape, measurement residual, and output path.

This brief describes a generic GAP-TV initialization procedure, not a claim that a particular TV implementation or parameter set reproduces the manuscript. The exact original GAP-TV settings and input estimates were not supplied with this release.

## Import into MSSNet

For a single scene, provide `--initial /your/path/estimate.mat --initial-key coarse`. For batch processing, provide `--initial-dir /your/chosen/directory --initial-pattern 'prior_{scene}.mat' --initial-key coarse`.

The initializer is mandatory. MSSNet reports an input error if it is missing or its shape does not match the effective mask. The supplied estimate is passed directly to SWOP-SVD; no fallback initialization is performed.
