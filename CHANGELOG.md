# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- **Citation**: Zweckstetter & Bax, *JACS* 2000, **122**, 3791 was cited in the README, the theory page, `losses.py` and `train.py` as the basis for the Cα-only N-H proxy vectors. That paper is the PALES work on predicting steric alignment from molecular shape (confirmed via Crossref); it says nothing about deriving N-H vectors from Cα positions. The citation is removed and the proxy is now described as the heuristic it is.
- **Citation**: Oldfield & Hubbard, "Analysis of Cα geometry in protein structures", is *Proteins* **18**, 324-337 (1994), not *Proteins* **19**, 366.
- Removed the claim that d_max is specific to 600 MHz. A dipolar coupling constant depends only on the gyromagnetic ratios and r^-3, not on the spectrometer field. The docs now also note that the conventional ¹⁵N-¹H value is negative and that the positive default sign-flips the components `fit_saupe_tensor` returns.
- Corrected the description of the proxy vectors: they track the local chain direction and are not parallel to the amide N-H vector, and in β-strands the real N-H vectors alternate roughly perpendicular to the strand axis. Q-factors computed from proxy vectors are not comparable to literature values from true N-H vectors.
- `rcond` is the relative singular-value cutoff of the SVD solve, not "a ridge penalty for stability" as the theory page described it.
- Removed all claims that the steric clash loss and PBC support are "powered by `jax-md`". jax-md is not a dependency, is never imported, and PBC is implemented directly in JAX with the minimum-image convention. Dropped the leftover `jax_md.*` mypy override.

### Added
- Documented the rank-deficiency failure mode of the Saupe fit: fewer than five independent vector orientations (a collapsed or collinear Cα trace) makes the solve reproduce the data exactly, so `rdc_loss` returns ~0 with a zero gradient — a silent no-op rather than a good fit.
- Documented that the leading 1/2 in the steric loss cancels pair double-counting and does not halve the per-pair penalty.

## [0.1.4] - 2026-12-31

### Fixed
- On Python 3.14, NumPy 2.3.2 or later is now required. Older versions do not support Python 3.14 and can silently overwrite arrays that are still in use, giving wrong results ([numpy/numpy#28681](https://github.com/numpy/numpy/issues/28681)).

### Changed
- CI no longer tests NumPy 2.2.6 on Python 3.14, a combination NumPy does not support.

## [0.1.3] - 2026-06-30

### Added
- Property-based testing (Hypothesis) for steric clash and RDC losses to improve test robustness.
- Explicit zero-overlap edge case test for steric clash loss.
- Parametrization for NMR physics tests for better test isolation.

### Changed
- Replaced hardcoded package version in `__init__.py` with dynamic `importlib.metadata.version` resolution.
- Enhanced `test_integration.py` to explicitly assert that the training loop reduces loss during training.
- Strengthened periodic boundary condition (PBC) tests with exact analytical value assertions.
- Updated documentation links to point to the `elkins-lab` organization.
- Standardized PyPI and Codecov badges in the documentation.

### Fixed
- Forced JavaScript actions in CI to use Node.js 24 to resolve deprecation warnings.
- Fixed typos in `README.md` for consistency.
## [0.1.2] - 2026-06-07

### Changed
- Maintenance release: General updates, dependency pins, and CI/CD workflow improvements.
