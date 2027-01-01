# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- **Packaging**: the build backend now requires `setuptools>=77`. The project uses a PEP 639 SPDX `license = "MIT"` string, which setuptools 61–76 rejects with a configuration error, so the declared `setuptools>=61.0` floor could not build the package.
- The README and docs quick-start snippets now run as written: `jax` is imported where it is used, `rdc_q_free` is imported before use, and the NOE example no longer indexes past the end of its coordinate array (JAX silently clamps such indices).
- The README's training-demo output is now the actual output of `main()` instead of invented numbers that suggested convergence to ~0.
- Removed the documentation link to the non-existent `docs/api/train.md`, and pointed the development clone URL at the `elkins-lab` organization.
- All four tutorial Colab badges pointed at `github/elkins/...` and were dead; they now point at `elkins-lab`.
- The tutorials that `import py3Dmol` now install it in their Colab setup cell; the unused `diff-biophys` and `biotite` installs were dropped.
- `self_correction_demo.ipynb` used all-zero RDCs, which made the Saupe fit trivial and the RDC loss an exact no-op with zero gradient. It now fits synthetic RDCs back-calculated from an ideal α-helix.
- `biophysical_constraints.ipynb` plotted a hand-derived steric curve that was a factor of two shallower than the implemented per-pair penalty; it now evaluates the loss function itself.
- Removed a stray module-level `...` in `resonance_flow/train.py`.
- `tests/` is now a package, so the `tests.*` mypy override (`disallow_untyped_defs = false`) actually applies; previously it silently matched nothing.

### Added
- CI now tests Python 3.10, which `requires-python` has always advertised but the matrix never covered.
- Trove classifiers for Python 3.13 and 3.14, both already tested in CI.
- `build` and `twine` in the `dev` extra — `publish.sh` needs both.

### Changed
- CI reports the resolved NumPy and JAX versions, so each matrix leg shows what it actually tested (installing the project resolves JAX, which can replace the pinned NumPy).
- Removed the Hugging Face cache steps from CI; the project has no Hugging Face dependency.
- Dropped the unused `scripts.*` and `examples.*` mypy overrides.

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
