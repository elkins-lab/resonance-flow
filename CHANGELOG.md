# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
