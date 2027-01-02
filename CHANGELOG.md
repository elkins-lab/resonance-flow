# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2027-01-02

### Security
- Cleared 56 further advisories on `filelock` and `virtualenv` by dropping Python 3.10 (see **Removed**). A 3.10 resolution branch can only pin `filelock` 4.1.0, since every patched release (>= 4.2.1) requires Python >= 3.11; with 3.10 gone the lock resolves entirely to patched versions.
- Relocked `uv.lock` to clear seven Dependabot advisories: certifi 2026.6.17 → 2026.11.20 (critical, GHSA-6q48-6c7w-9gw2), urllib3 2.7.0 → 2.8.1 (GHSA-8988-9cw3-xx77, GHSA-vxq7-64xx-v4gw, GHSA-gh4c-6fx4-qh6g), msgpack 1.2.1 → 1.2.4 (GHSA-j586-36cw-2gc2), mkdocs-material 9.7.6 → 9.8.3 (GHSA-xvg9-69gf-fjrf) and pymdown-extensions 11.0 → 14.1 (GHSA-gm37-52c6-37mw). All are development and documentation dependencies; none ship in the installed package.
- mkdocstrings 1.0.4 → 1.0.8 and mkdocstrings-python 2.0.5 → 2.0.12, required by the pymdown-extensions upgrade: pymdown-extensions 14 changed `Highlight.__init__`, which breaks the docs build on older mkdocstrings.

### Removed
- **Support for Python 3.10.** `requires-python` is now `>=3.11`, and the 3.10 trove classifier and CI legs are gone. The dev and docs toolchain has no patched release that still supports 3.10 — every `filelock` >= 4.2.1 requires >= 3.11 — so keeping 3.10 meant either shipping known-vulnerable dev dependencies or maintaining a lockfile that did not cover the advertised range. Users on 3.10 can continue to install 0.1.4; pip will not offer them later releases.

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
- **Citation**: Zweckstetter & Bax, *JACS* 2000, **122**, 3791 was cited in the README, the theory page, `losses.py` and `train.py` as the basis for the Cα-only N-H proxy vectors. That paper is the PALES work on predicting steric alignment from molecular shape (confirmed via Crossref); it says nothing about deriving N-H vectors from Cα positions. The citation is removed and the proxy is now described as the heuristic it is.
- **Citation**: Oldfield & Hubbard, "Analysis of Cα geometry in protein structures", is *Proteins* **18**, 324-337 (1994), not *Proteins* **19**, 366.
- Removed the claim that d_max is specific to 600 MHz. A dipolar coupling constant depends only on the gyromagnetic ratios and r^-3, not on the spectrometer field. The docs now also note that the conventional ¹⁵N-¹H value is negative and that the positive default sign-flips the components `fit_saupe_tensor` returns.
- Corrected the description of the proxy vectors: they track the local chain direction and are not parallel to the amide N-H vector, and in β-strands the real N-H vectors alternate roughly perpendicular to the strand axis. Q-factors computed from proxy vectors are not comparable to literature values from true N-H vectors.
- `rcond` is the relative singular-value cutoff of the SVD solve, not "a ridge penalty for stability" as the theory page described it.
- Removed all claims that the steric clash loss and PBC support are "powered by `jax-md`". jax-md is not a dependency, is never imported, and PBC is implemented directly in JAX with the minimum-image convention. Dropped the leftover `jax_md.*` mypy override.

### Added
- Trove classifiers for Python 3.13 and 3.14, both already tested in CI.
- `build` and `twine` in the `dev` extra — `publish.sh` needs both.
- Documented the rank-deficiency failure mode of the Saupe fit: fewer than five independent vector orientations (a collapsed or collinear Cα trace) makes the solve reproduce the data exactly, so `rdc_loss` returns ~0 with a zero gradient — a silent no-op rather than a good fit.
- Documented that the leading 1/2 in the steric loss cancels pair double-counting and does not halve the per-pair penalty.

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
