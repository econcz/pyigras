# Changelog

All notable changes to this project are documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/).


## [1.0.2] – 2026-12-15

### Changed

- Documentation: the README follows the layout of the sibling packages, with a plain-language account of imputation and GRAS, a worked example, runnable examples with their output, a user reference, a table of messages and the limitations. Docstrings follow the NumPy style and include doctested examples.
- Layout: code lines are wrapped at 79 columns; comments use US English.
- The PyPI workflow publishes through a trusted publisher in the `pypi` environment.
- Numerical results are unchanged: the same inputs return the same tables, diagnostics and messages as in 1.0.0.

## [1.0.0] – 2026-12-15

### Added

- `igras()`: Imputation-Initialized Generalized RAS. One ordinary `tmpinvi()` fit (pytmpinvi 5.1.2 or later) of the complete table, followed by one native generalized RAS balancing of the fitted table to the row and column totals (Temurshoev, Miller and Bouwmeester, 2013). The diagnostics of the first stage are kept unchanged; `update=True` restores the observed cells in `data` only.
- `impute=False` in `igras` skips the first stage and balances a complete table directly (pure GRAS).
- `gras()`: standalone signed balancing of a complete table, with optional bounds, fixed cells and an exact zero diagonal.
- Stopping is tested at zero and after every completed sweep on the unrounded gaps: each absolute row and column gap must not exceed `tolerance` times the largest of 1, the absolute target and the largest absolute free cell of that row or column, so the tolerance is relative to the size of the cells. A small net total of large cells can be missed; a warning is issued when a nonzero target is missed by at least its own size. The default tolerance is 1e-10 and the default limit is 1000 sweeps. Structural zeros, the signs of free cells, fixed cells and final bounds are enforced; invalid inputs, impossible support, numeric failure and exhausted sweeps are reported as errors, never as a returned table.
- Rounding safeguards of the balancer: one scaled geometric mean for two opposite cells at zero net, the reciprocal multiplier for negative targets, scaled sums and ratios near the limits of double precision, and an exact resolution of successive singleton rows and columns that is accepted only if all signs and both sets of margins match exactly.
