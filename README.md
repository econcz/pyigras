# pyigras 1.0.0 — Imputation-Initialized Generalized RAS

```bash
pip install pyigras
```

The package requires Python 3.11+, NumPy 2 and
[pytmpinvi](https://pypi.org/project/pytmpinvi/) 5.1.2 or later (imported as
`tmpinvi`), which pip installs. From a clone of the repository use
`python -m pip install .` and run the tests with
`python -m unittest discover -s tests -v`. Changes between versions are
listed in [CHANGELOG.md](https://github.com/econcz/pyigras/blob/main/CHANGELOG.md).
The same estimator is available for R ([rigras](https://github.com/econcz/rigras)),
Julia ([ImputedGRAS.jl](https://github.com/econcz/ImputedGRAS.jl)), MATLAB and
GNU Octave ([migras](https://github.com/econcz/migras)) and Stata
([igras](https://github.com/econcz/stata-igras)).

```python
import numpy as np
from igras import igras, gras

v = [[2.59, -2.53, 3.59], [np.nan, -4.91, np.nan]]
f = igras([8.9, -6.2], [5.4, -6, 3.3], v, r=1, alpha=1,
          gras_tolerance=1e-12, update=True)
print(f.x_seed)  # [[4, -1.21, 5], [1.1, -5, -2]]
print(f.x)       # [[4.4, -1, 5.5], [1, -5, -2.2]]
print(f.data, f.summary())
g = gras([[4, -1, 3], [1, -5, -2]], [13.75, -8.5], [8.5, -5.25, 2],
         tolerance=1e-12)
print(g.x, g.error)
```

`igras(b_row, b_col, ival=None, *, gras_tolerance=1e-10, gras_iterations=1000, ...)`
calls ordinary `tmpinvi` once. Pass named solver arguments as usual, including
`alpha=1` for L2, `reduced=(3, 3)` for blocks and `sweep_limit` for first-stage
sweeps. `preestimation(v)` may edit the prior in place, `ibounds` (static or a
function of that prior) overrides `bounds`, and `postestimation` receives the
seed model or each final `(model, index)`. Only the whole fitted `x` is balanced.
`fit`, `model`, `check`, `sweeps` and `converged` describe stage one; use
`summary(i=0)` for its first reduced block. The independent GRAS result is
`f.gras`. By default `data` copies `x`. `update=True` restores nonmissing
observations in `data` and can break its margins. Observations are soft.

`gras(seed, b_row, b_col, tolerance=1e-10, iterations=1000, *, bounds=None,
zero_diagonal=False)` works without a solve. Use a single `(low, high)` or
row-major pairs (`None` for open ends). Equal finite endpoints and
`zero_diagonal="exact"` are fixed; `True` on the estimator is a soft prior only.
Signed free cells retain their signs and zeros. The returned `GRASResult` has
`x`, `converged`, `iterations`, `seed_error`, `error`, `row_error`, `col_error`.
Stopping is checked at zero and after each row/column sweep.

**Pure GRAS.** To skip the imputation, pass `impute=False`:

```python
h = igras([13.75, -8.5], [8.5, -5.25, 2], [[4, -1, 3], [1, -5, -2]], impute=False)
print(h.x)  # [[8, -0.25, 6], [0.5, -5, -4]]
```

The first stage is not run, so `ival` must be complete and its zeros are
structural. Bounds and an exact zero diagonal still apply. Solver options,
hooks, `update` and a soft zero diagonal are errors, and `fit` is `None`. `gras()` does the same
and returns only the balancing result.

**Precision.** A row or column is accepted when its absolute gap is at most
`tolerance` times its scale: the largest of 1, the absolute target and the
largest absolute free cell of that row or column (fixed cells do not count).
The tolerance is therefore relative to the size of the cells, not of the total.
**A small net total of large cells can be missed completely or have the
opposite sign, even when the supplied table is returned unchanged.** With cells
near 1e6 and a target near 0, the gap can reach about 1e-4 at the default
`1e-10` and about 1 at `1e-6`. A `RuntimeWarning` is issued when a nonzero
target is missed by at least its own size. Check `row_error` and `col_error`,
the largest absolute gaps, against the precision you need in your units, and
tighten the tolerance if necessary.

A looser tolerance such as `1e-6` needs fewer sweeps and suits tables in which
such gaps are immaterial. Tolerances below about `1e-14` may be unattainable in
double precision and end in a convergence error. Slowly converging, nearly
decomposable tables may need a looser tolerance or a higher sweep limit.
`error` is the maximum of the individually scaled gaps; `seed_error` is the
same for the supplied seed, before fixed values are installed. The comparison
uses unrounded gaps and cutoffs; reported errors are rounded.

An exactly balanced margin has multiplier one. A sole free nonzero cell
receives the residual target directly; two opposite cells at zero net
share one scaled geometric mean. Negative targets use the reciprocal
multiplier so opposite margins round symmetrically. For subnormal cells
or a stalled table, GRAS can resolve successive singletons directly.
It accepts this shortcut only if all signs and both sets of margins
match exactly. Large sums and ratios use scaled arithmetic.

Use ungrouped equality margins, no `Z` or `symmetric`. Invalid inputs, replaced
cells, impossible support and final bound violations raise `IGRASInputError`;
numeric failure or exhaustion raises `FloatingPointError` or `RuntimeError`.
First-stage errors propagate. Balanced accounts do not imply predictive accuracy.
See [Temurshoev, Miller & Bouwmeester (2013)](https://doi.org/10.1080/09535314.2012.746645).
