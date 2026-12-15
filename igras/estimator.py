"""Impute once with stock TMPinvi and balance the whole fitted table."""
from copy import deepcopy

import numpy as np
from tmpinvi import tmpinvi

from .balance import IGRASInputError, _array, _targets, gras


class IGRASResult:
    """`fit` retains TMPinvi's model(s) and checks; `gras` describes `x`.

    `fit` and the fields taken from it are None after impute=False.
    """

    def __init__(self, fit, result, data, seed=None):
        self.fit, self.gras = fit, result
        self.x_seed = fit.x.copy() if fit is not None else seed
        self.x, self.data = result.x, data
        for name in ("full", "model", "replaced", "sweeps", "converged", "check"):
            setattr(self, name, None if fit is None else getattr(fit, name))

    def summary(self, i=None, display=False):
        """Report a seed model (block i, zero-based) and whole-table balance."""
        g = self.gras
        first = ("Supplied table (no imputation)" if self.fit is None else
                 f"TMPinvi (before balancing)\n{self.fit.summary(i=i)}")
        text = (f"{first}\n"
                f"GRAS: {g.iterations} sweeps; scaled error {g.seed_error:g} "
                f"-> {g.error:g}; absolute row/column gaps {g.row_error:g}, "
                f"{g.col_error:g}")
        if display:
            print(text)
        return text


def igras(b_row, b_col, ival=None, *, ibounds=None, bounds=None,
          preestimation=None, postestimation=None, update=False,
          zero_diagonal=False, gras_tolerance=1e-10, gras_iterations=1000,
          impute=True, **options):
    """Estimate a full or reduced TMPinvi seed, then balance it once.

    Pass ordinary solver options (e.g. r, alpha, reduced) by keyword.
    NaN denotes unknown prior cells. update restores observed cells in
    result.data only; result.x always contains the balanced matrix.
    Callable ibounds runs after preestimation, as in tmpinvi. Grouping,
    slack margins, Z and symmetric are incompatible with this operation.

    impute=False skips TMPinvi and balances ival itself (pure GRAS). ival
    must then be complete, and its zeros are structural. Bounds and
    zero_diagonal='exact' still apply; solver options, hooks, update and
    the soft zero_diagonal=True belong to the first stage and are errors.
    """
    r, c = _targets(b_row, b_col, gras_tolerance, gras_iterations)
    if not isinstance(impute, (bool, np.bool_)):
        raise IGRASInputError("impute must be True or False")
    if not impute:
        if (options or preestimation is not None or postestimation is not None
                or update or (zero_diagonal is not False and zero_diagonal != "exact")):
            raise IGRASInputError("impute=False accepts no solver options, hooks, "
                                  "update or soft zero_diagonal")
        seed = _array(ival, "with impute=False, ival").copy()
        limits = bounds if ibounds is None else ibounds
        if callable(limits):
            limits = limits(seed.copy())
        result = gras(seed, r, c, gras_tolerance, gras_iterations, bounds=limits,
                      zero_diagonal=zero_diagonal)
        return IGRASResult(None, result, result.x.copy(), seed)
    if (options.get("i", 1) != 1 or options.get("j", 1) != 1
            or options.get("symmetric", False) or options.get("Z") is not None
            or (options.get("S") is not None and np.any(options["S"]))):
        raise IGRASInputError("require ungrouped equality margins without Z or symmetric")
    prior = limits = None

    def resolve(values):
        nonlocal prior, limits
        effective = bounds if ibounds is None else ibounds
        if callable(ibounds):
            effective = ibounds(values)
        prior = None if values is None else values.copy()
        limits = deepcopy(effective)
        return effective

    fit = tmpinvi(b_row=r, b_col=c, ival=ival, ibounds=resolve,
                  preestimation=preestimation, postestimation=postestimation,
                  update=update, zero_diagonal=zero_diagonal, **options)
    if np.any(fit.replaced):
        raise IGRASInputError("cannot balance a fit with replaced cells")
    result = gras(fit.x, r, c, gras_tolerance, gras_iterations, bounds=limits,
                  zero_diagonal="exact" if zero_diagonal == "exact" else False)
    data = result.x.copy()
    if update and prior is not None:
        np.copyto(data, prior, where=~np.isnan(prior))
    return IGRASResult(fit, result, data)
