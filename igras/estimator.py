"""Imputation-Initialized Generalized RAS (iGRAS).

Stage one fits the complete table once with ordinary TMPinvi; stage two
balances the whole fitted table to the row and column totals with GRAS.
"""
from copy import deepcopy

import numpy as np
from tmpinvi import tmpinvi

from .balance import IGRASInputError, _array, _targets, gras
from .reconcile import _reconcile


class IGRASResult:
    """Result of :func:`igras`.

    Attributes
    ----------
    fit : TMPinvi result or None
        The stage-one fit, unchanged (None after ``impute=False``).
    gras : GRASResult
        The stage-two balancing of the whole table.
    x_seed : np.ndarray
        Table passed to GRAS: the TMPinvi estimate, or ``ival`` after
        ``impute=False``. With the arguments of version 2.0 it is the
        completed older table.
    x : np.ndarray
        Balanced table; its rows and columns meet the targets. With the
        arguments of version 2.0 it is the final table, after the
        subtotals and bounds.
    data : np.ndarray
        Completed data: a copy of ``x``, or with ``update=True`` the
        observed cells of ``ival`` restored (margins may then fail).
    full, model, replaced, sweeps, converged, check
        Copied from ``fit``; they describe stage one (None after
        ``impute=False``).
    se, lower, upper : np.ndarray or None
        Standard errors and intervals of the cells; NaN for a cell at a
        limit and without earlier tables. None if no argument of version
        2.0 was used.
    reconcile : Reconciliation or None
        What was done to the totals and subtotals, and what was learned
        from the earlier tables. None if no argument of version 2.0 was
        used.
    """

    def __init__(self, fit, result, data, seed=None, *, x=None, se=None,
                 lower=None, upper=None, reconcile=None):
        self.fit, self.gras = fit, result
        self.x_seed = seed if fit is None or seed is not None else fit.x.copy()
        self.x, self.data = result.x if x is None else x, data
        self.se, self.lower, self.upper = se, lower, upper
        self.reconcile = reconcile
        for name in ("full", "model", "replaced", "sweeps", "converged",
                     "check"):
            setattr(self, name, None if fit is None else getattr(fit, name))

    def summary(self, i=None, display=False):
        """Describe both stages.

        Parameters
        ----------
        i : int, optional
            Zero-based block of a reduced TMPinvi fit to report.
        display : bool, default = False
            Print the text as well as returning it.

        Returns
        -------
        str
            The TMPinvi summary (or a note that no imputation was run)
            followed by one line on the GRAS step. With the arguments of
            version 2.0: the reconciliation of the totals and subtotals.
        """
        if self.reconcile is not None:
            text = self.reconcile.summary()
            if display:
                print(text)
            return text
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


def _ungrouped(options):
    if (options.get("i", 1) != 1 or options.get("j", 1) != 1
            or options.get("symmetric", False) or options.get("Z") is not None
            or (options.get("S") is not None and np.any(options["S"]))):
        raise IGRASInputError(
            "require ungrouped equality margins without Z or symmetric")


def igras(b_row, b_col, ival=None, *, ibounds=None, bounds=None,
          preestimation=None, postestimation=None, update=False,
          zero_diagonal=False, gras_tolerance=1e-10, gras_iterations=1000,
          impute=True, a_row=None, a_col=None, se_row=None, se_col=None,
          b_sub=None, se_sub=None, sub=None, history=None, reports="huber",
          conflict="error", level=0.95, **options):
    """Impute a table with TMPinvi, then balance it with GRAS.

    Stage one calls ordinary ``tmpinvi`` once to estimate every cell of
    the table from the totals and any known cells. Stage two balances
    the whole fitted table, ``x_seed``, so that each row and column meets
    its target exactly up to the tolerance, keeping zeros, signs, fixed
    cells and bounds.

    Parameters
    ----------
    b_row : array_like, shape (m,)
        Row totals.
    b_col : array_like, shape (n,)
        Column totals; their sum must equal that of ``b_row``.
    ival : array_like, shape (m, n), optional
        Prior table; NaN marks unknown cells. Observed cells are soft in
        TMPinvi. With ``impute=False`` it is the complete seed.
    ibounds : tuple, sequence of tuples or callable, optional
        Cell bounds that override ``bounds``. A callable receives the
        prior after ``preestimation`` and returns the bounds.
    bounds : tuple or sequence of tuples, optional
        One ``(low, high)`` pair or one per cell in row-major order;
        ``None`` marks an open end. Used in both stages.
    preestimation : callable, optional
        ``preestimation(v)`` may edit the prior in place before the fit.
    postestimation : callable, optional
        Receives the TMPinvi model, or ``(model, index)`` per block.
    update : bool, default = False
        Restore the observed cells of ``ival`` in ``data`` (never in
        ``x``).
    zero_diagonal : bool or str, default = False
        ``True`` is a soft prior in TMPinvi only; ``"exact"`` also fixes
        the diagonal at zero in GRAS.
    gras_tolerance : float, default = 1e-10
        Relative stopping tolerance of GRAS (see :func:`gras`).
    gras_iterations : int, default = 1000
        Largest number of GRAS sweeps.
    impute : bool, default = True
        ``False`` skips TMPinvi and balances ``ival`` itself (pure GRAS);
        solver options, hooks, ``update`` and ``zero_diagonal=True`` are
        then errors.
    a_row, a_col : array_like, optional
        Row and column totals of the older table ``ival``. They are needed
        if ``ival`` has unknown cells and ``history`` is given. A complete
        ``ival`` has its own totals.
    se_row, se_col : array_like or float, optional
        Standard errors of the new totals ``b_row`` and ``b_col``, in the
        units of the table. 0 or None means exact.
    b_sub, se_sub : array_like, optional
        Known sums of some cells of the new table (subtotals) and their
        standard errors (one number for all is enough). 0 or None means
        exact.
    sub : array_like, shape (k, m*n), optional
        The cells of each subtotal: one row per subtotal and one column
        per cell, with 1 for the cells that belong to it. The cells are
        taken row by row, as in ``bounds``.
    history : sequence of array_like, optional
        Earlier complete tables with the same rows and columns, oldest
        first and equally spaced in time; the last one is one step before
        ``ival``. The last three are used.
    reports : {"huber", "gls"}, default = "huber"
        Weights of the uncertain subtotals. With "huber" a subtotal that
        is far from the rest of the information loses weight; with "gls"
        the stated standard errors are taken literally.
    conflict : {"error", "rescale"}, default = "error"
        What to do if all totals are exact but their two sums differ. With
        "rescale" both sums are moved to their mean.
    level : float in (0, 1), default = 0.95
        Level of the intervals ``lower`` and ``upper``.
    **options
        Passed to ``tmpinvi`` (e.g. ``r``, ``alpha``, ``reduced``).
        Grouping (``i``, ``j``), slack margins, ``Z`` and ``symmetric``
        are not supported.

    Returns
    -------
    IGRASResult

    Raises
    ------
    IGRASInputError, FloatingPointError, RuntimeError
        As in :func:`gras`; also for unsupported options or a fit with
        replaced cells. TMPinvi errors propagate.

    Notes
    -----
    iGRAS works in two stages. First, one call of tmpinvi() estimates the
    missing cells (NaN in ival) from the totals and the observed cells; the
    fitted table, x_seed, is complete, but its totals are usually not exactly
    right, since observed cells are soft. Second, gras() rescales the whole
    fitted table until every row and column meets its total, keeping its zeros
    and signs. With update=True, data takes the observed cells back, so that
    its totals may no longer hold. For example, with ival = [[2.59, -2.53,
    3.59], [nan, -4.91, nan]], row totals [8.9, -6.2] and column totals [5.4,
    -6, 3.3], the seed (r=1, alpha=1) is [[4, -1.21, 5], [1.1, -5, -2]], whose
    first row adds up to 7.79 instead of 8.9; GRAS returns [[4.4, -1, 5.5], [1,
    -5, -2.2]], which meets every total.

    Applications include updating input-output tables and social accounting
    matrices to new totals (impute=False with the base-year table as the seed),
    completing partially observed supply and use tables, regional tables and
    trade matrices, and raking contingency tables. For a nonnegative seed, GRAS
    is classical RAS, i.e. iterative proportional fitting. See gras() for the
    formal statement, the stopping rule and the limitations.

    References
    ----------
    .. [1] Bolotov, I. (2025). CLSP: Linear algebra foundations of a
       modular two-step convex optimization-based estimator for ill-posed
       problems. Mathematics, 13(21), 3476.
    .. [2] Temurshoev, U., Miller, R. E., & Bouwmeester, M. C. (2013). A
       note on the GRAS method. Economic Systems Research, 25(3), 361-367.

    Examples
    --------
    >>> import numpy as np
    >>> from igras import igras
    >>> v = [[2.59, -2.53, 3.59], [np.nan, -4.91, np.nan]]
    >>> f = igras([8.9, -6.2], [5.4, -6, 3.3], v, r=1, alpha=1,
    ...           gras_tolerance=1e-12)
    >>> f.x.round(4).tolist()
    [[4.4, -1.0, 5.5], [1.0, -5.0, -2.2]]
    """
    for name, value, allowed in (("reports", reports, ("huber", "gls")),
                                 ("conflict", conflict, ("error", "rescale"))):
        if not isinstance(value, str) or value not in allowed:
            raise IGRASInputError(
                f"{name} must be '{allowed[0]}' or '{allowed[1]}'")
    # Without a new argument the code of version 1.0 runs unchanged.
    extended = conflict == "rescale" or any(
        v is not None for v in (a_row, a_col, se_row, se_col, b_sub, se_sub,
                                sub, history))
    if not extended:
        r, c = _targets(b_row, b_col, gras_tolerance, gras_iterations)
    if not isinstance(impute, (bool, np.bool_)):
        raise IGRASInputError("impute must be True or False")
    if extended:
        _ungrouped(options)

        def seed_fit(r, c, hook):
            return tmpinvi(b_row=r, b_col=c, ival=ival, ibounds=hook,
                           preestimation=preestimation,
                           postestimation=postestimation, update=update,
                           zero_diagonal=zero_diagonal, **options)

        def bounds_of(values):
            limits = bounds if ibounds is None else ibounds
            return limits(values) if callable(limits) else limits

        hooked = preestimation is not None
        return IGRASResult(**_reconcile(
            b_row, b_col, ival, seed_fit, bounds_of,
            bool(options) or hooked or postestimation is not None, hooked,
            impute, update, zero_diagonal, gras_tolerance, gras_iterations,
            a_row, a_col, se_row, se_col, b_sub, se_sub, sub, history,
            reports, conflict, level))
    if not impute:
        if (options or preestimation is not None
                or postestimation is not None or update
                or (zero_diagonal is not False
                    and zero_diagonal != "exact")):
            raise IGRASInputError(
                "impute=False accepts no solver options, hooks, update or "
                "soft zero_diagonal")
        seed = _array(ival, "with impute=False, ival").copy()
        limits = bounds if ibounds is None else ibounds
        if callable(limits):
            limits = limits(seed.copy())
        result = gras(seed, r, c, gras_tolerance, gras_iterations,
                      bounds=limits, zero_diagonal=zero_diagonal)
        return IGRASResult(None, result, result.x.copy(), seed)
    _ungrouped(options)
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
    result = gras(fit.x, r, c, gras_tolerance, gras_iterations,
                  bounds=limits,
                  zero_diagonal="exact" if zero_diagonal == "exact"
                  else False)
    data = result.x.copy()
    if update and prior is not None:
        np.copyto(data, prior, where=~np.isnan(prior))
    return IGRASResult(fit, result, data)
