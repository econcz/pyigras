"""Imputation-Initialized Generalized RAS (iGRAS).

Stage one fits the complete table once with ordinary TMPinvi; stage two
balances the whole fitted table to the row and column totals with GRAS.
Uncertain totals, subtotals and earlier tables (version 2.0) are handled in
reconcile.py.
"""
from copy import deepcopy
from numbers import Real

import numpy as np
from tmpinvi import tmpinvi

from .balance import IGRASInputError, _array, _targets, gras
from .doubt import _shares
from .reconcile import _denoised, _reconcile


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
          conflict="error", level=0.95, doubt=False, **options):
    """Impute a table with TMPinvi, then balance it with GRAS.

    Stage one calls ordinary ``tmpinvi`` once to estimate every cell of
    the table from the totals and any known cells. Stage two balances
    the whole fitted table, ``x_seed``, so that each row and column meets
    its target exactly up to the tolerance, keeping zeros, signs, fixed
    cells and bounds.

    Since version 2.0 the totals may also be estimates. Given the standard
    errors of the totals, known sums of some cells (subtotals) and earlier
    tables, ``igras`` reconciles these figures, updates the table and
    returns standard errors and intervals.

    Parameters
    ----------
    b_row : array_like, shape (m,)
        Row totals.
    b_col : array_like, shape (n,)
        Column totals. Exact totals must have the same sum as ``b_row``;
        totals with standard errors may disagree.
    ival : array_like, shape (m, n), optional
        Prior table; NaN marks unknown cells. Observed cells are soft in
        TMPinvi. With ``impute=False`` it is the complete seed. With the
        arguments of version 2.0 it is the table of the older year.
    ibounds : tuple, sequence of tuples or callable, optional
        Cell bounds that override ``bounds``. A callable receives the
        prior after ``preestimation`` and returns the bounds.
    bounds : tuple or sequence of tuples, optional
        One ``(low, high)`` pair or one per cell in row-major order;
        ``None`` marks an open end. Used in both stages. With the
        arguments of version 2.0 they are imposed on the final table.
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
        Row and column totals of the older table ``ival``. Give them if
        ``ival`` has unknown cells and ``history`` is given: without them
        the cells are filled in as in version 1.0 and the earlier tables
        are not used. A complete ``ival`` has its own totals.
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
    reports : {"huber", "gls", "bounded"}, default = "huber"
        Weights of the uncertain subtotals. With "huber" a subtotal that
        is far from the rest of the information loses weight; with "gls"
        the stated standard errors are taken literally. "bounded" (version
        2.1) also limits the pull of very precise subtotals.
    conflict : {"error", "rescale"}, default = "error"
        What to do if all totals are exact but their two sums differ. With
        "rescale" both sums are moved to their mean.
    level : float in (0, 1), default = 0.95
        Level of the intervals ``lower`` and ``upper``.
    doubt : bool, or one or two numbers from 0 to 0.5, default = False
        If True, the standard errors also cover the doubt whether a
        subtotal or the updated table is wrong where the two are far apart
        (version 2.1, see the notes); the table does not change. The prior
        probabilities of a wrong report and of a wrong sum of the table
        are 0.02 and 0.02. Two numbers replace them, one number replaces
        both. 0 means that this figure is never wrong.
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
        replaced cells. TMPinvi errors propagate. The arguments of
        version 2.0 add errors for figures that contradict each other.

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

    **Uncertain totals and subtotals (version 2.0).** The totals of a new year
    are often estimates: they contain errors, and their two sums differ. The
    sum of a few cells (a subtotal) may be known, for example from a survey,
    and there may be tables of earlier years. The arguments from ``a_row`` to
    ``history`` take all of this into account. A figure with a small standard
    error counts for more than a figure with a large one, and a subtotal that
    is far from all other information loses weight. The earlier tables show how
    much such tables change in one step; with them, every cell gets a standard
    error and an interval. This code runs only if one of these arguments is
    given, or with ``conflict="rescale"``. All other calls run the code of
    version 1.0 and return the same tables up to rounding.

    **The four steps.** Tables are written as vectors of their cells, row by
    row. The matrix B adds up the cells to the row and column totals, the
    matrix L (``sub``) to the subtotals. A negative cell enters with its
    absolute value and with the opposite sign in B and L; a zero stays zero.
    ``M'`` is the transpose and ``M^+`` the pseudoinverse of a matrix M.

    1. *Complete the older table.* GRAS updates the last earlier table to the
       totals of the older one (``a_row``, ``a_col``); the result is q. The
       unknown cells of ``ival`` minimize the sum of ``(z - q)^2 / |q|``
       subject to these totals; known cells and signs are kept. Without earlier
       tables or without these totals, TMPinvi fills in the cells as in version
       1.0. The completed table is z (``x_seed``).

    2. *Reconcile the new totals.* b holds the reported totals (rows, then
       columns), s their standard errors and the diagonal matrix S the squares
       of s. d is the difference of the two sums. If ``d^2 / sum(s^2)`` is
       larger than 3.84 (1.96 squared), the stated errors are too small for
       this difference, and S is multiplied by this ratio (``factor``).

       w is ``|z|`` scaled to the mean of the two new sums, ``m = B w`` and
       ``H = B diag(w) B'``. The last earlier table and the older one show the
       variances of the logarithmic growth of the row totals and of the column
       totals (the squares of ``tau``, on the diagonal of T; only totals that
       are positive in both years count) and the size of the errors of an
       update (``phi``). With ``V0 = H T H + phi H`` and ``Q = (V0 + S)^+`` the
       common growth is ``g = m'Q b / (m'Q m)`` and the reconciled totals are
       ``b^ = g m + V0 Q (b - g m)``: a compromise between the older totals
       times g and the reported ones.

       Exact totals that agree are not changed. Exact totals that disagree are
       an error, unless ``conflict="rescale"`` moves both sums to their mean.
       Without earlier tables the estimate only closes the gap, in proportion
       to the variances.

    3. *Update the table.* ``gras()`` balances z to ``b^``. The result is y.

    4. *Combine the table with the subtotals.* c holds the reported subtotals,
       the diagonal matrix U their squared standard errors (their errors are
       taken as independent) and V the covariance matrix of the errors of y (a
       cell changes with the variance ``phi |y|``, the totals have the errors
       of step 2, and GRAS is replaced by its linear approximation). The final
       table is ``x = y + K (c - L y)`` with ``K = V L' (L V L' + U)^+``. Every
       cell keeps its sign, and ``bounds`` are imposed.

       With ``reports="huber"`` the variance ``u^2`` of a subtotal at the
       distance e from the final table is replaced by
       ``u^2 max(1, |e| / (k u))`` with ``k = 1.345`` [3]_, so that its pull no
       longer grows with the distance. With ``reports="bounded"`` (version 2.1)
       a subtotal that is more precise than the updated table has the smaller
       constant ``k = min(1.345, 1.96 u sqrt(p))``, where p is its diagonal
       element of ``P = (L V L' + U)^+``. The pull of a single subtotal then
       grows only up to a distance of 1.96 joint standard errors of the report
       and the updated table. With ``reports="gls"`` the stated standard errors
       are taken literally. Exact subtotals are met exactly.

       If the subtotals contradict the updated table more than all standard
       errors allow, a note names the subtotal with the largest distance in
       standard errors, given all others. The limit is ``d'P d > 3.84 r`` with
       ``d = c - L y`` and r independent subtotals. The note cannot tell
       whether a subtotal or a total is wrong, whether standard errors are too
       small, or whether the cells have really changed.

    **Standard errors and intervals.** The error of an updated cell of size
    ``|y|`` has the variance ``a |y| + b |y|^2``. One pair a, b for all cells
    is fitted to up to three earlier updates: each known table is updated from
    the one before it by GRAS with its true totals and compared with the truth.
    The errors of the completed cells, of the totals and of the common growth
    are added; the subtotals then reduce the variance by the formulas of step
    4. ``lower`` and ``upper`` are the estimate minus and plus 1.96 standard
    errors for ``level=0.95``. The interval of a cell ends at zero or at a
    bound if it would cross it, because the sign of the cell is known. A cell
    at a limit has no standard error, and without earlier tables, or if no
    earlier update can be judged, there are none at all.

    **Doubtful subtotals (version 2.1).** If a subtotal is far from the updated
    table, one of the two figures is probably wrong, and one report alone does
    not show which one. The standard errors of step 4 do not cover this doubt.
    With ``doubt`` three explanations are weighed for every sum: both figures
    are as good as their standard errors say; a report is wrong; the updated
    table is wrong there, because the cells have really changed. A wrong figure
    has one more error with the variance ``99 (v + u^2)``, where v is the
    variance of the updated sum and ``u^2`` the harmonic mean of the variances
    of its reports. If the two figures are more than ten standard errors apart,
    this error is as large as their distance, so that a wrong unit does not
    make correct subtotals doubtful. The prior probability is 0.02 for a wrong
    report and 0.02 for a wrong sum of the table, as in a model of Taplin and
    Raftery [6]_. If ``u^2`` is larger than ``100 v``, the prior odds of a
    wrong sum of the table are multiplied by ``(100 v / u^2)^2``: a report that
    says almost nothing changes almost nothing, and if such a report is far
    from the table, it is more probably the wrong one of the two figures. A
    report and its sum of the table are never taken as wrong at the same time.
    All subtotals are judged together, so that two reports of one sum can
    support each other. Sums that exact totals and exact subtotals tie together
    count as one sum, with at most 10 reports. If a report has a gross error,
    its sum of the table counts as right, because the two are never taken as
    wrong at the same time; other reports of this sum that are far from the
    table are then called wrong, too. Correct or leave out such a report, and
    repeat the call.

    The table does not change. The new variance is the variance of the average
    of all explanations plus the squared distance of this average from the
    table. ``p_report`` and ``p_table`` are the probabilities that the report
    or the sum of the table is wrong. If nothing is unusual, the standard
    errors change little. If a report is far away, they become much larger:
    this is a warning, and a person should look at the report. Up to 1,594,323
    combinations of explanations are all calculated (13 sums with one report
    each have as many), of more only the most probable ones; a note tells if
    the probabilities are then approximate. In a simulation with subtotals
    wrong by 50%, the 95% intervals of these sums contained the true sum in 83%
    of the cases (46% without ``doubt``); if the cells had really changed by
    50%, in 82% (39%); if nothing was unusual, in 96% (94%).

    **Which setting to use.**

    - *Standard errors of the totals are known, at least roughly:* give
      ``se_row`` and ``se_col`` (one number for all rows or columns is enough)
      and, if possible, ``history``.
    - *Only past revisions of a figure are known:* the 90% quantile of the
      absolute revisions divided by 1.645 is a usable standard error. A
      revision is the distance between two editions and not from the truth, so
      this is a lower limit, and with few revisions it is uncertain.
    - *Some subtotals are doubtful:* keep ``reports="huber"``. The final
      ``weight`` and the notes show which subtotals do not fit; ``doubt`` also
      corrects the standard errors. ``"bounded"`` is a choice for precise
      subtotals if wrong reports are more likely than real changes of the
      cells. If all subtotals and their standard errors can be trusted,
      ``"gls"`` takes them literally.
    - *The totals disagree and no standard errors are known:*
      ``conflict="rescale"`` is a convention, not an estimate. If one set of
      totals is better than the other, rough standard errors say so.
    - *A new total is not known:* give a rough value with a very large standard
      error. The total then follows from the other figures.
    - *There are no earlier tables:* totals with standard errors are still
      reconciled, but the results have no standard errors. Subtotals with
      standard errors need at least one earlier table.
    - *Cells of the older table are missing:* give its own totals (``a_row``,
      ``a_col``) and ``history``.
    - *The totals are exact, agree, and nothing else is known:* leave the new
      arguments out.

    **Limits of the arguments of version 2.0.**

    - **Stated errors.** The standard errors and intervals are valid only if
      the stated standard errors of the totals and subtotals are.
    - **Approximation.** The standard errors come from a linear approximation
      of GRAS and from at most three earlier updates. The estimates of steps 2
      and 4 are optimal only for this linearized model with known variances.
    - **Gross errors.** ``reports="gls"`` is sensitive to a wrong subtotal.
      ``reports="huber"`` is less sensitive but not immune, and its standard
      errors are approximate, because the final weights are treated as known.
      ``reports="bounded"`` limits the harm of a precise wrong subtotal
      further, but a right one that shows a real change of the cells loses
      weight in the same way, and it does not help where two subtotals
      contradict each other. A subtotal with the standard error 0 has no limit.
      These settings concern the subtotals only: a wrong total is noticed only
      if the two grand totals disagree or if the subtotals contradict the
      updated table.
    - **Doubt.** ``doubt`` does not make the table more exact. It does not see
      a wrong subtotal near the updated table, it believes two subtotals with
      the same mistake, and its probabilities are rough.
    - **Cells at a limit** have no standard error and no interval.
    - **Earlier tables** must be complete, have the same rows and columns and
      be equally spaced in time. If none of the earlier updates has an error,
      *a* = *b* = 0, and the standard errors contain only the errors of the
      totals and subtotals.
    - **Length of the update.** The standard errors are meant for a new table
      that is about as far from the older one as the earlier tables are from
      each other. In a test with yearly tables the 95% intervals of the cells
      held in 91% of the cases for a new table three years away and in 86% for
      five years. Earlier tables as far apart as the new one did not help: the
      intervals held in 97 to 98% of the cases, but they were two to three
      times as wide, and the table did not become more exact.
    - **Signs and zeros** are those of the older table and do not change.
    - **Small units.** The tolerance of GRAS is relative to at least 1. Tables
      whose cells are far below 1 need larger units or a smaller
      ``gras_tolerance``.

    **Monte Carlo comparison of iGRAS 1.0 to 2.3.**

    **Which method to use.** Use Huber (the default) if the accuracy of the
    subtotals is uncertain. Use GLS if their stated standard errors are
    reliable, and bounded weights if large reporting errors are likely. Use the
    Bayesian method for prior information or dependent reports. Use the dynamic
    method to compare plausible changes over time or to select a further
    measurement, given complete past tables and exact current totals.

    Mean weighted absolute percentage error (WAPE). On each draw, divide the
    sum of the absolute cell errors by the sum of the absolute true cell values
    and multiply by 100. Cases: (1) small errors as stated; (2) large errors as
    stated; (3) threefold error scale for totals; (4) one total raised by 50%;
    (5) threefold error scale for subtotals; (6) 30% of subtotals shifted by
    50%; (7) exact totals::

        iGRAS             (1)   (2)   (3)   (4)   (5)   (6)   (7)
        ---------------------------------------------------------
        1.0             32.59 34.80 39.99 36.59 33.70 33.69 32.48
        2.0 Huber        8.63  9.96 11.18 10.96 10.00 10.50  8.45
        2.0 GLS          8.60  9.95 11.10 10.94 10.28 12.86  8.41
        2.1 Huber        8.63  9.96 11.18 10.96 10.00 10.50  8.45
        2.1 bounded      8.64  9.97 11.20 10.97  9.93  9.93  8.46
        2.2 Bayes        9.75 12.51 11.97 12.72 11.73 13.53  8.54
        2.3 dynamic      9.41 11.06 12.62 12.10 10.55 10.30  9.24

    The same 10,240 simulated tables were used for all versions. The table for
    1.0 is obtained in one call (CLSP-PI + pure GRAS). Version 2.3 retains the
    Huber (default), GLS and bounded options of igras. They differ in the
    treatment of outlying subtotals. Bayes uses the stated standard errors and
    one historical regime. The dynamic method takes the completed older table
    and the working totals from steps 1 to 3 of iGRAS, then uses the reported
    subtotals once. Mean WAPE is calculated on the draws solved by all the
    methods in each case. The numbers of common draws in cases 1 to 7 are
    10,239, 10,239, 10,239, 10,230, 10,239, 10,234, 10,239. GLS gave the lowest
    mean WAPE in cases 1 to 4 and 7. The bounded method gave the lowest mean in
    cases 5 and 6, where the errors in the subtotals were larger than stated.
    The nominal 95% intervals of the dynamic method covered 11.4% to 13.7% of
    the nonzero true values. They describe uncertainty among the candidate
    tables with the working totals held fixed. Of 112,640 Bayesian fits in
    version 2.2, 26 stopped. A separate check of these 26 inputs in version 2.3
    gave 20 estimates. In six cases the bounds left too little probability for
    the approximation. The figures retain the original results.

    **Monte Carlo comparison.** Mean WAPE (the sum of the absolute errors of
    all cells in percent of the sum of the absolute true values; lower is
    better) in a simulation with 10,240 draws. Cases: (1) errors as stated,
    small; (2) errors as stated, large; (3) all totals 3 times worse than
    stated; (4) one total 50% too high; (5) subtotals 3 times worse than
    stated; (6) 30% of subtotals wrong by 50%; (7) exact totals::

        Method                (1)    (2)    (3)    (4)    (5)    (6)    (7)
        --------------------------------------------------------------------
        iGRAS 2.0, huber     8.63   9.96  11.18  10.97  10.00  10.50   8.45
        iGRAS 2.0, gls       8.60<  9.95< 11.10< 10.94< 10.29  12.86   8.42<
        iGRAS 1.0 (CLSP-PI
          + pure GRAS)      32.58  34.80  39.97  36.60  33.69  33.69  32.48
        GLS balancing        9.37  11.82  11.72  12.35  11.23  13.13   8.65
        Entropy, 3 points    9.90  13.34  18.88  15.41  17.06  23.73   9.67
        Entropy, learned     9.22  11.77  11.61  12.27  11.13  13.02   8.43<
        Gen. cross-entropy  11.06  14.69  20.52  16.04  12.88  12.88  10.81
        KRAS                 9.84  13.78  19.72  15.69  17.08  23.87   9.56
        MKRAS                9.03  12.20  17.38  13.32  10.61  10.61   8.82
        MR-GRAS              9.48  12.62  17.91  13.80  12.28  15.08   9.28

    ``=`` marks a tie with iGRAS 2.0, huber (within 2 Monte Carlo standard
    errors), ``<`` a method that is more accurate. iGRAS 1.0 fills in the
    missing cells by convex least squares programming with prior information
    (CLSP-PI) and balances the completed table by pure GRAS. It is used in one
    call: the missing cells are filled in from the new totals. In a check with
    640 draws of case 1 its WAPE fell from 32.8 to 14.3 when the older table
    was first completed to its own totals. A new table is estimated from an
    older table with missing cells, three earlier tables, and totals and
    subtotals with errors; seed 62000000, December 26, 2026, rigras 2.0.0.
    Results on simulated tables need not hold for a given real table. The
    README has the design, the differences with their standard errors and the
    coverage of the intervals.

    **Relation to other methods.** Steps 2 and 4 adjust accounts by the
    reliability of their entries, an idea of Stone, Champernowne and Meade
    [4]_. IGRAS of Huang, Kobayashi and Tanji [5]_ means "Improved GRAS" and is
    a different method. The README has all rules in detail, a worked example
    with its output, a Monte Carlo comparison with other methods and the
    literature.

    See Also
    --------
    igras_reduced : Complete and balance the table in blocks.
    igras_bayes : Minimize posterior expected WAPE.
    igras_dynamic : Estimate changes and compare additional measurements.

    References
    ----------
    .. [1] Bolotov, I. (2025). CLSP: Linear algebra foundations of a
       modular two-step convex optimization-based estimator for ill-posed
       problems. Mathematics, 13(21), 3476.
    .. [2] Temurshoev, U., Miller, R. E., & Bouwmeester, M. C. (2013). A
       note on the GRAS method. Economic Systems Research, 25(3), 361-367.
    .. [3] Huber, P. J. (1964). Robust estimation of a location parameter.
       The Annals of Mathematical Statistics, 35(1), 73-101.
    .. [4] Stone, R., Champernowne, D. G., & Meade, J. E. (1942). The
       precision of national income estimates. The Review of Economic
       Studies, 9(2), 111-125.
    .. [5] Huang, W., Kobayashi, S., & Tanji, H. (2008). Updating an
       input-output matrix with sign-preservation: Some improved objective
       functions and their solutions. Economic Systems Research, 20(1),
       111-123.
    .. [6] Taplin, R. H., & Raftery, A. E. (1994). Analysis of agricultural
       field trials in the presence of outliers and fertility jumps.
       Biometrics, 50(3), 764-781.

    Examples
    --------
    >>> import numpy as np
    >>> from igras import igras
    >>> v = [[2.59, -2.53, 3.59], [np.nan, -4.91, np.nan]]
    >>> f = igras([8.9, -6.2], [5.4, -6, 3.3], v, r=1, alpha=1,
    ...           gras_tolerance=1e-12)
    >>> f.x.round(4).tolist()
    [[4.4, -1.0, 5.5], [1.0, -5.0, -2.2]]

    Totals with standard errors that disagree (their sums are 411 and 405),
    one subtotal and three earlier tables:

    >>> years = [[[20, 90, 40], [10, 45, 100], [-4, 12, 15]],
    ...          [[21.3, 93, 41], [11.7, 50.3, 102.7], [-4.3, 12.3, 16.3]],
    ...          [[23, 97.8, 43], [11.6, 52.4, 110.5], [-4.6, 13.2, 18.2]]]
    >>> older = [[23.8, 100.2, 48.1], [13, 56.1, 114], [-5.3, 15, 19.4]]
    >>> f = igras([191, 189, 31], [34, 179, 192], older, history=years,
    ...           se_row=[4, 3, 1], se_col=[1, 2, 2], b_sub=[70], se_sub=[1],
    ...           sub=[[0, 0, 0, 1, 1, 0, 0, 0, 0]])
    >>> f.x.round(1).tolist()
    [[25.7, 107.3, 52.2], [13.3, 57.0, 119.4], [-5.1, 15.6, 20.4]]
    >>> f.se.round(1).tolist()
    [[1.1, 2.0, 1.9], [0.9, 1.2, 2.0], [0.6, 1.0, 1.0]]
    """
    for name, value, allowed in (
            ("reports", reports, ("huber", "gls", "bounded")),
            ("conflict", conflict, ("error", "rescale"))):
        if not isinstance(value, str) or value not in allowed:
            *some, last = (f"'{v}'" for v in allowed)
            raise IGRASInputError(
                f"{name} must be {', '.join(some)} or {last}")
    if (isinstance(level, np.ndarray) and level.size == 1
            and not np.ma.is_masked(level)):
        level = level.item()
    if (isinstance(level, bool) or not isinstance(level, Real)
            or not 0 < level < 1 or not 0 < float(level) < 1):
        raise IGRASInputError("level must be a number between 0 and 1")
    level = float(level)
    doubt = _shares(doubt)
    # Without a new argument the code of version 1.0 runs.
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
            reports, conflict, level, doubt))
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
    seed = _denoised(fit.x, prior)
    result = gras(seed, r, c, gras_tolerance, gras_iterations,
                  bounds=limits,
                  zero_diagonal="exact" if zero_diagonal == "exact"
                  else False)
    data = result.x.copy()
    if update and prior is not None:
        np.copyto(data, prior, where=~np.isnan(prior))
    return IGRASResult(fit, result, data, seed)
