"""Generalized RAS: signed row and column scaling of a complete table.

The method is that of Temurshoev, Miller and Bouwmeester (2013): positive
cells are multiplied and negative cells divided by one factor per row and
one per column until every row and column meets its target.
"""
from dataclasses import dataclass
from fractions import Fraction
from itertools import chain
from math import fsum
from numbers import Real
from warnings import warn

import numpy as np


class IGRASInputError(ValueError):
    """Invalid input, incompatible support or a violated restriction.

    Raised for malformed tables, targets, bounds or controls, for
    inconsistent grand totals, for rows or columns whose signs cannot
    reach their targets, and for a balanced table outside its bounds.
    """


@dataclass(frozen=True)
class GRASResult:
    """Result of one GRAS balancing.

    Attributes
    ----------
    x : np.ndarray
        Balanced table, same shape as the seed.
    converged : bool
        True for every returned result (failures raise an error).
    iterations : int
        Completed row-and-column sweeps; 0 if the seed already met the
        stopping test.
    seed_error : float
        Largest scaled gap of the supplied seed, before fixed values are
        installed.
    error : float
        Largest scaled gap of ``x``: absolute gap divided by the scale of
        its row or column.
    row_error, col_error : float
        Largest absolute row and column gaps of ``x``, in the units of the
        data.
    """
    x: np.ndarray
    converged: bool
    iterations: int
    seed_error: float
    error: float
    row_error: float
    col_error: float


def _real_array(x, *, open_ends=False):
    a = np.asanyarray(x)
    if np.ma.is_masked(a) or a.dtype.kind not in "biufO":
        raise ValueError
    # NumPy can silently drop imaginary parts inside object arrays, e.g.
    # a complex bound paired with an open endpoint.
    if a.dtype.kind == "O":
        for value in a.flat:
            if open_ends and value is None:
                continue
            if (not isinstance(value, (Real, np.bool_))
                    or isinstance(value, np.timedelta64)):
                raise ValueError
    return np.asarray(a, dtype=float)


def _array(x, name):
    try:
        a = _real_array(x)
        if a.size and np.isfinite(a).all():
            return a
    except (TypeError, ValueError, OverflowError):
        pass
    raise IGRASInputError(f"{name} must be complete, real and finite")


def _sum(values, target=0.0):
    terms = chain(values, (-target,)) if target else values
    try:
        return fsum(terms)
    except OverflowError:
        # A partial sum can overflow before opposite signs cancel. Retry
        # from the original terms, including any subnormal remainder.
        try:
            return float(sum(map(Fraction, values)) - Fraction(target))
        except OverflowError as e:
            raise FloatingPointError("nonfinite GRAS sum") from e


def _margins(rows, targets=None):
    # Subtract the target *inside* the expansion. Even a correctly rounded
    # row sum can lose the entire residual before a separate subtraction.
    if targets is None:
        return np.fromiter(map(_sum, rows), float, count=len(rows))
    return np.fromiter(map(_sum, rows, targets), float, count=len(rows))


def _within(gaps, rows, targets, scales, tol):
    # Rounding preserves order except for ties. In that case compare the
    # exact binary64 inputs, including the low part of the product.
    cutoff = float(tol) * scales
    ok = abs(gaps) <= cutoff
    for i in np.flatnonzero(abs(gaps) == cutoff):
        gap = sum(map(Fraction, rows[i])) - Fraction(targets[i])
        ok[i] = abs(gap) <= Fraction(float(tol)) * Fraction(scales[i])
    return ok


def _targets(b_row, b_col, tolerance, iterations):
    if (isinstance(tolerance, bool) or not isinstance(tolerance, Real)
            or not 0 < float(tolerance) < 1):
        raise IGRASInputError("tolerance must be in (0, 1)")
    if (isinstance(iterations, bool) or not isinstance(iterations, Real)
            or not 1 <= iterations <= 2147483647
            or int(iterations) != iterations):
        raise IGRASInputError("iterations must be a positive integer")
    r, c = _array(b_row, "b_row"), _array(b_col, "b_col")
    if any(v.ndim > 2 or (v.ndim == 2 and min(v.shape) > 1) for v in (r, c)):
        raise IGRASInputError("targets must be vectors")
    totals = np.concatenate((r.ravel(), -c.ravel()))[None, :]
    scale = np.maximum(1, abs(totals).max(axis=1))
    if not _within(_margins(totals), totals, [0], scale, tolerance)[0]:
        raise IGRASInputError("inconsistent grand totals")
    return r.ravel().copy(), c.ravel().copy()


def _limits(bounds, shape, zero_diagonal):
    try:
        v = _real_array((None, None) if bounds is None else bounds,
                        open_ends=True)
        if v.shape not in ((2,), (1, 2), (np.prod(shape), 2)):
            raise ValueError
        lo, hi = np.broadcast_to(v, (np.prod(shape), 2)).T
    except (TypeError, ValueError, OverflowError) as e:
        raise IGRASInputError(
            "supply one (low, high) pair or one per cell") from e
    lo = np.where(np.isnan(lo), -np.inf, lo).reshape(shape)
    hi = np.where(np.isnan(hi), np.inf, hi).reshape(shape)
    if isinstance(zero_diagonal, str):
        if zero_diagonal != "exact":
            raise IGRASInputError(
                "use zero_diagonal='exact' for a hard diagonal")
        if (lo.diagonal() > 0).any() or (hi.diagonal() < 0).any():
            raise IGRASInputError("diagonal bounds must admit zero")
        np.fill_diagonal(lo, 0)
        np.fill_diagonal(hi, 0)
    elif not isinstance(zero_diagonal, (bool, np.bool_)) or zero_diagonal:
        raise IGRASInputError(
            "standalone zero_diagonal must be False or 'exact'")
    if np.any((lo > hi) | (lo == np.inf) | (hi == -np.inf)):
        raise IGRASInputError("invalid lower or upper bounds")
    return lo, hi


def _support(pos, neg, b, within):
    # One-sided and empty margins require distinct support checks, even
    # when the initial error happens to fall below the stopping tolerance.
    if np.any((pos & ~neg & (b <= 0)) | (neg & ~pos & (b >= 0)) |
              (~pos & ~neg & ~within)):
        raise IGRASInputError("infeasible signs or empty support")


def _mass(x):
    # Keep p = sum(x / u²) and u separately. Different units for the
    # two signs protect a tiny opposing mass from underflow.
    u = np.where(x.max(1) > 2.**900, 2.**32, 1.)
    if np.any(u != 1):
        x = x / (u*u)[:, None]
    return _margins(x), u


def _geomean(p, n):
    """Take one square root, without forming an out-of-range product."""
    # sqrt(p)*sqrt(n) can miss even an exact integer root by one ulp.
    # Split off the exponents and put the odd bit under the root.
    x, i = np.frexp(p)
    y, j = np.frexp(n)
    e = i + j
    return np.ldexp(np.sqrt(np.ldexp(x*y, e % 2)), e // 2)


@np.errstate(over="ignore", under="ignore", divide="ignore")
def _factors(pos_cells, neg_cells, target):
    p, u = _mass(pos_cells)
    n, v = _mass(neg_cells)
    # Substituting a = z*v/u leaves p*z - n/z = target/(u*v).
    b = target / (u*v)
    a = b / p
    k = n > 0
    g = _geomean(p[k], n[k])
    s = np.maximum(g, b[k])
    t = b[k] / s
    q = g / s
    h = (np.sqrt(t*t + 4*(q*q)) + t) / 2
    # Form the positive mass before dividing. Only change the order near
    # the exponent limits, where s*h could overflow or lose precision.
    edge = (s > 2.**900) | (s < 2.**-900)
    a[k] = np.where(edge, (s / p[k]) * h, (s * h) / p[k])
    return a * (v/u)


def _project(p, n, b, active, count):
    """Apply one axis of GRAS in place. An exact margin has factor one."""
    active = active & (count > 0)
    if not active.any():
        return
    # Cancel the factor algebraically on a singleton. This also handles a
    # ratio outside the exponent range when the cell itself is representable.
    single = active & (count == 1)
    if single.any():
        p[single] = np.where(p[single] > 0, b[single, None], 0)
        n[single] = np.where(n[single] > 0, -b[single, None], 0)
    # Two opposite cells at zero net both have magnitude sqrt(p*n).
    # Compute it once, so rounding cannot introduce a nonzero net.
    pair = active & (count == 2) & (b == 0)
    if pair.any():
        g = _geomean(p[pair].max(1), n[pair].max(1))
        p[pair] = np.where(p[pair] > 0, g[:, None], 0)
        n[pair] = np.where(n[pair] > 0, g[:, None], 0)
    idx = np.flatnonzero(active & ~single & ~pair)
    # For b < 0 compute the reciprocal multiplier directly, swapping the
    # two signs. This is the conjugate root, with identical rounding for
    # a margin and its negative, even when they must cancel exactly.
    if not idx.size:
        return
    flip = idx[b[idx] < 0]
    p[flip], n[flip] = n[flip], p[flip]
    while idx.size:
        a = _factors(p[idx], n[idx], abs(b[idx]))
        # A multiplier can exceed binary64 even for finite projected cells.
        # Apply an exact power of two first, then solve the remaining step.
        high, low = a > 2.**1000, a < 2.**-1000
        a[high], a[low] = 2.**512, 2.**-512
        if not np.all(np.isfinite(a) & (a > 0)):
            raise FloatingPointError("invalid GRAS factor")
        p[idx] *= a[:, None]
        n[idx] /= a[:, None]
        idx = idx[high | low]
        if idx.size and np.any(
                np.count_nonzero(p[idx] + n[idx], axis=1) != count[idx]):
            raise FloatingPointError("GRAS lost a free-cell sign")
    p[flip], n[flip] = n[flip], p[flip]


def _forced_projection(free, fixed, r, c):
    """Certify an exact GRAS projection by canceling terminal multipliers."""
    # A row or column with one remaining edge forces that edge. Its factor
    # can be recovered in reverse order without changing any cycle. Keep
    # the original seed on the remaining core; never fit a residual to it.
    left = free != 0
    x = fixed.copy()
    while True:
        changed = False
        for mask, cells, target in ((left, x, r), (left.T, x.T, c)):
            i = np.flatnonzero(mask.sum(1) == 1)
            if i.size:
                j = mask[i].argmax(1)
                cells[i, j] = -_margins(cells[i], target[i])
                mask[i, j] = False
                changed = True
        if not changed:
            break
    x[left] = free[left]
    if (np.array_equal(np.sign(x - fixed), np.sign(free)) and
            not _margins(x, r).any() and not _margins(x.T, c).any()):
        return x - fixed
    return None


def _warn_missed(y, r, c):
    """Warn when a nonzero target is missed by at least its own size."""
    t = np.concatenate((r, c))
    gap = abs(np.concatenate((_margins(y, r), _margins(y.T, c))))
    missed = np.flatnonzero((t != 0) & (gap >= abs(t)))
    if missed.size:
        i = missed[0]
        name = f"row {i+1}" if i < r.size else f"column {i-r.size+1}"
        warn(f"GRAS: {name} misses its target {t[i]:g} by {gap[i]:g} "
             f"(nonzero targets missed by at least their own size: "
             f"{missed.size}); tighten the tolerance if such totals matter",
             RuntimeWarning, stacklevel=3)


def gras(seed, b_row, b_col, tolerance=1e-10, iterations=1000, *,
         bounds=None, zero_diagonal=False):
    """Balance a complete real table to row and column targets (GRAS).

    Each row, then each column, is rescaled by one factor: positive cells
    are multiplied and negative cells divided by it, so that the line
    meets its target. Sweeps repeat until every row and column passes the
    stopping test. Zeros stay zero, free cells keep their signs and fixed
    cells keep their values. No model is fitted.

    Parameters
    ----------
    seed : array_like, shape (m, n)
        Complete, real and finite table to be balanced. Zeros are
        structural. The input is not modified.
    b_row : array_like, shape (m,)
        Row targets.
    b_col : array_like, shape (n,)
        Column targets. Their sum must equal the sum of ``b_row`` within
        the tolerance.
    tolerance : float, default = 1e-10
        Relative stopping tolerance in (0, 1); see Notes.
    iterations : int, default = 1000
        Largest number of row-and-column sweeps.
    bounds : tuple or sequence of tuples, optional
        One ``(low, high)`` pair for all cells or one pair per cell in
        row-major order; ``None`` marks an open end. Equal finite
        endpoints fix a cell; the balanced table must satisfy all bounds.
    zero_diagonal : bool or str, default = False
        ``"exact"`` fixes the diagonal of a square table at zero.

    Returns
    -------
    GRASResult
        Balanced table ``x`` with ``converged``, ``iterations``,
        ``seed_error``, ``error``, ``row_error`` and ``col_error``.

    Raises
    ------
    IGRASInputError
        Invalid input, inconsistent grand totals, signs that cannot reach
        a target, or a balanced table outside its bounds.
    FloatingPointError
        A nonfinite sum, an invalid factor or a lost free-cell sign.
    RuntimeError
        The stopping test was not met within ``iterations`` sweeps.

    Notes
    -----
    In plain terms, each row is stretched or shrunk until it adds up to its
    total: the positive cells are multiplied by one factor and the negative
    cells divided by it. The same is then done for the columns, and these
    sweeps repeat until every row and column is within the tolerance. Zeros
    stay zero, no cell changes its sign and fixed cells are not touched. For
    example, the seed [[4, -1, 3], [1, -5, -2]] with row totals [13.75, -8.5]
    and column totals [8.5, -5.25, 2] needs 28 sweeps at the default tolerance
    and gives [[8, -0.25, 6], [0.5, -5, -4]]: the seed with the row factors (4,
    1) and the column factors (0.5, 1, 0.5) applied, positive cells multiplied
    and negative cells divided by them.

    Let p_ij = max(a_ij, 0) and n_ij = max(-a_ij, 0) be the positive and
    negative parts of the free cells of the seed, and let the row and column
    targets be net of the fixed cells. GRAS returns x_ij = r_i s_j p_ij - n_ij
    / (r_i s_j) with multipliers r_i, s_j > 0 such that every row and column
    meets its target; this solution minimizes the information loss sum |a_ij|
    z_ij ln(z_ij / e), z_ij = x_ij / a_ij (Temurshoev, Miller and Bouwmeester,
    2013). Each sweep solves P z - N / z = t for every row and then every
    column, with P and N the current positive and negative masses of the line
    and t its target: z = (t + sqrt(t^2 + 4 P N)) / (2 P), or z = -N / t if P =
    0. For a nonnegative seed the method reduces to classical RAS, i.e.
    iterative proportional fitting (Deming and Stephan, 1940), which preserves
    every odds ratio of the seed; GRAS extends it to tables with negative cells
    (Junius and Oosterhaven, 2003).

    A row or column is accepted when its absolute gap is at most
    ``tolerance`` times its scale: the largest of 1, ``abs(target)`` and
    the largest absolute free cell of that row or column (fixed cells do
    not count). The test is applied at sweep zero and after every sweep,
    on unrounded gaps and cutoffs. A small net total of large cells can
    therefore be missed completely or have the opposite sign, even when
    the seed is returned unchanged: with cells near 1e6 and a target near
    0, the gap can reach about 1e-4 at the default 1e-10 and about 1 at
    1e-6. A ``RuntimeWarning`` is issued when a
    nonzero target is missed by at least its own size. Check
    ``row_error`` and ``col_error`` against the precision needed in your
    units. Looser values such as 1e-6 need fewer sweeps; values below
    about 1e-14 may be unattainable in double precision.

    Limitations: a balanced table meets its totals but is not thereby a better
    estimate of the true table; only fixed cells and an exact zero diagonal are
    imposed during balancing, while other bounds are checked on the result; a
    total that needs a cell that is zero in the seed cannot be met; small
    totals of large cells are met only to the precision of the cells; and
    nearly decomposable tables can need many thousands of sweeps.

    In the Monte Carlo study of 10,240 tables, iGRAS 1.0 (CLSP-PI + pure GRAS)
    had a mean weighted absolute percentage error (WAPE) of 32.59% with small
    reporting errors and 34.80% with large ones, when the stated standard
    errors were correct. These figures include imputation. The study did not
    test GRAS alone. See the comparison of iGRAS 1.0 to 2.3 in the main iGRAS
    help.

    References
    ----------
    .. [1] Temurshoev, U., Miller, R. E., & Bouwmeester, M. C. (2013). A
       note on the GRAS method. Economic Systems Research, 25(3), 361-367.
    .. [2] Junius, T., & Oosterhaven, J. (2003). The solution of updating
       or regionalizing a matrix with both positive and negative entries.
       Economic Systems Research, 15(1), 87-96.
    .. [3] Deming, W. E., & Stephan, F. F. (1940). On a least squares
       adjustment of a sampled frequency table when the expected marginal
       totals are known. The Annals of Mathematical Statistics, 11(4),
       427-444.

    Examples
    --------
    >>> from igras import gras
    >>> g = gras([[4, -1, 3], [1, -5, -2]], [13.75, -8.5],
    ...          [8.5, -5.25, 2])
    >>> g.x.round(4).tolist()
    [[8.0, -0.25, 6.0], [0.5, -5.0, -4.0]]
    """
    r, c = _targets(b_row, b_col, tolerance, iterations)
    x = _array(seed, "seed")
    if x.shape != (r.size, c.size):
        raise IGRASInputError("seed dimensions do not match margins")
    lo, hi = _limits(bounds, x.shape, zero_diagonal)

    def scales(y):
        # Tolerance is relative to the largest of one, the target and the
        # free cells of that margin: a zero-net row of large cells cannot be
        # resolved below their spacing. Fixed cells are constants, not scale.
        z = np.where(lo == hi, 0, abs(y))
        return (np.maximum(1, np.maximum(abs(r), z.max(1))),
                np.maximum(1, np.maximum(abs(c), z.max(0))))

    def errors(y):
        dr, dc = abs(_margins(y, r)), abs(_margins(y.T, c))
        rs, cs = scales(y)
        within = (_within(dr, y, r, rs, tolerance).all() and
                  _within(dc, y.T, c, cs, tolerance).all())
        return (float(max((dr/rs).max(), (dc/cs).max())),
                float(dr.max()), float(dc.max()), within, dr == 0)

    with np.errstate(over="raise", divide="raise", invalid="raise"):
        initial = errors(x)[0]
        fixed = np.where(lo == hi, lo, 0)
        free = np.where(lo == hi, 0, x)
        u, v = -_margins(fixed, r), -_margins(fixed.T, c)
        p, n = np.maximum(free, 0), np.maximum(-free, 0)
        nr, nc = np.count_nonzero(free, axis=1), np.count_nonzero(free, axis=0)
        # If every edge of a row lies in a singleton column, the column
        # update cancels its row factor. Never form the transient cells:
        # a nonzero subnormal can otherwise round to zero before that step.
        shared = np.any(free[:, nc > 1] != 0, axis=1)
        rs, cs = scales(fixed)
        _support(p.any(1), n.any(1), u, _within(u, fixed, r, rs, tolerance))
        _support(p.any(0), n.any(0), v, _within(v, fixed.T, c, cs, tolerance))
        leaves = np.any(nr == 1) or np.any(nc == 1)
        tiny = leaves and any(
            np.any((z != 0) & (abs(z) < np.finfo(float).tiny))
            for z in (free, u, v))
        previous = None
        for sweep in range(int(iterations) + 1):
            y = p - n + fixed
            err, re, ce, within, exact = errors(y)
            if not np.array_equal(np.sign(p - n), np.sign(free)):
                raise FloatingPointError("GRAS lost a free-cell sign")
            if within:
                if np.any((y < lo) | (y > hi)):
                    raise IGRASInputError("balanced table violates bounds")
                _warn_missed(y, r, c)
                return GRASResult(y, True, sweep, initial, err, re, ce)
            if sweep == iterations:
                break
            # Only try the exact reduction for subnormal support or a
            # repeated, ineligible sweep. Never relax the stopping test.
            if leaves and (tiny or (previous is not None
                                    and np.array_equal(y, previous))):
                leaves = False
                forced = _forced_projection(free, fixed, r, c)
                if forced is not None:
                    p, n = np.maximum(forced, 0), np.maximum(-forced, 0)
                    continue
            if leaves:
                previous = y
            _project(p, n, u, shared & ~exact, nr)
            dc = _margins((p - n + fixed).T, c)
            _project(p.T, n.T, v, dc != 0, nc)
    raise RuntimeError(f"GRAS did not converge in {iterations} sweeps at "
                       f"tolerance {float(tolerance):g} (error {err:g}); "
                       "allow more sweeps or a looser tolerance")
