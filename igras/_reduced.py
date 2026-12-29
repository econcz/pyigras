"""Coordinated reduced CLSP-PI and GRAS, retaining whole-table margins."""
from types import SimpleNamespace
import numpy as np


def _require(ok, msg):
    if not ok:
        raise ValueError(msg)


def _axis(n, cap, shifted):
    first = max(1, min(n, cap)//2) if shifted else cap
    return [slice(0, min(first, n))]+[slice(j, min(n, j+cap)) for j in range(
        first, n, cap)]


def _size(x):
    return np.max(np.abs(x))


def _sums(x, plan):
    r, c = np.zeros(x.shape[0]), np.zeros(x.shape[1])
    for i, j in plan:
        y = x[i, j]
        r[i] += y.sum(axis=1)
        c[j] += y.sum(axis=0)
    return r, c


# Every block contributes to the same row and column residuals.
# A separate fit in each block would require extra totals.
def _fill(v, r, c, plan, zero):
    given = ~np.isnan(v)
    if given.all():
        return v.copy(), 0.
    v = np.where(given, v, 0.)
    u = max(_size(v), _size(r)/v.shape[1], _size(c)/v.shape[0])
    if not u:
        return v, 0.
    r, c = (r-v.sum(axis=1))/u, (c-v.sum(axis=0))/u
    x = np.zeros_like(v)
    p, old = x.copy(), 1.
    # CGLS on the residual equations. Observations are identity rows.
    for _ in range(4001):
        a, b = _sums(x, plan)
        g = -x*given
        for i, j in plan:
            g[i, j] += (r[i]-a[i])[:, None]+(c[j]-b[j])
        if zero:
            np.fill_diagonal(g, 0)
        err = _size(g)/max(1., _size(x), _size(r), _size(c))
        if err <= 2e-14:
            break
        norm = np.sum(g*g)
        p = g+(norm/old)*p
        a, b = _sums(p, plan)
        den = a@a+b@b+np.sum(p[given]**2)
        _require(np.isfinite(den) and den>0, "Reduced completion breakdown")
        x += (norm/den)*p
        old = norm
    else:
        raise ValueError("Reduced completion did not converge")
    x = v+x*u
    tol = 1e-12*_size(x)
    small = np.abs(x)<=tol
    x[small] = 0
    restore = small & given & (np.abs(v)<=tol)
    x[restore] = v[restore]
    return x, err


def _factor(p, n, b):
    _require(not np.any(((p==0)&(n==0)&(b!=0)) | ((p==0)&(n>0)&(b>=0)) |
                        ((n==0)&(p>0)&(b<=0))),
                            "Reduced GRAS: incompatible signs")
    z = np.ones_like(b)
    root = np.abs(b)/2+np.sqrt((b/2)**2+p*n)
    i = (b>=0)&(p>0)
    z[i] = root[i]/p[i]
    i = b<0
    z[i] = n[i]/root[i]
    _require(np.all(np.isfinite(z)&(z>0)), "Reduced GRAS: invalid factor")
    return z


# Use one multiplier per row and one per column, including rows
# and columns that cross a block boundary.
def _gras(x, r, c, plan):
    u = max(_size(x), _size(r), _size(c))
    _require(np.isfinite(u) and u>0, "Invalid reduced table")
    r, c, z = r/u, c/u, x/u
    def mass():
        return _sums(np.maximum(z, 0), plan), _sums(np.maximum(-z, 0), plan)
    for _ in range(1001):
        (pr, pc), (nr, nc) = mass()
        err = max(_size(pr-nr-r), _size(pc-nc-c))
        if err<=2e-14:
            break
        row = _factor(pr, nr, r)
        for i, j in plan:
            v = z[i, j]
            v[:] = np.maximum(v, 0)*row[i, None]+np.minimum(v, 0)/row[i, None]
        (_, pc), (_, nc) = mass()
        col = _factor(pc, nc, c)
        for i, j in plan:
            v = z[i, j]
            v[:] = np.maximum(v, 0)*col[j]+np.minimum(v, 0)/col[j]
    _require(err<=2e-14 and np.all(np.isfinite(z*u)&(np.sign(z*u)==np.sign(x))),
             "Reduced GRAS did not converge or lost a sign")
    return z*u, err


def tile_fit(v, r, c, ar, ac, size, zero, exact):
    size = np.asarray(size).ravel()
    _require(size.dtype.kind in "iuf" and size.size==2 and np.isfinite(
        size).all() and
             np.all((size>=3)&(size==np.floor(size))),
                 "Reduced size needs two integers >= 3")
    v = np.array(v, dtype=float, copy=True)
    _require(v.ndim==2 and v.size and not np.isinf(v).any(), "Invalid table")
    nr, nc = v.shape
    def vector(v, n):
        a = np.asarray(v, dtype=float)
        _require(a.size==n and np.isfinite(a).all() and a.squeeze().ndim<=1,
            "Invalid margin")
        return a.ravel()
    r, c = vector(r, nr), vector(c, nc)
    _require((ar is None)==(ac is None), "Supply both older totals")
    if zero:
        _require(np.all(np.isnan(v.diagonal())|(v.diagonal()==0)),
            "Reduced diagonal must be zero")
        np.fill_diagonal(v, 0)
    if ar is not None:
        ar, ac = vector(ar, nr), vector(ac, nc)
        if not np.isnan(v).any():
            _require(max(_size(v.sum(1)-ar), _size(v.sum(0)-ac))<=1e-6*max(1.,
                _size(ar), _size(ac)),
                     "Older totals differ from the table")
    else:
        ar, ac = r, c
    for a, b in [(ar, ac)]+([(r, c)] if exact else []):
        _require(abs(a.sum()-b.sum())<=1e-12*max(_size(a), _size(b)),
            "Reduced margins have different sums")
    def solve(offset):
        rows = _axis(nr, int(size[0])-1, offset)
        cols = _axis(nc, int(size[1])-1, offset)
        plan = [(i, j) for i in rows for j in cols]
        seed, loss = _fill(v, ar, ac, plan, zero)
        x, err = _gras(seed, r, c, plan) if exact else (seed, 0.)
        return seed, x, [*size, len(rows), len(cols), loss, err]
    seed, x, info = solve(False)
    other, y, _ = solve(True)
    gap = [_size(a-b)/max(1e-300, _size(a), _size(b)) for a, b in ((seed,
        other), (x, y))]
    _require(max(gap)<=1e-9, "Reduced estimates depend on partition")
    return SimpleNamespace(x_seed=seed, x=x, reduction=np.array(info+gap))


def igras_reduced(b_row, b_col, ival, reduced, *, a_row=None, a_col=None,
                  zero_diagonal=False):
    """Complete and balance a table using the same blocks.

    Parameters
    ----------
    b_row, b_col
        Current row and column totals.
    ival
        Earlier table. Leave unobserved cells missing.
    reduced
        Two integers, each at least 3. Count the row and column for totals. A
        block of size (4, 5) contains at most 3 by 4 cells.
    a_row, a_col
        Totals of the earlier table. Omit both to use the current totals for
        completion.

    Returns
    -------
    Result object
        x_seed is the completed table and x the GRAS prediction. reduction
        gives the dimensions, block counts, residuals and changes in the two
        tables after shifting the boundaries. See BAYES.md for the whole-table
        checks.

    Examples
    --------
    >>> from igras import igras_reduced
    >>> s = [100, 100]
    >>> f = igras_reduced(s, s, [[60, 40], [40, float("nan")]], (3, 3))
    >>> print(round(f.x[1, 1], 6))
    60.0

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
    the approximation. The figures retain the original results. The study did
    not compare block sizes. Each error refers to the whole table and includes
    the effect of completing the older table.
    """
    _require(zero_diagonal is False or zero_diagonal=="exact",
        "Invalid zero_diagonal")
    return tile_fit(ival, b_row, b_col, a_row, a_col, reduced,
        zero_diagonal=="exact", True)
