"""iGRAS 2: older totals, uncertain new totals, subtotals, standard errors.

``igras()`` comes here only if one of the new arguments is used. The four
steps are separate functions: ``_older``, ``_totals``, ``gras`` and
``_subtotals``. All of them work on the whole table, one vector entry per
cell (row by row). The weight of a cell is its size ``w = |y|``; zero and
fixed cells have weight 0 and drop out, and the signs of the cells cancel.
"""
from dataclasses import dataclass, field
from numbers import Integral, Real
from statistics import NormalDist
from types import SimpleNamespace
from warnings import catch_warnings, simplefilter

import numpy as np

from .balance import IGRASInputError, _limits, _real_array, _targets, gras
from .doubt import (_average, _first, _logistic, _logit, _model, _rough,
                    _trim)


@dataclass(frozen=True)
class Reconciliation:
    """What :func:`igras` did to the totals and subtotals.

    Attributes
    ----------
    rows, cols, subtotals : dict of np.ndarray
        ``given``, its stated standard error ``se_given``, the
        ``estimate``, its ``change`` in stated standard errors (NaN if
        exact), its new standard error ``se`` and its interval ``lower``,
        ``upper``. ``subtotals`` also has the final ``weight`` (1 = as
        stated) and, with ``doubt``, the probabilities ``p_report`` and
        ``p_table`` that the report or the sum of the table is wrong.
    g : float
        Common growth of the totals.
    tau : np.ndarray
        Standard deviations of the growth of the row and column totals.
    phi : float
        Size of the errors of an update (NaN if unknown).
    a, b : float
        Variance law ``a|x| + b x**2`` of a cell.
    factor : float
        Number by which the stated variances of the totals were
        multiplied (1 if their two sums agree well enough).
    updates : int
        Number of earlier updates used for the variance law.
    held : int
        Number of cells at a limit (no standard error there).
    rounds : int
        Rounds of the weights of the subtotals.
    reports : str
        "huber", "gls" or "bounded".
    level : float
        Level of the intervals.
    route : str
        How the older table was completed: "complete", "history" or
        "tmpinvi".
    notes : tuple of str
        Every fallback and correction, and the subtotals that do not fit, in
        words.
    doubt : tuple of float or None
        Prior probabilities of a wrong report and of a wrong sum of the table
        (None if the option ``doubt`` is off).
    """
    rows: dict
    cols: dict
    subtotals: dict
    g: float
    tau: np.ndarray
    phi: float
    a: float
    b: float
    factor: float
    updates: int
    held: int
    rounds: int
    reports: str
    level: float
    route: str
    notes: tuple = field(default_factory=tuple)
    doubt: tuple = None

    def __str__(self):
        def show(v):
            return ", ".join(f"{x:.3g}" for x in np.atleast_1d(v))

        def most(v):
            v = np.abs(v[~np.isnan(v)])
            return v.max() if v.size else 0.0

        text = ["iGRAS: " + {
            "complete": "complete older table",
            "history": "older table completed with an earlier table",
            "tmpinvi": "older table filled in by TMPinvi"}[self.route]]
        change = np.concatenate((self.rows["change"], self.cols["change"]))
        text.append("Totals: exact" if np.isnan(change).all() else
                    f"Totals: reconciled, largest change {show(most(change))}"
                    " stated standard errors")
        n = len(self.subtotals["given"])
        if n:
            text.append(
                f"Subtotals: {n} ({self.reports}), largest change "
                f"{show(most(self.subtotals['change']))} stated standard "
                f"errors, smallest weight "
                f"{show(self.subtotals['weight'].min())}")
        if self.doubt is not None:
            text.append(
                f"Doubt: prior shares {show(self.doubt)}; largest probability "
                "of a wrong report "
                f"{show(most(self.subtotals['p_report']))}, of a wrong sum of "
                f"the table {show(most(self.subtotals['p_table']))}")
        if self.updates:
            text.append(
                f"Learned from {self.updates} earlier update"
                f"{'s' if self.updates > 1 else ''}: tau {show(self.tau)}; "
                f"phi {show(self.phi)}; variance {show(self.a)}|x| + "
                f"{show(self.b)} x^2")
        return "\n".join(text + [f"Note: {note}" for note in self.notes])

    def summary(self):
        """The same text with the totals and subtotals one by one."""
        text = [str(self)]
        for part in ("rows", "cols", "subtotals"):
            v = getattr(self, part)
            if len(v["given"]):
                text += ["", part, " "*4 + "".join(f"{n:>11}" for n in v)]
                text += [f"{k + 1:>4}" + "".join(f"{x:>11.4g}" for x in line)
                         for k, line in enumerate(zip(*v.values()))]
        return "\n".join(text)


class _Sums:
    """Row and column sums of a table and what is needed of their matrix B."""

    def __init__(self, nr, nc):
        self.nr, self.nc, self.n, self.cells = nr, nc, nr + nc, nr*nc

    def of(self, x):
        """B x for every column of x: row sums, then column sums."""
        a = np.reshape(x, (self.nr, self.nc) + np.shape(x)[1:])
        return np.concatenate((a.sum(1), a.sum(0)))

    def back(self, m):
        """B'm for every column of m: m[i] + m[nr+j] at cell (i, j)."""
        m = np.asarray(m, dtype=float)
        a = m[:self.nr, None] + m[None, self.nr:]
        return a.reshape((self.cells,) + m.shape[1:])

    def gram(self, v):
        """B diag(v) B'."""
        v = np.reshape(v, (self.nr, self.nc))
        return np.block([[np.diag(v.sum(1)), v], [v.T, np.diag(v.sum(0))]])

    def quad(self, m):
        """b'Mb, where b is the column of B that belongs to the cell."""
        d, k = np.diag(m), self.nr
        return (d[:k, None] + d[None, k:] + m[:k, k:] + m[k:, :k].T).ravel()


def _root(g, tol):
    """V of the generalized inverse V V' of a symmetric matrix.

    It is scaled to a unit diagonal first, so that lines of very different
    size are treated alike.
    """
    d = np.sqrt(np.maximum(np.diag(g), 0))
    d[d == 0] = 1
    e, v = np.linalg.eigh((g + g.T) / (2*np.outer(d, d)))
    keep = e > tol*max(e.max(), 0)
    return v[:, keep] / d[:, None] / np.sqrt(e[keep])


def _pinv(g, tol):
    """The generalized inverse itself."""
    V = _root(g, tol)
    return V @ V.T


def _clean(v, size):
    """Variances v, computed as the difference of variances of a given size.

    What is below 1e-10 of this size is rounding noise.
    """
    return np.where((size > 0) & (v > 1e-10*size), v, 0)


def _size(P, N, B):
    """This size for b'P N P b (N: variances, not negative) at every cell.

    If it is itself zero but for rounding, the sum without signs gives the
    limit.
    """
    return np.maximum(B.quad(P @ N @ P), 1e-4*B.quad(abs(P) @ N @ abs(P)))


# ---- Step 1: complete the older table and learn from earlier ones --------

def _update(x, r, c, tol, it, size=0):
    """GRAS update of an earlier table.

    A line of one sign whose new total is zero becomes zero, the limit of
    the GRAS factor. Zero but for rounding is judged within the line: by
    its cells in x and by the known cells behind the new total (size: their
    sizes, added up by row and by column). A total of the other sign can
    only be rounding: there the largest total counts, too.
    """
    x, total, nr = x.copy(), np.concatenate((r, c)), len(r)
    most = abs(total).max()

    def lines(v):
        return np.concatenate((v.sum(1), v.sum(0)))

    while True:
        plus, minus = lines(x > 0) > 0, lines(x < 0) > 0
        right = total*(plus*1.0 - minus) > 0
        near = np.maximum(np.maximum(size, lines(abs(x))),
                          np.where(right, 0, most))
        zero = (plus != minus) & (abs(total) <= 1e-12*near)
        if not zero.any():
            break
        x[zero[:nr]] = 0
        x[:, zero[nr:]] = 0
        total[zero] = 0
    with catch_warnings():
        simplefilter("ignore")
        return gras(x, total[:nr], total[nr:], tol, it).x


def _nonnegative(q, u, sg, d, N, B, whole):
    """min sum (z - q)^2 / (2u) subject to B(sg z) = d and z >= 0.

    The cells are z = max(y, 0) with y - q = u sg (m[i] + m[j]), one
    multiplier m per line, and the function of m to be minimized consists of
    quadratic pieces: Newton steps, each to the exact minimum along its
    direction, end after a few steps. Kept is y and not m, which can be
    larger by many orders. N: separate blocks of missing cells, see
    _parts(); in each of them the totals d of the rows and of the columns
    agree. The gap of a line is compared with its size: a small line must
    not be lost beside a large one. whole: size of the lines with their
    known cells; a line may miss 1e-6 of it, because its total or its known
    cells are rounded.
    """
    nr = B.nr
    line, size = N.any(1), np.maximum(abs(d), B.of(q))
    limit = np.maximum(1e-8*size.max(), 1e-6*whole)

    def even(v, M):
        # Takes the difference between the rows and the columns of each part
        # (the columns of M) out of v, most of it from the large lines.
        return v - size*(M @ ((M.T @ v)/(abs(M).T @ size)))

    def parts(free):
        # Parts of a block that are connected by free cells; a line without
        # a free cell is a part of its own.
        M = _parts(free.reshape(nr, -1))
        return np.hstack((M, np.eye(B.n)[:, line & ~M.any(1)]))

    y = terms = best = q
    total, least, idle = d, np.inf, 0
    for _ in range(500):
        z = np.maximum(y, 0)
        sums = B.of(z)
        # Gaps of the lines, without the rounding noise in the sums of a
        # block and of a part. Free cells cannot close a gap between parts
        # (apart).
        M = parts(z > 0)
        g = even(B.of(sg*z) - total, N)
        e = M.T @ g
        apart = bool(np.any(
            abs(e) > 1e-14*(abs(M).T @ np.maximum(size, sums))))
        if not apart:
            g = even(g, M)
        gap = (abs(g[line])/np.maximum(size, 1e-4*sums)[line]).max()
        if gap < least:
            best, least, idle = z, gap, 0
        else:
            idle += 1
        if least <= 1e-15 or (idle >= 5 and least <= 1e-10):
            break
        # Newton step with the free cells, or the parts move against each
        # other until cells at zero open.
        use = (z > 0) != apart
        G = B.gram(u*use)
        p = (-M @ (_pinv(M.T @ G @ M, 1e-14) @ e) if apart else
             -_pinv(G, 1e-14) @ g)
        v, most = u*sg*B.back(p), u*B.back(abs(p))
        v[abs(v) <= 1e-14*most] = 0
        # The slope along p rises with the curvature sum(v^2/u) of the free
        # cells.
        w = np.divide(v**2, u, out=np.zeros(v.size), where=v != 0)
        start = -w[use].sum()
        if start == 0:
            break
        turn = np.flatnonzero((v != 0) & ((y > 0) == (v < 0)))
        turn = turn[np.argsort(-y[turn]/v[turn], kind="stable")]
        at = np.append(0, -y[turn]/v[turn])
        opens = np.where(v[turn] > 0, w[turn], 0)
        curve = (w[(y > 0) & (v > 0)].sum() + np.cumsum(np.append(0, opens))
                 + np.cumsum(np.append(0, (w[turn] - opens)[::-1]))[::-1])
        slope = start + np.append(0, np.cumsum(curve[:-1]*np.diff(at)))
        n = np.flatnonzero(slope < 0)[-1]
        if curve[n] > 0:
            s = at[n] - slope[n]/curve[n]
        else:
            # No cells with these signs have the totals: p proves it. If only
            # rounding is the cause, the smallest change of the totals helps.
            if (p*d).sum() > (abs(p)*limit).sum():
                break
            s = at[n]
            change = even(size*p, N)
            total = total + slope[n]*change/(change*p).sum()
        y = y + s*v
        terms = np.maximum(np.maximum(terms, abs(y)), s*most)
    if np.any(abs(B.of(sg*best) - d) > limit):
        raise IGRASInputError(
            "the missing cells cannot meet the totals a_row and a_col with "
            "the signs of the last earlier table; supply a cell that changed "
            "its sign")
    # Rounding noise in cells that are zero: small beside both of their lines
    # (with the known cells) and beside the start value of the cell or the
    # values that it has passed through.
    whole = np.maximum(whole, size)
    lines = np.minimum(whole[:nr, None], whole[None, nr:]).ravel()
    none = np.minimum(np.maximum(1e-10*terms, 1e-6*q), 1e-12*lines)
    return np.where(best > none, best, 0)


def _complete(A, miss, G, r, c, B):
    """Missing cells of the older table A with totals r and c.

    G is the last earlier table, updated to these totals: it gives the
    signs and sizes.
    """
    nr, a = B.nr, np.concatenate((r, c))
    big, least = abs(a).max(), 1e-9*abs(G).sum()
    sg = np.where(G < 0, -1.0, 1.0)
    # A cell that is zero in the earlier table starts from a small value.
    whole = max(abs(r.sum()), 1e-9*abs(r).sum())
    small = 1e-4*np.maximum(
        abs(np.outer(r, c))/(whole if whole > 0 else 1.0), least)
    q = np.where(G == 0, small, abs(G))
    A, miss = np.where(miss, 0, A), miss.copy()
    while True:
        # What the known cells leave of the totals. Zero but for rounding is
        # judged by the total and the known cells of the line.
        size = np.maximum(abs(a), B.of(abs(A).ravel()))
        d = a - B.of(A.ravel())
        d[abs(d) <= 1e-10*size] = 0
        # A cell that is alone in its row or column is given by the total,
        # and so is its sign.
        ni, nj = miss.sum(1), miss.sum(0)
        alone = np.argwhere(miss.T & ((ni == 1) | (nj[:, None] == 1)))
        if alone.size:
            j, i = alone[0]
            A[i, j] = d[i] if ni[i] == 1 else d[nr + j]
            miss[i, j] = False
            continue
        # Cells of one sign that must add up to zero are zero.
        plus, minus = (B.of((miss & (sg*s > 0)).ravel()*1.0) for s in (1, -1))
        zero = (d == 0) & ((plus == 0) != (minus == 0))
        if not zero.any():
            break
        miss &= (B.back(zero*1.0) == 0).reshape(miss.shape)
    # The totals may be rounded: a line without missing cells may miss its
    # total, and so the rests of a separate block of missing cells may
    # disagree. Their difference is spread in proportion to them; no sign
    # changes.
    full, N = plus + minus == 0, _parts(miss)
    q = np.where(miss, q, 0).ravel()
    u = np.where(miss.ravel(), np.maximum(q, least), 0)
    gap, rest = N.T @ d, abs(N).T @ abs(d)
    most = np.maximum(abs(d), B.of(q))[~full].max(initial=0)
    if (np.any(full & (abs(d) > 1e-6*big))
            or np.any(abs(gap) > np.maximum(np.minimum(1e-6*big, 1e-2*rest),
                                            1e-8*most))):
        raise IGRASInputError(
            "a_row and a_col disagree with the known cells of ival")
    if miss.any():
        d = d - abs(d)*(N @ (gap/np.where(rest > 0, rest, 1)))
        z = _nonnegative(q, u, sg.ravel(), np.where(full, 0, d), N, B, size)
        A = A + sg*z.reshape(A.shape)
    return A, u.reshape(A.shape), miss


def _growth(u, v):
    """Size-weighted variance of the log growth of the totals.

    Below 1e-24 it is rounding noise.
    """
    k = (u > 0) & (v > 0)
    if not k.any():
        return 0.0
    w, growth = u[k]/u[k].sum(), np.log(v[k]/u[k])
    tau2 = float((w*(growth - (w*growth).sum())**2).sum())
    return tau2 if tau2 > 1e-24 else 0.0


def _update_errors(g, x, skip, B):
    """Errors of a GRAS update g of a table that is known (x).

    Returns errors and sizes relative to the mean size, and leverages. A
    cell that fills its row and its column almost alone follows from their
    totals (leverage 1 but for rounding): it says nothing about the errors.
    """
    w = abs(g).ravel()
    if not w.any():
        return np.zeros((0, 3))
    m = w[w > 0].mean()
    h = w*B.quad(_pinv(B.gram(w), 1e-10))
    k = (w > 0) & ~skip.ravel() & (h < 1 - 1e-8)
    u = (g - x).ravel()
    u[abs(u) <= 1e-12*w] = 0
    return np.column_stack((u/m, w/m, h))[k]


def _law(d):
    """Variance law of these errors.

    A share c grows with the square of the size, the rest with the size.
    Most likely c on a grid; the smallest one if several are equally likely.
    """
    u, r, h = d.T
    if not u.any():
        return 0.0, 0.0
    best, law = np.inf, None
    for c in np.arange(21)/20:
        v = ((1 - c)*r + c*r**2)*(1 - h)
        s = (u**2/v).mean()
        f = v.size*np.log(s) + np.log(v).sum()
        if f < best - 1e-6:
            best, law = f, (s*(1 - c), s*c)
    return law


def _learn(tables, G, miss, B, tol, it):
    """What earlier tables teach about growth and errors.

    tables: earlier tables, oldest first, then the older table A itself.
    G is the update of the last earlier table to the totals of A.
    """
    n, A, O = len(tables), tables[-1], tables[-2]
    known, notes = ~miss & (G != 0), []

    def share(g, x, on):
        total = abs(g)[on].sum()
        return ((x - g)[on]**2).sum()/total if total > 0 else np.nan

    # Size of the errors, NaN if no cell of the older table is known. Then the
    # latest update of an earlier table tells it.
    phi = share(G, A, known) if G.any() else 0.0
    size = float(abs(G)[G != 0].mean()) if G.any() else 0.0
    errors = [_update_errors(G, A, miss, B)]
    updates = int(len(errors[0]) > 0)
    for k in (n - 2, n - 3):
        if k < 1:
            break
        x = tables[k]
        try:
            g = _update(tables[k-1], x.sum(1), x.sum(0), tol, it,
                        B.of(abs(x).ravel()))
        except (ValueError, ArithmeticError, RuntimeError):
            notes.append(f"earlier table {k} could not be updated to the "
                         "next one and was left out")
            continue
        if np.isnan(phi):
            phi = share(g, x, g != 0)
        errors.append(_update_errors(g, x, np.zeros(x.shape, bool), B))
        updates += int(len(errors[-1]) > 0)
    # Errors below 0.01% of a mean cell: a smaller phi would make step 4
    # almost singular, so that rounding decides.
    if np.isnan(phi):
        notes.insert(0, "no known older cell and no earlier update tells the "
                        "size of the update errors: phi is unknown")
    elif phi < 1e-8*size:
        phi = 1e-8*size
        notes.insert(0, ("the last earlier table predicts the older table"
                         if known.any() else
                         "an earlier table predicts the next one")
                     + " without error: phi was set to its lower limit")
    errors = np.concatenate(errors)
    law = _law(errors) if len(errors) else None
    if 0 < updates < 3:
        notes.append(f"standard errors rest on {updates} earlier update"
                     f"{'s' if updates > 1 else ''} instead of 3")
    if law is None:
        notes.append("no earlier update can be judged: no standard errors")
    tau2 = np.array([_growth(O.sum(s), A.sum(s)) for s in (1, 0)])
    return dict(tau2=tau2, phi=float(phi), law=law, updates=updates,
                size=size, notes=notes)


# ---- Step 2: reconcile the new totals ------------------------------------

def _parts(live):
    """Connected parts of the table: 1 for their rows, -1 for their columns.

    Within a part both sums of totals must agree.
    """
    a = np.arange(live.shape[0], dtype=float)
    while True:
        b = np.where(live, a[:, None], np.inf).min(0)
        new = np.minimum(np.where(live, b, np.inf).min(1), a)
        if (new == a).all():
            break
        a = new
    a[~live.any(1)] = np.inf
    ids = np.unique(a[np.isfinite(a)])
    return np.concatenate(((a[:, None] == ids)*1.0, (b[:, None] == ids)*-1.0))


def _line(k, nr):
    return f"row {k + 1}" if k < nr else f"column {k - nr + 1}"


def _totals(z, b, s, tau2, phi, conflict, tol, B, size=None):
    """Estimate of the totals as gain @ b.

    z: older table without its fixed cells; b, s: new totals and standard
    errors, net of fixed cells; size: sizes of the totals with fixed cells.
    S: variances of the totals, grow @ grow.T: covariance of the growth of
    the totals, rest: share of the prior estimate, I - gain before the gaps
    of the totals are closed.
    """
    nr, n = B.nr, B.n
    side = np.repeat([0, 1], [nr, n - nr])
    N = _parts((z != 0).reshape(nr, -1))
    b, s, notes = b.copy(), s.copy(), []
    empty = ~N.any(1)
    if size is None:
        size = np.maximum(1, abs(b))
    gone = np.flatnonzero(
        empty & (abs(b) > np.maximum(tol*size, 1e-14*abs(b).max())))
    if gone.size:
        if (s[gone] == 0).any():
            raise IGRASInputError(
                f"{_line(gone[s[gone] == 0][0], nr)} has no free cell but a "
                "nonzero exact total")
        notes += [f"{_line(k, nr)} has no free cell; its total was not used"
                  for k in gone]
    b[empty] = s[empty] = 0

    def gaps(b):
        return abs(N.T @ b).max(initial=0) > tol*max(1, abs(b).max())

    def whole(x):
        # Sums of cells of both signs can be zero but for rounding.
        return x.sum() if abs(x.sum()) > 1e-12*abs(x).sum() else 0.0

    sums = np.array([whole(b[side == 0]), whole(b[side == 1])])
    out = dict(gain=np.eye(n), rest=np.zeros((n, n)), S=s**2,
               grow=np.zeros((n, n)), g=np.nan, factor=1.0, notes=notes)
    if (s == 0).all():
        if gaps(b):
            if conflict == "error":
                raise IGRASInputError(
                    "inconsistent grand totals: state the standard errors of "
                    "the totals or use conflict='rescale'")
            if sums.prod() <= 0:
                raise IGRASInputError(
                    "grand totals of different sign cannot be rescaled")
            b = b*(sums.mean()/sums)[side]
            if gaps(b):
                raise IGRASInputError(
                    "the totals of a separate block of the table disagree")
            notes.append("both grand totals were rescaled to their mean")
        return dict(out, estimate=b)
    # A difference that is only rounding says nothing about the errors.
    gap = sums[0] - sums[1]
    if abs(gap) <= 1e-14*abs(b).sum():
        gap = 0.0
    factor = gap**2/(s**2).sum()
    if factor > 3.84:
        out["factor"], out["S"] = float(factor), factor*s**2
        notes.append(
            f"the grand totals differ by {np.sqrt(factor):.3g} standard "
            "errors of their difference: all stated standard errors of the "
            f"totals were multiplied by {np.sqrt(factor):.3g}")
    S = out["S"]
    # The remaining gap of a part is spread in proportion to the variances.
    v = (N**2*S[:, None]).sum(0)
    if np.any((v == 0) & (abs(N.T @ b) > tol*max(1, abs(b).max()))):
        raise IGRASInputError(
            "the exact totals of a separate block of the table disagree")
    # x/x and not x*(1/x): what exact totals determine has exactly no share.
    close = np.eye(n) - (S[:, None]*N/np.where(v > 0, v, np.inf)) @ N.T
    if tau2 is None:
        out["gain"] = close
        notes.append("no earlier table: the growth of the totals is taken as "
                     "unknown")
    else:
        if sums.mean()*whole(z) <= 0:
            raise IGRASInputError(
                "the grand totals of the older table and of the new totals "
                "must have the same sign")
        ratio = sums.mean()/whole(z)
        m, H = B.of(z)*ratio, B.gram(abs(z)*ratio)
        out["grow"] = H*np.sqrt(tau2[side])
        # The gap says nothing about the growth and is closed first: with it
        # Q is almost singular if the errors of the totals are small. The
        # errors that are left have the covariance S. Its diagonal is the sum
        # of the other entries: a difference of variances would lose digits.
        S = close*S
        np.fill_diagonal(S, 0)
        np.fill_diagonal(S, abs(S).sum(1))
        C = out["grow"] @ out["grow"].T + phi*H
        Q = _pinv(C + S, 1e-13)
        q = Q @ m
        out["g"] = float((q*(close @ b)).sum()/(q*m).sum())
        # Estimate: g m + C M b or, the same in exact arithmetic, b - S M b.
        # A line takes the form with the smaller variance: with a stated
        # error that is larger by many orders (an unknown total) the other
        # one has no digits.
        share = q/(q*m).sum()
        M = Q - np.outer(q, share)
        own = (np.diag(S) <= np.diag(C))[:, None]
        gain, rest = np.outer(m, share) + C @ M, S @ M
        out["gain"] = np.where(own, np.eye(n) - rest, gain) @ close
        out["rest"] = np.where(own, rest, np.eye(n) - gain)
    estimate = close @ (out["gain"] @ b)
    # Zero but for rounding is judged by the terms of this total: others may
    # be larger by many orders.
    none = (s > 0) & (abs(estimate)
                      <= 1e-14*(abs(close) @ (abs(out["gain"]) @ abs(b))))
    lost = np.flatnonzero(
        none & (abs(b) > np.maximum(s, 1e-10*B.of(abs(z)))))
    if lost.size:
        raise IGRASInputError(
            f"the total of {_line(lost[0], nr)} is lost in the rounding of "
            "much larger totals: state a smaller standard error for it")
    estimate[none] = 0
    return dict(out, estimate=estimate)


# ---- Covariance of the error of the balanced table -----------------------

# The errors have up to three independent sources: the update of the table
# (cell variances om), the new totals (errors S, growth of the totals grow)
# and the completion of the older table. Every source has the variances of
# the cells and of the totals (line), the product of its covariance matrix
# with a matrix x, and the size that the variances of the sums f of cells
# have before their errors cancel. Rounding noise is removed source by
# source: an error that is known and small, such as that of a rounded total,
# must not vanish beside a large one.
def _covariance(w, total, B):
    """Sources of the error of the balanced table: update(om) and totals."""
    def square(M, G):
        return ((M @ G)*M).sum(1)

    P, wide, gain = _pinv(B.gram(w), 1e-10), w[:, None], total["gain"]
    # The inverse is block diagonal. Rounding between two independent parts
    # can otherwise move the smaller one by more than its own size.
    N = _parts((w > 0).reshape(B.nr, -1))
    if N.shape[1] > 1:
        P[N @ N.T == 0] = 0
    J, rest = P @ gain, total["rest"]
    grow = _trim(rest @ total["grow"], abs(rest) @ abs(total["grow"]))
    of = (gain*total["S"]) @ gain.T + grow @ grow.T
    R = P @ of @ P
    size = w**2*_size(P, np.diag(np.diag(of)), B)
    totals = SimpleNamespace(
        cell=_clean(w**2*B.quad(R), size), line=np.diag(of),
        times=lambda x: wide*B.back(R @ B.of(wide*x)),
        size=lambda f: f(np.sqrt(size))**2)

    def update(om):
        G = B.gram(om)

        def times(x):
            z = om[:, None]*(x - B.back(J.T @ B.of(wide*x)))
            return z - wide*B.back(J @ B.of(z))

        return SimpleNamespace(
            cell=_clean(om - 2*w*om*B.quad(J) + w**2*B.quad(J @ G @ J.T), om),
            line=_clean(square(rest, G), square(abs(rest), G)), times=times,
            size=lambda f: f(om))

    def errors(om, miss):
        """The same errors as sums of independent ones of variance 1.

        They are u of the update and t of the totals. into(x): the sums x of
        cells as x + B'm, one column (x, m) each, where x is 0 in the cells of
        the tree; of(a): what these sums have of (u, t); size: size of the
        errors that an entry of a brings; free: cells that can move, not those
        that exact totals determine; out(e): change of the cells by e = (u, t).
        noise(a, size): rounding of the values of these sums, whose terms have
        this size. What the table misses of its totals (miss) belongs to it,
        because sums that the totals tie together differ by that much without
        reason.
        """
        cells, root = w.size, np.sqrt(om)[:, None]
        H = np.hstack((gain*np.sqrt(total["S"]), grow))
        # The totals of a part depend on each other: its least precise line
        # follows from the others, so that small errors stay apart.
        line = (H**2).sum(1) + square(rest, B.gram(om))
        last = np.where(N != 0, line[:, None], -1).argmax(0)
        side = N[last, np.arange(last.size)][:, None]
        tree = _tree(w, last, B)

        def into(x):
            m = np.zeros((B.n, x.shape[1]))
            for line, start, cell in tree:
                m[line] = x[cell] - m[start]
            return np.vstack(((x - B.back(m))*(wide > 0), m))

        def of(a):
            x = a[:cells]
            m = P @ B.of(wide*x)
            m = m + P @ B.of(wide*(x - B.back(m)))
            x = x - B.back(m)
            m = a[cells:] + m - N @ (side*m[last])
            return np.vstack((root*(x + B.back(rest.T @ m)), H.T @ m))

        def noise(a, size):
            return 1e-13*size + abs(a[cells:]).T @ miss

        def out(e):
            z = root*e[:cells]
            sums = B.of(z)
            more = rest @ sums + H @ e[cells:]
            more[last] -= side*(N.T @ more)
            for _ in range(2):
                z = z + wide*B.back(P @ (more - sums))
                sums = B.of(z)
            return z

        free = w > 0
        alone = np.flatnonzero(free & (1 - w*B.quad(P) <= 1e-8))
        one = np.zeros((cells, alone.size))
        one[alone, np.arange(alone.size)] = 1
        free[alone] = (of(into(one))**2).sum(0) > 0
        return SimpleNamespace(
            number=cells + H.shape[1], into=into, of=of, noise=noise, out=out,
            free=free, size=np.concatenate((root[:, 0], np.sqrt(line))))

    return SimpleNamespace(P=P, totals=totals, update=update, errors=errors)


def _imputation(w, P, D, u, o, B):
    """Errors from the completion of the older table.

    o: variances of the missing cells there, u: their weights, D: new over
    older size.
    """
    Q = _pinv(B.gram(u), 1e-10)
    A, Go, Gd, N = B.gram(D*u) @ Q, B.gram(o), B.gram(D*o), B.gram(D**2*o)
    size = D**2*o + w**2*_size(P, N, B)
    N = N - A @ Gd - Gd @ A.T + A @ Go @ A.T
    cell = _clean(
        w**2*B.quad(P @ N @ P)
        + D**2*(o - 2*u*o*B.quad(Q) + u**2*B.quad(Q @ Go @ Q))
        - 2*D*w*(o*(D*B.quad(P) - B.quad(P @ A))
                 - u*B.quad(Q @ (Gd - Go @ A.T) @ P)), size)

    def times(x):
        a = D[:, None]*(x - B.back(P @ B.of(w[:, None]*x)))
        a = o[:, None]*(a - B.back(Q @ B.of(u[:, None]*a)))
        a = D[:, None]*(a - u[:, None]*B.back(Q @ B.of(a)))
        return a - w[:, None]*B.back(P @ B.of(a))

    return SimpleNamespace(cell=cell, line=np.zeros(B.n), times=times,
                           size=lambda f: f(np.sqrt(size))**2)


def _sources(parts, L):
    """The same sources with their covariances of cells and subtotals.

    V: those of cells and subtotals, G: those of the subtotals, group:
    variances of the subtotals.
    """
    out = []
    for p in parts:
        V = p.times(L.T) if len(L) else np.zeros((L.shape[1], 0))
        G = L @ V
        group = _clean(np.diag(G), p.size(lambda x: L @ x))
        out.append(SimpleNamespace(**vars(p), V=V, G=G, group=group))
    return out


# ---- Step 4: subtotals and limits of the cells ---------------------------

# Step 4 changes the table by conditions: its subtotals, whose own errors have
# the standard deviations s, and cells that are held at a limit (s = 0).
# Conditions can depend on each other but for errors that are smaller by many
# orders, such as those of precise subtotals and totals. These errors decide
# then, and must not be lost in the rounding of the larger ones. Which
# conditions depend on each other is therefore found with the sums of cells
# themselves: they consist of whole numbers, so that zero is easy to see. Every
# sum is written as x + B'm: m is the part that the totals determine.

def _tree(w, roots, B):
    """Tree of the largest cells of every connected part of the table.

    It starts from the lines roots. Every step (line, start, cell) joins one
    more line to the line start by a cell.
    """
    w, tree = w.reshape(B.nr, B.nc), []
    most, near = np.zeros(B.n), np.zeros(B.n, int)
    inside = np.zeros(B.n, bool)
    for line in roots:
        while True:
            inside[line] = True
            v = np.zeros(B.n)
            if line < B.nr:
                v[B.nr:] = w[line]
            else:
                v[:B.nr] = w[:, line - B.nr]
            near[v > most] = line
            most = np.maximum(most, v)
            most[inside] = 0
            line = int(most.argmax())
            if most[line] == 0:
                break
            i, j = sorted((line, int(near[line])))
            tree.append((line, int(near[line]), i*B.nc + j - B.nr))
    return tree


def _settle(a, s, errors):
    """Independent combinations Y of the conditions a (one column (x, m) each).

    The first conditions have the own errors s. The combinations are
    uncorrelated errors of variance 1, with the coefficients Q on the
    independent errors of the table and on the own ones. So Y Y' is the inverse
    of the covariance matrix of the conditions. First elimination from the
    largest error down (steps S with the largest error in row): it keeps apart
    what differs by many orders. Then the combinations are made orthogonal from
    the smallest up.
    """
    n, k = a.shape

    def of(x):
        return np.vstack((errors.of(x[:n]), s[:, None]*x[n:n + s.size]))

    size = np.concatenate((errors.size, s, np.zeros(k - s.size)))
    whole = np.vstack((a, np.eye(k)))
    A, S, row = whole, np.zeros((n + k, 0)), []
    while A.shape[1]:
        # Column by column as in the other languages: the order matters if
        # several errors are equally large.
        j, i = divmod(int((abs(A)*size[:, None]).T.argmax()), len(A))
        if A[i, j]*size[i] == 0:
            break
        v, A = A[:, j], np.delete(A, j, 1)
        S, row = np.column_stack((S, v)), row + [i]
        f = A[i]/v[i]
        A = _trim(A - np.outer(v, f), abs(A) + np.outer(abs(v), abs(f)))
        A[i] = 0
    E = of(S)
    Q, Y = np.zeros((len(E), 0)), np.zeros((k, 0))
    for j in reversed(range(len(row))):
        q, y = E[:, j], S[n:, j]
        for _ in range(2):
            g = Q.T @ q
            q, y = q - Q @ g, y - Y @ g
        unit = np.sqrt((q**2).sum())
        Q, Y = np.column_stack((Q, q/unit)), np.column_stack((Y, y/unit))
    if A.shape[1]:
        # Exact conditions that depend on each other: contradictions are only
        # rounding and are averaged.
        d = np.sqrt((of(whole)**2).sum(0))[:, None]
        D = A[n:].copy()
        # The projection removes every multiple of a column of D. Take out
        # large multiples first, so that a small exact sum keeps its digits.
        for j in range(D.shape[1]):
            i = (abs(D[:, j])*d[:, 0]).argmax()
            v = D[:, j:j+1]/D[i, j]
            Z = Y - v*Y[i]
            take = (abs(Z)*d).max(0) < .5*(abs(Y)*d).max(0)
            Y[:, take] = Z[:, take]
            D[:, j+1:] -= v*D[i, j+1:]
        # As for Q above, start at the last column and orthogonalize twice.
        O = np.zeros((k, 0))
        for j in reversed(range(D.shape[1])):
            q = D[:, j]*d[:, 0]
            for _ in range(2):
                q = q - O @ (O.T @ q)
            O = np.column_stack((O, q/np.sqrt((q**2).sum())))
        Y = Y - O @ (O.T @ (Y*d))/d
    return SimpleNamespace(of=of, size=size, S=S, row=row, Q=Q, Y=Y)


def _pulled(W, a, force=None):
    """Forces of 1 that pull at the sums a of cells.

    e: change of the errors, share: what the conditions lose of their own
    forces. First what the conditions leave of the sums (a), then the
    conditions give way by their own errors. With force, the sums are added up
    in between, the largest force first: forces that hold each other must
    leave nothing, because the forces of precise subtotals are so large that
    their rounding alone would move the table. each: share of every single
    force.
    """
    A = np.vstack((a, np.zeros((len(W.Y), a.shape[1]))))
    R, f = W.S[W.row], A[W.row]
    for j in range(len(W.row)):
        f[j] /= R[j, j]
        f[j+1:] = _trim(f[j+1:] - np.outer(R[j+1:, j], f[j]),
                        abs(f[j+1:]) + np.outer(abs(R[j+1:, j]), abs(f[j])))
    A = _trim(A - W.S @ f, abs(A) + abs(W.S) @ abs(f))
    A[W.row] = 0

    def given(A):
        E = W.of(A)
        g, loss = W.Q.T @ E, A[len(a):]
        share = _trim(W.Y @ g - loss, abs(W.Y) @ abs(g) + abs(loss), 1e-12)
        return SimpleNamespace(a=A, e=E - W.Q @ g, share=share)

    if force is None:
        return given(A)
    total = np.zeros((len(A), 1))
    for j in np.argsort(-abs(force), kind="stable"):
        v = A[:, [j]]*force[j]
        total = _trim(total + v, abs(total) + abs(v), 1e-12)
    return SimpleNamespace(e=given(total).e, each=given(A).share*force)


def _total(v):
    """Sums of the rows of v, the largest numbers first.

    Numbers that cancel leave nothing, so that the small ones after them
    count.
    """
    total = np.zeros(len(v))
    order = np.argsort(-abs(v), axis=1, kind="stable")
    for x in np.take_along_axis(v, order, 1).T:
        total = _trim(total + x, abs(total) + abs(x), 1e-12)
    return total


def _add(W, r):
    """W with one more condition, for which r is the result of _pulled()."""
    unit = np.sqrt((r.e**2).sum())

    def more(M, v, one):
        last = np.append(np.zeros(M.shape[1]), one)
        return np.vstack((np.hstack((M, v)), last))

    return SimpleNamespace(
        of=W.of, size=np.append(W.size, 0),
        row=W.row + [int((abs(r.a[:, 0])*W.size).argmax())],
        S=more(W.S, r.a, 1.0), Q=np.hstack((W.Q, r.e/unit)),
        Y=more(W.Y, -r.share/unit, 1/unit))


def _subtotals(y, lines, errors, L, b, s, lo, hi, reports, tol, slack, size):
    """Move the balanced table y to the subtotals b and into its limits.

    L: cells of the subtotals, s: their standard errors, lines: variances of
    the totals, errors: errors of the table as independent ones. A limit that
    is missed by at most tol counts as met; a cell that exact information
    determines may miss it by slack. size: size of the values in the gaps of
    the subtotals. A gap that is only their rounding is none, however precise
    the subtotals are. Returns the table, the gain of the subtotals, their
    variances, the number of rounds, what exact information determines, and the
    number of the subtotal that fits least (0 if the table and the subtotals
    agree within their errors).
    """
    none = "no table meets the exact totals, exact subtotals and bounds"
    w, k, A = abs(y), b.size, errors.into(L.T)
    # Subtotals and cells without errors are determined by exact information:
    # they cannot move the table and cannot move.
    g = (errors.of(A)**2).sum(0)
    use, gap, noise = g > 0, b - L @ y, errors.noise(A, size)
    with np.errstate(over="ignore", invalid="ignore"):
        absurd = (s > 0) & use & (abs(gap)*g/(g + s**2) > 1e6*w.max())

    def fail(text, far):
        # Such a near subtotal leaves no digits for all the others.
        p = np.flatnonzero(absurd & (far == 0))
        if p.size:
            text = (f"subtotal {p[0] + 1} is too far from the table to be "
                    "used: check its value and its unit")
        raise IGRASInputError(text)

    def change(e):
        return errors.out(e[:errors.number])*errors.free[:, None]

    def missed(x):
        return np.flatnonzero((s == 0) & (
            abs(b - L @ x) > 1e-6*np.maximum(abs(b), L @ w)))

    def solution(v, far, W=None):
        # Table for subtotals with the standard errors v. Those that are far
        # pull it up (far 1) or down (-1) with the constant force limit/s
        # instead. The limits follow by the dual active-set method of Goldfarb
        # and Idnani (1983): the cell that misses its limit most is pulled
        # there; a cell at a limit that loses its force on the way is let go.
        # W: _settle() of the near subtotals, if it is known already.
        near = np.flatnonzero(use & (far == 0))
        pulls = np.flatnonzero(use & (far != 0))
        f, n = far[pulls]*limit[pulls]/s[pulls], near.size
        held, side, nu = [], np.zeros(0), np.zeros(0)
        held_a = A[:, :0]

        def settled():
            return _settle(np.hstack((A[:, near], held_a)), v[near], errors)

        def ends():
            return np.where(side > 0, lo[held], hi[held])

        def state(W):
            # Table and forces from all conditions; parts: forces that hold
            # the gaps, and what every far one adds to them
            end = ends()
            rough = np.append(noise[near],
                              errors.noise(held_a, abs(end) + w[held]))
            with np.errstate(over="ignore"):
                h = _trim(W.Y.T @ np.append(gap[near], end - y[held]),
                          abs(W.Y).T @ rough, 1)[:, None]
            if not np.isfinite(h).all():
                fail(none, far)
            e = W.Q @ h
            # GLS uses forces only at cell limits. The unused forces of
            # contradictory, very precise reports may overflow.
            parts = (W.Y[n:] if reports == "gls" else W.Y) @ h
            if pulls.size:
                r = _pulled(W, A[:, pulls], f)
                e, parts = e + r.e, np.hstack((parts, -r.each))
            # The bounds loop checks for a trial outside the range of floats.
            with np.errstate(over="ignore", invalid="ignore"):
                trial = y + change(e)[:, 0]
            force = _total(parts)
            at_limit = force if reports == "gls" else force[n:]
            return SimpleNamespace(W=W, x=trial, parts=parts, force=force,
                                   held_force=at_limit)

        def leave(j):
            nonlocal side, nu, held_a
            del held[j]
            side, nu = np.delete(side, j), np.delete(nu, j)
            held_a = np.delete(held_a, j, 1)

        def again():
            nonlocal z, W, x, nu, sure
            while True:
                z = state(settled())
                nu = side*z.held_force
                # A cell that is pulled away from its limit is let go.
                with np.errstate(divide="ignore", invalid="ignore"):
                    off = -nu/(z.W.Y[n:]**2).sum(1) - small[held]
                off = np.where(np.isnan(off), -np.inf, off)
                if off.max(initial=-np.inf) <= 0:
                    break
                leave(int(off.argmax()))
            W, x, nu, sure = z.W, z.x, np.maximum(nu, 0), True

        first = z = state(settled() if W is None else W)
        # Whether exact information contradicts itself does not depend on the
        # pulls, which can move the table very far before they are settled.
        judge = not pulls.size
        if judge and missed(z.x).size:
            fail(f"exact subtotal {missed(z.x)[0] + 1} contradicts the totals "
                 "or the other exact subtotals", far)
        W, x = z.W, z.x
        # On the way table, forces and W are changed step by step (sure
        # False). Nothing is concluded from them before they are calculated
        # anew.
        sure, small, steps = True, tol.copy(), 20*y.size + 100
        while True:
            if not np.isfinite(x).all():
                fail(none, far)
            over = np.maximum(lo - x, x - hi) - small
            over[held] = -np.inf
            wide = abs(x).max() > 1e4*w.max()
            p = int(over.argmax())
            if over[p] <= 0:
                if sure:
                    break
                again()
                continue
            steps -= 1
            if not steps:
                fail(none, far)
            up, own = 1.0 if lo[p] > x[p] else -1.0, 0.0
            cell = np.zeros((y.size, 1))
            cell[p] = 1
            cell = errors.into(cell)
            r = _pulled(W, cell)
            # If the held cells determine this one, use their limits directly.
            # Two large pulls can otherwise exchange the same limits.
            if sure and wide and not n and len(held) and not r.e.any():
                at = y[p] + r.share[:, 0] @ (ends() - y[held])
                if np.isfinite(at) and max(lo[p] - at, at - hi[p]) <= small[p]:
                    x[p] = at
                    continue
            while True:
                way = up*change(r.e)[:, 0]
                loss = up*side*r.share[n:, 0]
                full = (max(lo[p] - x[p], x[p] - hi[p])/(up*way[p])
                        if up*way[p] > 0 else np.inf)
                back = np.full(loss.size, np.inf)
                back[loss > 0] = nu[loss > 0]/loss[loss > 0]
                step = min(full, back.min(initial=np.inf))
                if step == np.inf:
                    break
                if full < np.inf:
                    x = x + step*way
                nu, own = nu - step*loss, own + step
                if step == full:
                    break
                leave(int(back.argmin()))
                W, sure = settled(), False
                r = _pulled(W, cell)
            if step == np.inf:
                if not sure:
                    again()
                    continue
                # Exact information determines this cell: it can only miss its
                # limit by rounding.
                if judge and over[p] > slack[p]:
                    fail(none, far)
                small[p] = np.inf
                continue
            W, sure = _add(W, r), False
            held.append(p)
            side, nu = np.append(side, up), np.append(nu, own)
            held_a = np.hstack((held_a, cell))
            # Cells that come back from very far away have lost their digits.
            if wide:
                again()
        x = np.minimum(np.maximum(x, lo), hi)
        x[held] = ends()
        if judge and missed(x).size:
            fail(none, far)
        if reports == "gls":
            return SimpleNamespace(x=x, near=near, W=first.W, s1=v**2)
        # A precise subtotal is missed by less than the rounding of its value.
        r = b - L @ x
        r[near] = v[near]**2*z.force[:n]
        # What the near ones would miss if they pulled with the constant force:
        # what is left of their force beside it decides, also if they hold a
        # far one with the same large force.
        free = abs(r)
        if n:
            most = np.divide(limit, s, out=np.zeros(k), where=s > 0)[near]
            rest = _total(np.column_stack(
                (-most, np.sign(z.force[:n, None])*z.parts[:n])))
            with np.errstate(divide="ignore", invalid="ignore"):
                free[near] = (limit*s)[near] + rest/(z.W.Y[:n]**2).sum(1)
        return SimpleNamespace(x=x, r=r, free=free, near=near, W=first.W,
                               s1=v**2)

    # Y Y' is the inverse of the covariance matrix of the gaps. Do the
    # subtotals fit the table? The squares of their m independent combinations
    # have the sum Q, with the mean m. fit: gap of a subtotal, given all
    # others, in standard errors.
    near = np.flatnonzero(use)
    W = _settle(A[:, near], s[near], errors)
    own = np.sqrt((W.Y**2).sum(1))
    # An unrepresentable standardized gap gives an infinite sum of squares.
    # The check of feasibility uses the near subtotals in state().
    with np.errstate(over="ignore"):
        part = _trim(W.Y.T @ gap[near], abs(W.Y).T @ noise[near], 1)
    alone = (s > 0) & ~use
    fit = np.divide(_trim(gap, noise, 1), s, out=np.zeros(k), where=alone)
    m = W.Y.shape[1] + alone.sum()
    with np.errstate(over="ignore"):
        Q = (part**2).sum() + (fit**2).sum()
    # Divide first: the product with a very precise Y could be too large.
    fit[near] = (W.Y/np.maximum(own, 1e-300)[:, None]) @ part
    worst = 0
    if Q > 3.84*m:
        largest = abs(fit).max()
        worst = (_first(abs(fit), 1e-9*largest) if np.isfinite(largest)
                 else int(abs(fit).argmax())) + 1
    limit = np.full(k, 1.345)
    if reports == "bounded":
        # The pull of a subtotal is at most that of a gap of 1.96 standard
        # errors.
        limit[near] = np.minimum(1.345, 1.96*s[near]*own)
        limit[s == 0] = 1.345
    # A subtotal that would move the table absurdly far starts as a far one.
    far = np.zeros(k) if reports == "gls" else np.sign(gap)*absurd
    z, rounds = solution(s, far, None if far.any() else W), 1
    if reports != "gls" and (s > 0).any():
        # A subtotal further than limit standard errors from the table is far.
        # The right ones are found by exchange: all wrong ones at once as long
        # as their number falls (with three more tries), otherwise only the
        # last one, which always ends. At the edge a subtotal counts as far
        # first. A miss that is only rounding does not count.
        edge = limit*s
        enter = edge*(1 - 1e-9)
        fewest, tries, seen = np.inf, 0, set()
        while True:
            r = z.r
            wrong = np.flatnonzero(np.where(
                far == 0, (s > 0) & (z.free > np.maximum(enter, noise)),
                far*r < np.maximum(edge, noise)*(1 - 1e-9)))
            if not wrong.size:
                break
            if rounds == 1000:
                raise RuntimeError("the weights of the subtotals did not "
                                   "settle")
            if wrong.size < fewest:
                fewest, tries = wrong.size, 3
            elif tries > 0:
                tries -= 1
            else:
                wrong = wrong[-1:]
                # A state can only come again if rounding decides at the edge:
                # then the table is the same on both sides of it.
                if tuple(far) in seen:
                    edge[wrong] = 2*edge[wrong] + noise[wrong]
                seen.add(tuple(far))
            back = wrong[far[wrong] != 0]
            far[wrong] = np.sign(r[wrong])
            far[back] = 0
            enter[back] = edge[back]*(1 + 1e-9) + noise[back]
            z = solution(s, far)
            rounds += 1
        if far.any():
            # Their variances give the same table and the standard errors.
            z = solution(np.sqrt(np.maximum(
                s**2, abs(far)*s*abs(r)/limit)), np.zeros(k))
    K = np.zeros((y.size, k))
    if z.near.size:
        K[:, z.near] = change(z.W.Q) @ z.W.Y.T
    exact = ~errors.free, lines == 0, ~use | (s == 0)
    return z.x, K, z.s1, rounds, exact, worst


def _cell_limits(y, lo, hi):
    """Limits of the free cells.

    Signs are kept (at least 1e-4 of the size of a cell, or 1% of a tighter
    bound) and the bounds of the user hold.
    """
    up, down = y > 0, y < 0
    if np.any((up & (hi <= 0)) | (down & (lo >= 0))
              | ((y == 0) & ((lo > 0) | (hi < 0)))):
        raise IGRASInputError("bounds contradict the sign of a cell")
    low = np.where(up, np.maximum(lo, np.minimum(1e-4*y, 1e-2*hi)), lo)
    high = np.where(down, np.minimum(hi, np.maximum(1e-4*y, 1e-2*lo)), hi)
    return np.where(y == 0, 0, low), np.where(y == 0, 0, high)


# ---- Standard errors -----------------------------------------------------

def _standard_errors(parts, L, K, s1, B, exact):
    """Standard errors of cells, totals and subtotals after step 4.

    parts: result of _sources(), K: gain of the subtotals, s1: their variances
    in the last round. exact: what exact information determines, it has no
    error.
    """
    out = []
    for name, f, none in zip(("cell", "line", "group"),
                             (lambda x: x, B.of, lambda x: L @ x), exact):
        k = f(K)
        v = k**2 @ s1
        for p in parts:
            d = getattr(p, name)
            if len(L):
                d = _clean(d + (k*(k @ p.G - 2*f(p.V))).sum(1), p.size(f))
            v = v + d
        out.append(np.sqrt(np.where(none, 0, v)))
    return out


def _interval(x, se, level):
    """Interval of a given level around the estimates."""
    # Not (1 + level)/2, which can be 1 but for rounding
    z = -NormalDist().inv_cdf((1 - level)/2)
    return x - z*se, x + z*se


# ---- Doubtful subtotals ---------------------------------------------------

def _doubt(y, errors, L, b, s, share, sources, size, within):
    """Which figure is wrong where a subtotal and the table disagree?

    The subtotals b (standard errors s, cells L, size of the values size) and
    the balanced table y with its errors (as independent ones). share: prior
    probabilities, sources: result of _sources(), within: moves a table into
    the limits of the cells, given the standard errors of the subtotals.
    Returns the probabilities that a report or the value of the table is
    wrong, the mean x of all patterns (see doubt.py), and what _doubt_errors()
    needs.
    """
    k, A, gap = b.size, errors.into(L.T), b - L @ y
    use = (errors.of(A)**2).sum(0) > 0
    p = np.flatnonzero((s > 0) & (abs(gap) > 1e100))
    if p.size:
        raise IGRASInputError(
            f"doubt: subtotal {p[0] + 1} is too far from the table, check its "
            "value and its unit")
    noise = errors.noise(A, size)
    sure = np.flatnonzero(use & (s == 0))
    open_ = np.flatnonzero(use & (s > 0))

    def change(W):
        # Rounding of what cancels would be multiplied by the size of a wrong
        # figure.
        e = errors.out(W.Q[:errors.number])*errors.free[:, None]
        return _trim(e @ W.Y.T, abs(e) @ abs(W.Y).T, 1e-12)

    # What the exact subtotals leave of the others: errors E, variances g,
    # gaps d
    W = _settle(A[:, sure], s[sure], errors)
    E = _pulled(W, A[:, open_]).e[:errors.number]
    g, pull = (E**2).sum(0), change(W)
    d = (gap - L @ (pull @ gap[sure]))[open_]
    # Beyond this the numbers would leave the range of the computer.
    with np.errstate(over="ignore"):
        p = np.flatnonzero(
            (g > 0) & (np.maximum(abs(d), s[open_])**3 > 1e300*g))
    if p.size:
        p = p[0]
        n = open_[p] + 1
        raise IGRASInputError(
            (f"doubt: subtotal {n} is too far from the table"
             if abs(d[p]) >= s[open_[p]] else
             f"doubt: the standard error of subtotal {n} is too large for "
             "the table") + ", check its value and its unit")
    # A report of a sum that exact information determines says nothing about
    # the other sums: far away, only its rounding would reach them.
    both = np.concatenate((sure, open_[g > 0]))
    # Smaller standard errors of the reports would only cost digits: the logs
    # of the weights grow with (d/f)^2, and what the other subtotals add to
    # them has to stay visible.
    f = s.copy()
    f[open_] = np.maximum(np.maximum(s[open_], 1e-6*np.sqrt(g)),
                          1e-6*abs(d)*(g > 0))

    def settled(f):
        # Independent combinations of the gaps for the standard errors f
        W = _settle(A[:, both], f[both], errors)
        Y = np.zeros((k, W.Y.shape[1]))
        Y[both] = W.Y
        return SimpleNamespace(
            Q=W.Q, Y=Y, h=_trim(Y.T @ gap, abs(Y).T @ noise, 1))

    W = settled(f)
    Y, K = W.Y, change(W)
    report, table, shift = np.zeros((3, k))
    # A sum that exact information determines: only its reports can be wrong.
    known = (s > 0) & ~use
    known[open_[g == 0]] = True
    z = _trim(gap, noise, 1)
    z[open_] = _trim(
        d, (noise + abs(L) @ (abs(pull) @ noise[sure]))[open_], 1)
    z = z[known]/s[known]
    if share[0] > 0:
        with np.errstate(over="ignore"):
            report[known] = _logistic(
                _logit(share[0]) - np.log(10) + 0.495*z**2)
    on, v = open_[g > 0], s.copy()
    T, row, coef = np.zeros((0, k)), np.zeros(0, int), np.zeros(0)
    q = SimpleNamespace(A=np.zeros((len(sources) + 1, 0, 0)), near=False)
    if on.size:
        E = E[:, g > 0]
        G = _trim(E.T @ E, abs(E).T @ abs(E), 1e-12)
        D = _model(G, f[on], Y[on], share, d[g > 0], s[on])
        S = np.array([p.G for p in sources] + [np.diag(s**2)])
        N = _trim(Y.T @ S @ Y, abs(Y).T @ abs(S) @ abs(Y), 1e-12)

        def rough():
            least = f.copy()
            least[on] = np.maximum(f[on], 1e-2*np.sqrt(np.diag(G)))
            W = settled(least)
            return _rough(D, G, least[on], W.Y, on, W.h)

        q = _average(D, W.h, N, rough, S)
        T = q.T @ Y.T
        if q.more is not None:
            T = T + q.more
        if D.reports:
            report[on] = q.p[:on.size]
        if D.tables:
            table[on] = q.p[D.reports + D.sum]
        row, coef = on[D.at], D.coef
        np.add.at(shift, row, coef*q.a)
        v[on] = 1/np.sqrt((1 - report[on])/f[on]**2
                          + report[on]/(f[on]**2 + D.more**2))
    return SimpleNamespace(
        report=report, table=table, near=q.near,
        x=within(y + K @ (gap + shift), v), K=K, T=T, row=row, coef=coef,
        A=q.A)


def _doubt_errors(parts, L, q, s, x, w, B, exact):
    """Standard errors with doubt.

    Variance of the mean of all patterns (sources of the errors, errors of the
    subtotals and of wrong figures, differences between the patterns) and the
    square of its distance from the final table x. q: result of _doubt(); the
    other arguments as in _standard_errors().
    """
    out = []
    for name, f, none in zip(("cell", "line", "group"),
                             (lambda x: x, B.of, lambda x: L @ x), exact):
        k = _trim(f(q.K), f(abs(q.K)), 1e-12)
        t = k[:, q.row]*q.coef
        mean = k + t @ q.T

        def brought(N, A):
            # Variance that errors of the gaps with the covariance matrix N
            # bring
            N = k @ N
            return ((N*k).sum(1) + 2*((N @ q.T.T)*t).sum(1)
                    + ((t @ A)*t).sum(1))

        v = np.maximum(brought(np.diag(s**2), q.A[-1]), 0)
        for p, A in zip(parts, q.A):
            v = v + _clean(getattr(p, name) + brought(p.G, A)
                           - 2*(mean*f(p.V)).sum(1), p.size(f))
        d = f(q.x - x)
        least = 1e-12*f(w) + 1e-14*f(abs(q.x - x))
        v = v + np.where(abs(d) > least, d**2, 0)
        out.append(np.sqrt(np.where(none, 0, v)))
    return out


# ---- Inputs, order of the steps and result -------------------------------

def _denoised(x, prior):
    """The first-stage fit without rounding noise.

    A cell of at most 1e-12 of the largest one gets its known value (prior),
    if the fit has not changed it, and is zero otherwise.
    """
    x = x.copy()
    none = 1e-12*abs(x).max()
    noise = abs(x) <= none
    if prior is None:
        prior = np.zeros(x.shape)
    known = noise & (abs(x - prior) <= none)
    x[noise] = 0
    x[known] = prior[known]
    return x


def _numbers(x, n, name):
    try:
        a = np.asanyarray(x)
        if a.dtype.kind == "b" or (a.dtype.kind == "O" and any(
                isinstance(u, (bool, np.bool_)) for u in a.flat)):
            raise ValueError
        v = _real_array(x)
    except (TypeError, ValueError, OverflowError):
        v = np.zeros(0)
    # In a matrix with several rows and columns the order would decide.
    if sum(k > 1 for k in v.shape) > 1:
        raise IGRASInputError(f"{name} must be a vector, not a matrix")
    if x is None or v.size != n or not np.isfinite(v).all():
        raise IGRASInputError(f"{name} must hold {n} finite numbers")
    return v.ravel().copy()


def _stated(x, n, name):
    """Standard errors: none = exact, one number for all or one per entry."""
    if x is None:
        return np.zeros(n)
    if np.size(x) == 1:
        x = np.full(n, np.reshape(x, -1)[0])
    v = _numbers(x, n, name)
    if (v < 0).any():
        raise IGRASInputError(f"{name} must not be negative")
    # Their squares have to be numbers.
    if np.any((v > 0) & ((v < 1e-100) | (v > 1e100))):
        raise IGRASInputError(f"{name} must be 0 or between 1e-100 and 1e+100")
    return v


def _table(x, shape, name, complete=True):
    if x is None and not complete:
        return np.full(shape, np.nan)
    try:
        # None is a missing cell.
        v = _real_array(x, open_ends=True).copy()
    except (TypeError, ValueError, OverflowError):
        v = np.zeros(0)
    if (v.shape != shape or np.isinf(v).any()
            or (complete and np.isnan(v).any())):
        raise IGRASInputError(
            f"{name} must be a{' complete' if complete else ''} finite "
            f"numeric {shape[0]} x {shape[1]} matrix")
    return v


def _selection(sub, k, cells):
    """Cells of the subtotals, row by row."""
    if not k:
        return np.zeros((0, cells))
    try:
        v = np.atleast_2d(_real_array(sub))
    except (TypeError, ValueError, OverflowError):
        v = np.zeros((0, 0))
    if (v.shape != (k, cells) or not np.isin(v, (0, 1)).all()
            or not v.any(1).all()):
        raise IGRASInputError(
            "sub must hold 0 and 1, with one row per subtotal and one column "
            f"per cell ({k} x {cells})")
    return v


def _older(ival, a_row, a_col, history, b, seed_fit, bounds_of, solver,
           hooked, impute, update, zero_diagonal, tol, it, B):
    """Step 1. seed_fit(r, c, hook) is the TMPinvi call of version 1.0."""
    nr, shape = B.nr, (B.nr, B.nc)
    exact = isinstance(zero_diagonal, str) and zero_diagonal == "exact"
    zero = "exact" if exact else False
    # The same values as in version 1.0: a number counts, 0 is False.
    if not exact and (not isinstance(zero_diagonal, (Real, np.bool_))
                      or zero_diagonal != zero_diagonal):
        raise IGRASInputError("zero_diagonal must be True, False or 'exact'")
    prior = _table(ival, shape, "ival", complete=False)
    if not impute and np.isnan(prior).any():
        raise IGRASInputError(
            "with impute=False, ival must be complete, real and finite")
    limits = None
    if not hooked:
        limits = _limits(bounds_of(prior.copy()), shape, zero)
        prior[np.isnan(prior) & (limits[0] == 0) & (limits[1] == 0)] = 0
    miss = np.isnan(prior)
    given = a_row is not None or a_col is not None
    if given:
        a = np.concatenate((_numbers(a_row, nr, "a_row"),
                            _numbers(a_col, B.nc, "a_col")))
    if history is None:
        history = []
    elif getattr(history, "ndim", 0) == 2:
        history = [history]
    try:
        history = list(history)
    except TypeError:
        raise IGRASInputError("history must be a list of matrices") from None
    history = [_table(x, shape, f"history[{k}]")
               for k, x in enumerate(history)]
    route = ("complete" if not miss.any() else
             "history" if given and history else "tmpinvi")
    out = dict(route=route, prior=prior, fit=None, notes=[], learned=None,
               u=None, open=None)
    if route == "tmpinvi":
        r = a if given else b
        rescaled = False
        if not given:
            sums = np.array([b[:nr].sum(), b[nr:].sum()])
            if abs(sums[0] - sums[1]) > tol*max(1, abs(b).max()):
                if sums.prod() <= 0:
                    raise IGRASInputError(
                        "grand totals of different sign cannot be rescaled")
                r = b*np.repeat(sums.mean()/sums, [nr, B.nc])
                rescaled = True
        elif abs(a[:nr].sum() - a[nr:].sum()) > tol*max(1, abs(a).max()):
            raise IGRASInputError("a_row and a_col have different sums")

        def hook(values):
            nonlocal limits
            out["prior"] = prior if values is None else values.copy()
            pairs = bounds_of(values)
            limits = _limits(pairs, shape, zero)
            if not given:
                return pairs
            # The bounds belong to the new table; only its zeros hold in
            # both.
            z = (limits[0] == 0) & (limits[1] == 0)
            return [(0, 0) if k else (None, None) for k in z.ravel()]

        fit = seed_fit(r[:nr], r[nr:], hook)
        if np.any(fit.replaced):
            raise IGRASInputError("cannot balance a fit with replaced cells")
        Z = _denoised(fit.x, out["prior"])
        note = ("the missing cells were filled in by TMPinvi from the "
                f"{'older' if given else 'new'} totals "
                f"{'(rescaled to their mean) ' if rescaled else ''}"
                "without an earlier table: no standard errors")
        out["notes"].append(note)
        if history:
            out["notes"].append("the earlier tables were not used: they need "
                                "a_row and a_col")
        return dict(out, fit=fit, Z=Z, limits=limits)
    if solver or (not exact and zero_diagonal):
        raise IGRASInputError(
            "TMPinvi is not used here: remove its options, the hooks and "
            "zero_diagonal=True")
    if update and route == "complete":
        raise IGRASInputError("update=True needs missing cells in ival")
    if route == "complete":
        sums = np.concatenate((prior.sum(1), prior.sum(0)))
        if given and np.any(abs(a - sums) > 1e-6*max(1, abs(sums).max())):
            raise IGRASInputError(
                "ival is complete, but its sums differ from a_row and a_col")
        a, out["Z"] = sums, prior.copy()
    if history:
        try:
            G = _update(history[-1], a[:nr], a[nr:], tol, it,
                        B.of(np.where(miss, 0, abs(prior)).ravel()))
        except (ValueError, ArithmeticError, RuntimeError) as e:
            raise IGRASInputError(
                "the last earlier table cannot be updated to the older "
                f"totals: {e}") from e
        if route == "history":
            out["Z"], out["u"], out["open"] = _complete(
                prior, miss, G, a[:nr], a[nr:], B)
        out["learned"] = _learn(history + [out["Z"]], G, miss, B, tol, it)
        out["notes"] += out["learned"]["notes"]
    return dict(out, limits=limits)


def _newer(old, b, s, b_sub, s_sub, L, reports, conflict, level, doubt, update,
           tol, it, B):
    """Steps 2 to 4 and the standard errors. old: result of _older()."""
    nr, shape, k = B.nr, (B.nr, B.nc), b_sub.size
    learned = old["learned"]
    lo, hi = (v.ravel() for v in old["limits"])
    fixed = lo == hi
    offset = np.where(fixed, lo, 0)
    z = np.where(fixed, 0, old["Z"].ravel())
    net, phi = b - B.of(offset), learned["phi"] if learned else np.nan
    total = _totals(z, net, s, learned and learned["tau2"],
                    1e-8*learned["size"] if learned and np.isnan(phi) else phi,
                    conflict, tol, B,
                    np.maximum(np.maximum(1, abs(b)), B.of(abs(offset))))
    target = b + (total["estimate"] - net)
    plus, minus = B.of((z > 0)*1.0) > 0, B.of((z < 0)*1.0) > 0
    bad = np.flatnonzero((plus & ~minus & (total["estimate"] <= 0))
                         | (minus & ~plus & (total["estimate"] >= 0)))
    if bad.size:
        raise IGRASInputError(
            f"{_line(bad[0], nr)} cannot reach the total "
            f"{target[bad[0]]:g} with cells of one sign")
    target = np.where(plus | minus, target, B.of(offset))
    pairs = np.where(fixed, lo, np.nan)
    g = gras(old["Z"], target[:nr], target[nr:], tol, it,
             bounds=np.column_stack((pairs, pairs)))
    y = np.where(fixed, 0, g.x.ravel())
    w, notes = abs(y), list(old["notes"])
    lo, hi = _cell_limits(y, np.where(fixed, 0, lo), np.where(fixed, 0, hi))
    x = np.minimum(np.maximum(y, lo), hi)

    def both(v):
        # The smaller one of the values of the row and of the column
        return np.minimum(v[:nr, None], v[None, nr:]).ravel()

    # Smaller misses of a limit are cut off: 1e-10 of the cell or 1e-14 of the
    # largest cell in its row and in its column, the smaller one.
    most = np.append(w.reshape(shape).max(1), w.reshape(shape).max(0))
    small, off = 1e-10*np.maximum(w, 1e-4*both(most)), abs(y - x)
    fine = k > 0 or bool((off > small).any())
    law = learned["law"] if learned else None
    if fine or law is not None:
        cov = _covariance(w, total, B)
    K, s1, rounds, exact = np.zeros((y.size, k)), s_sub**2, 0, (False,)*3
    doubts, wrong, parts = [], None, []
    if fine:
        judged = not np.isnan(phi)
        if not judged:
            if ((s_sub > 0).any()
                    or (s > 0).any() and (k or (off > 1e4*small).any())):
                need = ("a known older cell or one more earlier table"
                        if learned else
                        "at least one earlier table in history")
                raise IGRASInputError(
                    "subtotals with standard errors, and subtotals or bounds "
                    f"together with uncertain totals, need {need}: without it "
                    "the size of the update errors is unknown")
            phi = 1.0
        # In a line with an exact total a cell that exact information
        # determines may miss its limit only as far as GRAS may miss the
        # total.
        slack = np.where(s > 0, np.inf, 10*max(tol, 1e-10)*np.maximum(
            np.maximum(1, abs(target)), most))
        own = cov.totals.line + cov.update(phi*w).line
        # GRAS misses the totals by its tolerance, which is absolute for sums
        # below 1: with cells far below 1 such a miss is no rounding.
        whole = B.of(abs(offset) + w)
        errors = cov.errors(phi*w, np.minimum(np.maximum(
            abs(target - B.of(offset + y)), 1e-15*whole), 1e-6*whole))
        given = b_sub - L @ offset
        large = abs(given) + L @ (abs(offset) + w)

        def step4(y, b, s, reports):
            return _subtotals(y, own, errors, L, b, s, lo, hi, reports, small,
                              np.minimum(1e4*small, both(slack)), large)

        x, K, s1, rounds, exact, worst = step4(y, given, s_sub, reports)
        if judged and worst:
            doubts.append(
                "subtotals and updated table disagree more than the standard "
                f"errors allow, most of all for subtotal {worst}: a subtotal "
                "or a total may be wrong, standard errors may be too small, "
                "or the cells have really changed")
    # Cells at a limit, also those that the older table or the update put
    # there.
    held = (w > 0) & ((x <= lo + 1e-6*w) | (x >= hi - 1e-6*w))
    if old["open"] is not None:
        held |= old["open"].ravel() & (y == 0) & ~fixed
    n = int(held.sum())
    if n:
        notes.append(f"{n} cell{'s are' if n > 1 else ' is'} at a limit: no "
                     "standard error there")
    size = w[w > 0].mean() if w.any() else 0.0
    cell, line = np.full(y.size, np.nan), np.full(B.n, np.nan)
    group, a_law, b_law = np.full(k, np.nan), np.nan, np.nan
    if law is not None:
        one, two = law
        a_law, b_law = one*size, two
        parts = [cov.update(one*size*w + two*w**2), cov.totals]
        if old["u"] is not None and (old["u"] > 0).any():
            u = old["u"].ravel()
            D = np.divide(w, abs(z), out=np.zeros(w.size),
                          where=(u > 0) & (z != 0))
            parts.append(_imputation(w, cov.P, D, u,
                                     one*learned["size"]*u + two*u**2, B))
        parts = _sources(parts, L)
    if max(doubt) > 0 and (s_sub > 0).any():
        def into(x):
            return np.minimum(np.maximum(x, lo), hi)

        def moved(x, s):
            if np.any(np.maximum(lo - x, x - hi) > small):
                x = step4(x, L @ x, s, "gls")[0]
            return into(x)

        def within(x, s):
            # A table that fits the subtotals: the cells beyond a limit are
            # moved there, the others follow as in step 4. A table very far
            # away leaves no digits for the totals. But if x moves away from y
            # in one direction, its result moves along a straight line in the
            # end, and two points of this line are enough.
            if abs(x - y).max() <= 2e4*w.max():
                return moved(x, s)
            far = abs(x - y).max()/(1e4*w.max())
            one, two = (moved(y + n*(x - y)/far, s) for n in (1, 2))
            return into(one + (far - 1)*_trim(
                two - one, 2e4*w + abs(x - y)/far + abs(one) + abs(two)))

        wrong = _doubt(y, errors, L, given, s_sub, doubt, parts, large, within)
        if wrong.near:
            doubts.append("doubt: too many subtotals depend on each other to "
                          "add up all patterns of wrong figures, the "
                          "probabilities are approximate")
        far = np.flatnonzero(wrong.report + wrong.table > 0.5) + 1
        if far.size:
            doubts.append("doubtful subtotals (report or table wrong with a "
                          "probability above 50%): "
                          + ", ".join(map(str, far)))
    elif max(doubt) > 0:
        doubts.append("doubt: there is no subtotal with a standard error, "
                      "nothing was changed")
    if law is not None:
        cell, line, group = (
            _standard_errors(parts, L, K, s1, B, exact) if wrong is None else
            _doubt_errors(parts, L, wrong, s_sub, x, w, B, exact))
        cell[held] = np.nan
    x = x + offset
    data = x.reshape(shape).copy()
    if update:
        np.copyto(data, old["prior"], where=~np.isnan(old["prior"]))

    def lines(given, s, estimate, se):
        lower, upper = _interval(estimate, se, level)
        change = np.divide(estimate - given, s, out=np.full(s.size, np.nan),
                           where=s > 0)
        return dict(given=given, se_given=s, estimate=estimate,
                    change=change, se=se, lower=lower, upper=upper)

    sums = B.of(x)
    groups = lines(b_sub, s_sub, L @ x, group)
    groups["weight"] = np.divide(s_sub**2, s1, out=np.ones(k),
                                 where=s_sub > 0)
    if max(doubt) > 0:
        for name in ("report", "table"):
            groups[f"p_{name}"] = (np.zeros(k) if wrong is None else
                                   getattr(wrong, name))
    lower, upper = _interval(x, cell, level)
    # The sign of a cell is known, and so are the bounds of the user.
    lo, hi = (v.ravel() for v in old["limits"])
    lower = np.maximum(lower, np.where(x > 0, np.maximum(lo, 0), lo))
    upper = np.minimum(upper, np.where(x < 0, np.minimum(hi, 0), hi))
    report = Reconciliation(
        rows=lines(b[:nr], s[:nr], sums[:nr], line[:nr]),
        cols=lines(b[nr:], s[nr:], sums[nr:], line[nr:]), subtotals=groups,
        g=total["g"],
        tau=np.sqrt(learned["tau2"]) if learned else np.full(2, np.nan),
        phi=learned["phi"] if learned else np.nan, a=float(a_law),
        b=float(b_law), factor=total["factor"],
        updates=learned["updates"] if learned else 0, held=n,
        rounds=rounds, reports=reports, level=level, route=old["route"],
        notes=tuple(notes + total["notes"] + doubts),
        doubt=doubt if max(doubt) > 0 else None)
    return dict(fit=old["fit"], result=g, data=data, seed=old["Z"],
                x=x.reshape(shape), se=cell.reshape(shape),
                lower=lower.reshape(shape), upper=upper.reshape(shape),
                reconcile=report)


def _reconcile(b_row, b_col, ival, seed_fit, bounds_of, solver, hooked,
               impute, update, zero_diagonal, tol, it, a_row, a_col, se_row,
               se_col, b_sub, se_sub, sub, history, reports, conflict, level,
               doubt):
    _targets([0], [0], tol, it)
    nr, nc = np.size(b_row), np.size(b_col)
    if not nr or not nc:
        raise IGRASInputError("b_row and b_col must not be empty")
    # The same values as in the first stage: 1 and 0 count, too.
    if not (isinstance(update, (bool, np.bool_))
            or (isinstance(update, Integral) and update in (0, 1))):
        raise IGRASInputError("update must be True or False")
    B = _Sums(nr, nc)
    b = np.concatenate((_numbers(b_row, nr, "b_row"),
                        _numbers(b_col, nc, "b_col")))
    s = np.concatenate((_stated(se_row, nr, "se_row"),
                        _stated(se_col, nc, "se_col")))
    if (b_sub is None) != (sub is None) or (b_sub is None
                                            and se_sub is not None):
        raise IGRASInputError(
            "subtotals need b_sub (values) and sub (cells)")
    k = 0 if b_sub is None else np.size(b_sub)
    b_sub = _numbers(b_sub, k, "b_sub") if k else np.zeros(0)
    # Also their distances in standard errors have to be numbers.
    if (abs(b_sub) > 1e200).any():
        raise IGRASInputError("b_sub must be between -1e+200 and 1e+200")
    s_sub, L = _stated(se_sub, k, "se_sub"), _selection(sub, k, B.cells)
    old = _older(ival, a_row, a_col, history, b, seed_fit, bounds_of, solver,
                 hooked, impute, update, zero_diagonal, tol, it, B)
    return _newer(old, b, s, b_sub, s_sub, L, reports, conflict, float(level),
                  doubt, update, tol, it, B)
