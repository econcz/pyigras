"""iGRAS 2.0: older totals, uncertain new totals, subtotals, standard errors.

``igras()`` comes here only if one of the new arguments is used. The four
steps are separate functions: ``_older``, ``_totals``, ``gras`` and
``_subtotals``. All of them work on the whole table, one vector entry per
cell (row by row). The weight of a cell is its size ``w = |y|``; zero and
fixed cells have weight 0 and drop out, and the signs of the cells cancel.
"""
from dataclasses import dataclass, field
from numbers import Real
from statistics import NormalDist
from warnings import catch_warnings, simplefilter

import numpy as np

from .balance import IGRASInputError, _limits, _targets, gras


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
        stated).
    g : float
        Common growth of the totals.
    tau : np.ndarray
        Standard deviations of the growth of the row and column totals.
    phi : float
        Size of the errors of an update.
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
        "huber" or "gls".
    level : float
        Level of the intervals.
    route : str
        How the older table was completed: "complete", "history" or
        "tmpinvi".
    notes : tuple of str
        Every fallback and correction, in words.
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


def _pinv(g, tol):
    """Generalized inverse of a symmetric matrix.

    It is scaled to a unit diagonal first, so that lines of very different
    size are treated alike.
    """
    d = np.sqrt(np.maximum(np.diag(g), 0))
    d[d == 0] = 1
    e, v = np.linalg.eigh((g + g.T) / (2*np.outer(d, d)))
    keep = e > tol*max(e.max(), 0)
    v = v[:, keep] / d[:, None] / np.sqrt(e[keep])
    return v @ v.T


# ---- Step 1: complete the older table and learn from earlier ones --------

def _update(x, r, c, tol, it):
    """GRAS update of an earlier table.

    A line of one sign whose new total is zero becomes zero, the limit of
    the GRAS factor.
    """
    x = x.copy()
    none = 1e-12*max(abs(r).max(), abs(c).max())

    def one(z):
        return z.any(1) & (~(z > 0).any(1) | ~(z < 0).any(1))

    while True:
        i, j = (abs(r) <= none) & one(x), (abs(c) <= none) & one(x.T)
        if not i.any() and not j.any():
            break
        x[i] = 0
        x[:, j] = 0
    with catch_warnings():
        simplefilter("ignore")
        return gras(x, r, c, tol, it).x


def _nonnegative(q, u, sg, d, B):
    """min sum (z - q)^2 / (2u) subject to B(sg z) = d and z >= 0.

    Newton steps on the multipliers of the row and column totals.
    """
    on = u > 0

    def at(m):
        z = np.where(on, np.maximum(q + u*sg*B.back(m), 0), 0)
        return m, z, (z[on]**2 / u[on]).sum()/2 - (d*m).sum(), B.of(sg*z) - d

    size = max(abs(d).max(), B.of(q).max())
    best = a = at(np.zeros(d.size))
    for k in range(1, 501):
        m, z, f, g = a
        gap = abs(g).max()
        if gap <= 1e-15*size:
            break
        # A cell at zero keeps a small weight, so a line can leave zero.
        step = -_pinv(B.gram(u*np.where(z > 0, 1, 1e-6)), 1e-14) @ g
        slope, s = (g*step).sum(), 1.0
        while True:
            a = at(m + s*step)
            if (a[2] <= f + 1e-4*s*slope or abs(a[3]).max() < gap/2
                    or s < 1e-12):
                break
            s /= 2
        if abs(a[3]).max() < abs(best[3]).max():
            best = a
        elif k > 5 and abs(best[3]).max() <= 1e-11*size:
            break
    if abs(best[3]).max() > 1e-8*size:
        raise IGRASInputError(
            "the missing cells cannot meet the totals a_row and a_col with "
            "the signs of the last earlier table; supply a cell that changed "
            "its sign")
    return best[1]


def _complete(A, miss, G, r, c, B):
    """Missing cells of the older table A with totals r and c.

    G is the last earlier table, updated to these totals: it gives the
    signs and sizes.
    """
    nr = B.nr
    big, least = max(abs(r).max(), abs(c).max()), 1e-9*abs(G).sum()
    sg = np.where(G < 0, -1.0, 1.0)
    # A cell that is zero in the earlier table starts from a small value.
    small = 1e-4*np.maximum(abs(np.outer(r, c))
                            / max(abs(r.sum()), 1e-9*abs(r).sum()), least)
    q = np.where(G == 0, small, abs(G))
    A, miss = np.where(miss, 0, A), miss.copy()
    while True:
        d = np.concatenate((r, c)) - B.of(A.ravel())
        d[abs(d) <= 1e-10*big] = 0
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
    if np.any((plus + minus == 0) & (abs(d) > 1e-6*big)):
        raise IGRASInputError(
            "a_row and a_col disagree with the known cells of ival")
    u = np.where(miss, np.maximum(q, least), 0)
    if miss.any():
        z = _nonnegative(np.where(miss, q, 0).ravel(), u.ravel(), sg.ravel(),
                         d, B)
        A = A + sg*z.reshape(A.shape)
    return A, u, miss


def _growth(u, v):
    """Size-weighted variance of the log growth of the totals."""
    k = (u > 0) & (v > 0)
    if not k.any():
        return 0.0
    w, growth = u[k]/u[k].sum(), np.log(v[k]/u[k])
    return float((w*(growth - (w*growth).sum())**2).sum())


def _update_errors(g, x, skip, B):
    """Errors of a GRAS update g of a table that is known (x).

    Returns errors and sizes relative to the mean size, and leverages.
    """
    w = abs(g).ravel()
    m = w[w > 0].mean()
    h = w*B.quad(_pinv(B.gram(w), 1e-10))
    k = (w > 0) & ~skip.ravel() & (h < 1 - 1e-12)
    return np.column_stack(((g - x).ravel()/m, w/m, h))[k]


def _law(d):
    """Variance law of these errors.

    A share c grows with the square of the size, the rest with the size.
    Most likely c on a grid.
    """
    best, law = np.inf, None
    u, r, h = d.T
    for c in np.arange(21)/20:
        v = ((1 - c)*r + c*r**2)*(1 - h)
        s = (u**2/v).mean()
        with np.errstate(divide="ignore"):
            f = v.size*np.log(s) + np.log(v).sum()
        if f < best:
            best, law = f, (s*(1 - c), s*c)
    return law


def _learn(tables, G, miss, B, tol, it):
    """What earlier tables teach about growth and errors.

    tables: earlier tables, oldest first, then the older table A itself.
    G is the update of the last earlier table to the totals of A.
    """
    n, A, O = len(tables), tables[-1], tables[-2]
    known, notes = ~miss & (G != 0), []
    size = abs(G)[G != 0].mean()
    total = abs(G)[known].sum()
    phi = ((A - G)[known]**2).sum()/total if total > 0 else np.nan
    if not np.isfinite(phi) or phi < 1e-12*size:
        phi = 1e-12*size
        notes.append(
            "the last earlier table predicts the older table without error")
    errors = [_update_errors(G, A, miss, B)]
    updates = int(len(errors[0]) > 0)
    for k in (n - 2, n - 3):
        if k < 1:
            break
        x = tables[k]
        try:
            g = _update(tables[k-1], x.sum(1), x.sum(0), tol, it)
        except (ValueError, ArithmeticError, RuntimeError):
            notes.append(f"earlier table {k} could not be updated to the "
                         "next one and was left out")
            continue
        errors.append(_update_errors(g, x, np.zeros(x.shape, bool), B))
        updates += 1
    errors = np.concatenate(errors)
    law = _law(errors) if len(errors) else None
    if 0 < updates < 3:
        notes.append(f"standard errors rest on {updates} earlier update"
                     f"{'s' if updates > 1 else ''} instead of 3")
    if law is None:
        notes.append("no earlier update can be judged: no standard errors")
    tau2 = np.array([_growth(O.sum(s), A.sum(s)) for s in (1, 0)])
    return dict(tau2=tau2, phi=float(phi), law=law, updates=updates,
                size=float(size), notes=notes)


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


def _totals(z, b, s, tau2, phi, conflict, tol, B):
    """Estimate of the totals as gain @ b.

    z: older table without its fixed cells; b, s: new totals and standard
    errors, net of fixed cells. S: variances of the totals, grow: variance
    from the growth of the totals.
    """
    nr, n = B.nr, B.n
    side = np.repeat([0, 1], [nr, n - nr])
    N = _parts((z != 0).reshape(nr, -1))
    b, s, notes = b.copy(), s.copy(), []
    empty = ~N.any(1)
    gone = np.flatnonzero(empty & (abs(b) > tol*max(1, abs(b).max())))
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

    sums = np.array([b[side == 0].sum(), b[side == 1].sum()])
    out = dict(gain=np.eye(n), S=s**2, grow=np.zeros((n, n)), g=np.nan,
               factor=1.0, notes=notes)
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
    factor = (sums[0] - sums[1])**2/(s**2).sum()
    if factor > 3.84:
        out["factor"], out["S"] = float(factor), factor*s**2
        notes.append(
            f"the grand totals differ by {np.sqrt(factor):.3g} of its "
            "standard errors: all stated standard errors of the totals were "
            f"multiplied by {np.sqrt(factor):.3g}")
    S = out["S"]
    # The remaining gap of a part is spread in proportion to the variances.
    v = (N**2*S[:, None]).sum(0)
    if np.any((v == 0) & (abs(N.T @ b) > tol*max(1, abs(b).max()))):
        raise IGRASInputError(
            "the exact totals of a separate block of the table disagree")
    close = np.eye(n) - (S[:, None]*N) @ (N/np.where(v > 0, v, np.inf)).T
    if tau2 is None:
        out["gain"] = close
        notes.append("no earlier table: the growth of the totals is taken as "
                     "unknown")
    else:
        total = z.sum()
        ratio = sums.mean()/total if total else np.nan
        if not np.isfinite(ratio) or ratio <= 0:
            raise IGRASInputError(
                "the grand totals of the older table and of the new totals "
                "must have the same sign")
        m, H = B.of(z)*ratio, B.gram(abs(z)*ratio)
        out["grow"] = H @ (tau2[side][:, None]*H)
        Q = _pinv(out["grow"] + phi*H + np.diag(S), 1e-13)
        q = Q @ m
        out["g"] = float((q*b).sum()/(q*m).sum())
        out["gain"] = close @ (
            np.eye(n) - S[:, None]*(Q - np.outer(q, q)/(q*m).sum()))
    return dict(out, estimate=close @ (out["gain"] @ b))


# ---- Covariance of the error of the balanced table -----------------------

class _Covariance:
    """Covariance of the error of the balanced table.

    Three sources: errors of the update (cell variances om), growth of the
    totals (grow) and errors of the new totals (S).
    """

    def __init__(self, w, total, B):
        self.w, self.B = w, B
        self.P = P = _pinv(B.gram(w), 1e-10)
        gain = total["gain"]
        self.J, self.rest = P @ gain, np.eye(B.n) - gain
        self.of = ((gain*total["S"]) @ gain.T
                   + self.rest @ total["grow"] @ self.rest.T)
        self.R = P @ self.of @ P

    def diag(self, om):
        w, B, J = self.w, self.B, self.J
        return (om - 2*w*om*B.quad(J)
                + w**2*B.quad(J @ B.gram(om) @ J.T + self.R))

    def times(self, om, x):
        w, B, J = self.w[:, None], self.B, self.J
        bx = B.of(w*x)
        z = om[:, None]*(x - B.back(J.T @ bx))
        return z + w*B.back(self.R @ bx - J @ B.of(z))

    def totals(self, om):
        return self.of + self.rest @ self.B.gram(om) @ self.rest.T


class _Imputation:
    """Further errors from the completion of the older table.

    o: variances of the missing cells there, u: their weights, D: new over
    older size.
    """

    def __init__(self, w, P, D, u, o, B):
        Q = _pinv(B.gram(u), 1e-10)
        A, Go, Gd = B.gram(D*u) @ Q, B.gram(o), B.gram(D*o)
        N = B.gram(D**2*o) - A @ Gd - Gd @ A.T + A @ Go @ A.T
        self.diag = (
            w**2*B.quad(P @ N @ P)
            + D**2*(o - 2*u*o*B.quad(Q) + u**2*B.quad(Q @ Go @ Q))
            - 2*D*w*(o*(D*B.quad(P) - B.quad(P @ A))
                     - u*B.quad(Q @ (Gd - Go @ A.T) @ P)))
        self.parts = w[:, None], P, D[:, None], u[:, None], o[:, None], Q, B

    def times(self, x):
        w, P, D, u, o, Q, B = self.parts
        a = D*(x - B.back(P @ B.of(w*x)))
        a = o*(a - B.back(Q @ B.of(u*a)))
        a = D*(a - u*B.back(Q @ B.of(a)))
        return a - w*B.back(P @ B.of(a))


# ---- Step 4: subtotals and limits of the cells ---------------------------

def _limited(x, lo, hi, tol, column):
    """Point nearest to x with lo <= x <= hi.

    The metric is that of a covariance matrix whose columns are
    ``column(p)``: dual active-set method of Goldfarb and Idnani (1983).
    The solution is unique.
    """
    start, x = x, x.copy()
    held, side, nu = [], np.zeros(0), np.zeros(0)
    A = np.zeros((x.size, 0))

    def solve(rhs):
        return _pinv(side[:, None]*A[held], 1e-14) @ (side*rhs)

    for _ in range(20*x.size + 100):
        over = np.maximum(lo - x, x - hi) - tol
        over[held] = -np.inf
        p = int(over.argmax())
        if over[p] <= 0:
            at = np.where(side > 0, lo[held], hi[held])
            if held:
                x = start + A @ solve(at - start[held])
            x = np.minimum(np.maximum(x, lo), hi)
            x[held] = at
            return x, held
        s = 1.0 if lo[p] > x[p] else -1.0
        a, own = s*column(p), 0.0
        while True:
            r = solve(a[held]) if held else np.zeros(0)
            z = a - A @ r
            full = (((lo[p] - x[p]) if s > 0 else (x[p] - hi[p]))/(s*z[p])
                    if s*z[p] > 1e-12*s*a[p] else np.inf)
            back = np.full(r.size, np.inf)
            back[r > 0] = nu[r > 0]/r[r > 0]
            step = min(full, back.min(initial=np.inf))
            if not np.isfinite(step):
                raise IGRASInputError(
                    "no table meets the exact totals, exact subtotals and "
                    "bounds")
            if np.isfinite(full):
                x = x + step*z
            nu, own = nu - step*r, own + step
            if step == full:
                break
            j = int(back.argmin())
            del held[j]
            side, nu = np.delete(side, j), np.delete(nu, j)
            A = np.delete(A, j, 1)
        held.append(p)
        side, nu = np.append(side, s), np.append(nu, own)
        A = np.column_stack((A, a))
    raise RuntimeError("the limits of the cells could not be met")


def _subtotals(y, om, times, L, b, s, lo, hi, reports, start=None):
    """Move the balanced table y to the subtotals b and into its limits.

    L: cells of the subtotals, s: their standard errors, om and times:
    cell variances and covariance. start: first variances of the
    subtotals; the result does not depend on it.
    """
    w = abs(y)
    tol = 1e-10*np.maximum(w, 1e-4*w.max())
    gap = b - L @ y
    VL = times(L.T) if b.size else np.zeros((y.size, 0))
    G = L @ VL
    # A subtotal that the totals already determine cannot move the table.
    use = np.flatnonzero(np.diag(G) + s**2 > 1e-12*(L @ om))
    cache = {}

    def column(p):
        if p not in cache:
            e = np.zeros((y.size, 1))
            e[p] = 1
            cache[p] = times(e)[:, 0]
        return cache[p]

    def solution(s1):
        K = np.zeros((y.size, b.size))
        if use.size:
            K[:, use] = VL[:, use] @ _pinv(
                G[np.ix_(use, use)] + np.diag(s1[use]), 1e-12)
        x, held = y + K @ gap, []
        if np.any((x < lo - tol) | (x > hi + tol)):
            x, held = _limited(x, lo, hi, tol,
                               lambda p: column(p) - K @ VL[p])
        return x, held, K

    own, s1 = s > 0, s**2 if start is None else start
    for k in range(1, 301):
        x, held, K = solution(s1)
        if reports == "gls" or not own.any():
            break
        s2 = np.maximum(s**2, s*abs(b - L @ x)/1.345)
        if (abs(s2 - s1)[own]/s[own]**2).max() <= 1e-6:
            break
        if k == 300:
            raise RuntimeError("the weights of the subtotals did not settle")
        s1 = np.sqrt(s1*s2) if k > 60 else s2
    wrong = np.flatnonzero(~own & (abs(b - L @ x) > 1e-6*np.maximum(
        abs(b), L @ abs(x))))
    if wrong.size:
        raise IGRASInputError(
            f"exact subtotal {wrong[0] + 1} contradicts the totals, the other "
            "exact subtotals or the bounds")
    return x, held, K, s1, k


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

def _standard_errors(om, cov, extra, L, K, s1, S, B):
    """Standard errors of cells, totals and subtotals after step 4.

    K: gain of the subtotals, s1: their variances in the last round.
    """
    more = 0 if extra is None else extra.diag
    free, cell = om + more, cov.diag(om) + more
    line, group = np.diag(cov.totals(om)), np.zeros(len(L))
    if len(L):
        V1 = cov.times(om, L.T)
        if extra is not None:
            V1 = V1 + extra.times(L.T)
        KQ = K @ (L @ V1 + np.diag(s1))

        def after(d, k, v, kq):
            return d - 2*(k*v).sum(1) + (kq*k).sum(1)

        group = after(np.diag(L @ V1), L @ K, L @ V1, L @ KQ)
        line = after(line, B.of(K), B.of(V1), B.of(KQ))
        cell = after(cell, K, V1, KQ)

    def root(v, free):
        return np.sqrt(np.where(v > 1e-10*free, v, 0))

    return (root(cell, free), root(line, np.diag(B.gram(om)) + S),
            root(group, L @ free))


def _interval(x, se, level):
    """Interval of a given level around the estimates."""
    z = NormalDist().inv_cdf((1 + level)/2)
    return x - z*se, x + z*se


# ---- Inputs, order of the steps and result -------------------------------

def _numbers(x, n, name):
    try:
        v = np.asarray(x, dtype=float).ravel()
    except (TypeError, ValueError):
        v = np.zeros(0)
    if x is None or v.size != n or not np.isfinite(v).all():
        raise IGRASInputError(f"{name} must hold {n} finite numbers")
    return v.copy()


def _stated(x, n, name):
    """Standard errors: none = exact, one number for all or one per entry."""
    if x is None:
        return np.zeros(n)
    if np.size(x) == 1:
        x = np.full(n, np.reshape(x, -1)[0])
    v = _numbers(x, n, name)
    if (v < 0).any():
        raise IGRASInputError(f"{name} must not be negative")
    return v


def _table(x, shape, name, complete=True):
    if x is None and not complete:
        return np.full(shape, np.nan)
    try:
        v = np.array(x, dtype=float)
    except (TypeError, ValueError):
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
        v = np.atleast_2d(np.array(sub, dtype=float))
    except (TypeError, ValueError):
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
    zero = "exact" if zero_diagonal == "exact" else False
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
    elif isinstance(history, np.ndarray) and history.ndim == 2:
        history = [history]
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
        note = ("the missing cells were filled in by TMPinvi from the "
                f"{'older' if given else 'new'} totals "
                f"{'(rescaled to their mean) ' if rescaled else ''}"
                "without an earlier table: no standard errors")
        out["notes"].append(note)
        if history:
            out["notes"].append("the earlier tables were not used: they need "
                                "a_row and a_col")
        return dict(out, fit=fit, Z=fit.x.copy(), limits=limits)
    if solver or (zero_diagonal is not False and zero_diagonal != "exact"):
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
            G = _update(history[-1], a[:nr], a[nr:], tol, it)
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


def _newer(old, b, s, b_sub, s_sub, L, reports, conflict, level, update, tol,
           it, B):
    """Steps 2 to 4 and the standard errors. old: result of _older()."""
    nr, shape, k = B.nr, (B.nr, B.nc), b_sub.size
    learned = old["learned"]
    lo, hi = (v.ravel() for v in old["limits"])
    fixed = lo == hi
    offset = np.where(fixed, lo, 0)
    z = np.where(fixed, 0, old["Z"].ravel())
    net = b - B.of(offset)
    total = _totals(z, net, s, learned and learned["tau2"],
                    learned and learned["phi"], conflict, tol, B)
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
    w, x, notes = abs(y), y, list(old["notes"])
    held = [] if old["open"] is None else list(
        np.flatnonzero(old["open"].ravel() & (y == 0) & ~fixed))
    lo, hi = _cell_limits(y, np.where(fixed, 0, lo), np.where(fixed, 0, hi))
    cov = _Covariance(w, total, B)
    K, s1, rounds = np.zeros((y.size, k)), s_sub**2, 0
    if k or np.any((y < lo) | (y > hi)):
        if learned is None:
            if (s_sub > 0).any() or (s > 0).any():
                raise IGRASInputError(
                    "subtotals with standard errors, and subtotals or bounds "
                    "together with uncertain totals, need at least one "
                    "earlier table in history: without it the size of the "
                    "update errors is unknown")
            om = w
        else:
            om = learned["phi"]*w
        x, at, K, s1, rounds = _subtotals(
            y, om, lambda v: cov.times(om, v), L, b_sub - L @ offset, s_sub,
            lo, hi, reports)
        held += at
    if held:
        notes.append(f"{len(held)} cell{'s are' if len(held) > 1 else ' is'} "
                     "at a limit: no standard error there")
    size = w[w > 0].mean() if w.any() else 0.0
    cell, line = np.full(y.size, np.nan), np.full(B.n, np.nan)
    group, a_law, b_law = np.full(k, np.nan), np.nan, np.nan
    if learned is not None and learned["law"] is not None:
        one, two = learned["law"]
        a_law, b_law, extra = one*size, two, None
        if old["u"] is not None and (old["u"] > 0).any():
            u = old["u"].ravel()
            D = np.divide(w, abs(z), out=np.zeros(w.size),
                          where=(u > 0) & (z != 0))
            extra = _Imputation(w, cov.P, D, u,
                                one*learned["size"]*u + two*u**2, B)
        cell, line, group = _standard_errors(one*size*w + two*w**2, cov,
                                             extra, L, K, s1, total["S"], B)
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
    lower, upper = _interval(x, cell, level)
    report = Reconciliation(
        rows=lines(b[:nr], s[:nr], sums[:nr], line[:nr]),
        cols=lines(b[nr:], s[nr:], sums[nr:], line[nr:]), subtotals=groups,
        g=total["g"],
        tau=np.sqrt(learned["tau2"]) if learned else np.full(2, np.nan),
        phi=learned["phi"] if learned else np.nan, a=float(a_law),
        b=float(b_law), factor=total["factor"],
        updates=learned["updates"] if learned else 0, held=len(held),
        rounds=rounds, reports=reports, level=level, route=old["route"],
        notes=tuple(notes + total["notes"]))
    return dict(fit=old["fit"], result=g, data=data, seed=old["Z"],
                x=x.reshape(shape), se=cell.reshape(shape),
                lower=lower.reshape(shape), upper=upper.reshape(shape),
                reconcile=report)


def _reconcile(b_row, b_col, ival, seed_fit, bounds_of, solver, hooked,
               impute, update, zero_diagonal, tol, it, a_row, a_col, se_row,
               se_col, b_sub, se_sub, sub, history, reports, conflict, level):
    _targets([0], [0], tol, it)
    if (isinstance(level, bool) or not isinstance(level, Real)
            or not 0 < level < 1):
        raise IGRASInputError("level must be a number between 0 and 1")
    nr, nc = np.size(b_row), np.size(b_col)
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
    s_sub, L = _stated(se_sub, k, "se_sub"), _selection(sub, k, B.cells)
    old = _older(ival, a_row, a_col, history, b, seed_fit, bounds_of, solver,
                 hooked, impute, update, zero_diagonal, tol, it, B)
    return _newer(old, b, s, b_sub, s_sub, L, reports, conflict, float(level),
                  update, tol, it, B)
