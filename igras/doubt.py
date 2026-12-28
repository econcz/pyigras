"""Option doubt of igras(): which figure is wrong if a subtotal and the table
disagree?

A sum of cells with uncertain subtotals has several figures: its reports and
the value of the table after step 3 (given the exact subtotals). Each of them
can be wrong, with a small prior probability. A wrong figure has one more
error. Its variance is 99 times that of the difference between report and
table, g + s^2, so that a difference of ten standard errors is a usual one. If
the difference is even larger, the error has its size.

A report that says little cannot show that the table is wrong. If the standard
error of the reports is more than ten times that of the table, sqrt(g), the
prior odds of a wrong value of the table fall with the fourth power of this
ratio. For several reports of a sum we use the harmonic mean of their
variances, so even a very imprecise report can affect the ratio.

Each figure has a flag, 1 if it is wrong. Reports of the same sum share the
flag of the table. A report and the value of the table are not wrong at the
same time, so a sum with one report has three states. A pattern is a state for
every sum. It leads to a table as in step 4, and the result is the mean of
these tables, weighted by the probabilities of the patterns.

Y Y' is the inverse of the covariance matrix of the gaps of the subtotals if
all figures are right, and K the gain. C shows what the errors of the flags
(variance 1) add to the gaps. With h = Y'gap and the columns X of Y'C for the
flags that are set, these errors have the covariance matrix
O = (I + X'X)^-1 and the mean a = O X'h. The log weight of the pattern is
    sum(log odds) - log|I + X'X|/2 - h'(I + X X')^-1 h/2,
and the gaps change by coef*a: coef is minus the additional standard error
for a report, and this standard error times s^2/g for the value of the table.

This file has the patterns and their average; _doubt() in reconcile.py joins
them to step 4.
"""
from collections import namedtuple
from math import log
from types import SimpleNamespace

import numpy as np

from .balance import IGRASInputError, _real_array

# Log weight l against the base, changed flags U, their mean b and covariance
# matrix N: see _changed()
_Pattern = namedtuple("_Pattern", "l U b N")


def _shares(x):
    """Prior probabilities of a wrong report and of a wrong table value."""
    if x is None or isinstance(x, (bool, np.bool_)):
        return (0.02, 0.02) if x else (0.0, 0.0)
    try:
        v = _real_array(x).ravel()
        if (np.asanyarray(x).dtype.kind != "b" and v.size in (1, 2)
                and ((v >= 0) & (v <= 0.5)).all()):
            return float(v[0]), float(v[-1])
    except (TypeError, ValueError, OverflowError):
        pass
    raise IGRASInputError(
        "doubt must be True, False, or one or two numbers from 0 to 0.5")


def _logit(p):
    return log(p/(1 - p))


def _logistic(x):
    return np.exp(-np.logaddexp(0, -x))


def _first(x, step):
    """The first one of the largest numbers.

    Equal values that differ only by rounding must not lead to different
    results in different programs.
    """
    return int(np.argmax(x >= np.max(x) - step))


def _trim(x, size, tol=1e-10):
    """x without the entries that are only rounding noise of their terms."""
    return np.where(abs(x) <= tol*size, 0, x)


def _put(at, sums, states):
    """The states at with other states of some sums."""
    at = at.copy()
    at[sums] = states
    return at


def _logs(patterns):
    return np.array([p.l for p in patterns])


def _chance(patterns):
    """Probabilities of some patterns."""
    x = _logs(patterns)
    w = np.exp(x - x.max())
    return w/w.sum()


def _model(G, f, Y, share, d, s):
    """Flags and states.

    G: covariance matrix of the sums, f: standard errors of the reports in
    this calculation, Y: their rows of Y, d: their distances from the table,
    s: their stated standard errors.
    """
    m, g = f.size, np.diag(G)
    # The same sum, or sums that exact information ties together
    same = abs(G) > (1 - 1e-9)*np.outer(np.sqrt(g), np.sqrt(g))
    sums, of = np.unique(same.argmax(1), return_inverse=True)
    number = np.bincount(of)
    if number.max() > 10:
        raise IGRASInputError(
            "doubt: more than 10 subtotals report the same sum of cells, or "
            "sums that exact totals and subtotals tie together")

    def mean(x):
        # Means of the reports of a sum
        return (np.bincount(of, x)/number)[of]

    # Additional standard errors of a wrong report (more) and of a wrong value
    # of the table (jump). h: mean variance of the reports of a sum, far: what
    # a distance of more than ten standard errors adds
    h = 1/mean(1/f**2)
    far, largest = np.maximum(0, d**2 - 100*(g + f**2)), np.zeros(sums.size)
    np.maximum.at(largest, of, far)
    more = np.sqrt(99*(g + h) + far)
    jump = np.sqrt(99*(g + h) + largest[of])
    # Logs of the factors of the prior odds for reports that say little
    with np.errstate(divide="ignore", over="ignore"):
        less = 2*np.minimum(0, np.maximum(-500, np.log(100*g*mean(1/s**2))))
    reports = m if share[0] > 0 else 0
    tables = sums.size if share[1] > 0 else 0
    own, its = np.arange(reports), sums[:tables]
    C = np.hstack((np.diag(more)[:, own], G[:, its]/g[its]*jump[its]))
    flags, states = [], []
    for j in range(sums.size):
        i = np.flatnonzero(of == j) if reports else np.zeros(0, int)
        # The flag of the first report runs fastest.
        x = np.arange(2**i.size)[:, None] // 2**np.arange(i.size) % 2
        if tables:
            x = np.pad(x, ((0, 1), (0, 1)))
            x[-1, -1] = 1
            i = np.append(i, reports + j)
        flags.append(i)
        states.append(x)
    return SimpleNamespace(
        X=_trim(Y.T @ C, abs(Y).T @ abs(C), 1e-12), C=C,
        odds=np.array([_logit(p) for p, n in zip(share, (reports, tables))
                       for _ in range(n)])
        + np.append(np.zeros(reports), less[its]),
        flags=flags, states=states, size=np.array([len(x) for x in states]),
        at=np.concatenate((own, its)),
        coef=np.concatenate((-more[own], (f**2*jump/g)[its])), more=more,
        jump=jump, sum=of, reports=reports, tables=tables)


def _weigh(D, h, N, states):
    """Averages over the patterns of the states (one matrix for every sum).

    Probability p of every flag, its mean error a, the mean gains T of the
    errors for the combinations h, and for every covariance matrix N of h the
    mean A of T N T'. The last one of N is that of the own errors of the
    reports; its A also holds the errors of the flags themselves and the
    covariances of their errors a between the patterns. lost: see _patterns().

    The flags are set one by one, first those that are always set (of sums
    with one state). The vectors of gaps (one row for every combination) are
    the columns of the later flags, h, and the units, which give the gains.
    """
    n, k, last = D.odds.size, h.size, len(N)
    p, a, T = np.zeros(n), np.zeros(n), np.zeros((n, k))
    A, none = np.zeros((last, n, n)), [np.zeros(0, int)]
    size = np.array([len(x) for x in states])
    fixed = np.concatenate(none + [i[x[0] == 1] for i, x
                                   in zip(D.flags, states) if len(x) == 1])
    # Those that can change: sum by sum, the last flag of a sum first
    other = [i[::-1] for i, x in zip(D.flags, states) if len(x) > 1]
    bits = np.array([i.size for i in other], int)
    other = np.concatenate(none + other)
    every = np.concatenate((fixed, other))
    if not every.size:
        return SimpleNamespace(p=p, a=a, T=T, A=A, lost=0.0)
    V = np.hstack((D.X[:, every], h[:, None], np.eye(k)))[None]
    N = np.append(N[:-1], N[-1:] - np.eye(k), 0)
    steps = []
    for _ in fixed:
        steps.append(_set(V))
        V = steps[-1].V
    x = (_patterns(V[0], N, D.odds[other], size[size > 1], bits)
         if other.size else
         SimpleNamespace(p=np.zeros(0), M=np.zeros((1, 0, k + 1)),
                         A=np.zeros((1, last, 0, 0)), lost=0.0))
    M, B = x.M, x.A
    for y in reversed(steps):
        new, own, cross = _behind(y, M, B, N)
        M = np.append(new[:, None], M, 1)
        B = np.pad(B, ((0, 0), (0, 0), (1, 0), (1, 0)))
        B[:, :, 0, 1:] = B[:, :, 1:, 0] = cross
        B[:, :, 0, 0] = own
    p[every] = np.append(np.ones(fixed.size), x.p)
    a[every], T[every] = M[0, :, 0], M[0, :, 1:]
    A[:, every[:, None], every] = B[0]
    return SimpleNamespace(p=p, a=a, T=T, A=A, lost=x.lost)


def _set(V, keep=slice(None)):
    """Sets the flag of the first column.

    V: for every node a matrix combinations x vectors. The flag with the
    column x has d = 1 + |x|^2. It finds the error a = x'v/d in every other
    vector v. Then the vectors keep are multiplied by (I + x x')^(-1/2): this
    is what the flag leaves of them. The gaps of precise subtotals are so
    large that differences of squares would lose all digits. So v is divided
    into the multiple r of x that meets the largest element of x, and the
    rest, which is exactly 0 there.
    """
    x, V, node = V[:, :, 0], V[:, :, 1:], np.arange(len(V))
    i = abs(x).argmax(1)
    top = x[node, i]
    r = V[node, i]/np.where(top == 0, np.inf, top)[:, None]
    U = V - x[:, :, None]*r[:, None]
    U[node, i] = 0
    q = (x[:, None] @ U)[:, 0]
    size = (x**2).sum(1)[:, None]
    d = 1 + size
    f = r[:, keep]/np.sqrt(d) - q[:, keep]/(d + np.sqrt(d))
    return SimpleNamespace(a=(q + size*r)/d, d=d[:, 0],
                           V=U[:, :, keep] + x[:, :, None]*f[:, None])


def _behind(y, M, A, N):
    """A flag that is set, with the averages M and A of the f later ones.

    y: result of _set() for some nodes. Returns its error and its gains (new),
    the products of its gains with each other (own) and with those of the
    later flags (cross) for every matrix of N.
    """
    f = M.shape[1]
    g, b = y.a[:, :f], y.a[:, f:]
    bN = b[:, 1:] @ N

    def times(b):
        return (bN*b[:, 1:]).sum(2).T

    new, own = b, times(b)
    own[:, -1] += 1/y.d
    cross = np.zeros(own.shape + (f,))
    for v in range(f):
        new = new - g[:, v, None]*M[:, v]
        cross[:, :, v] = times(M[:, v])
        own -= g[:, v, None]*cross[:, :, v]
    for v in range(f):
        cross -= g[:, v, None, None]*A[:, :, v]
    for v in range(f):
        own -= g[:, v, None]*cross[:, :, v]
    return new, own, cross


def _patterns(V, N, odds, size, bits):
    """The averages for the flags of the first columns of V.

    odds: their log odds, size: number of states of the sums, bits: number of
    their flags, N: covariance matrices of the units. The log weight of a
    pattern is the sum of odds - log(d)/2 over its flags minus |v|^2/2 for
    what they leave of the gaps h. The patterns form a tree with one level for
    every flag: a node has one way without the flag and one with it. All nodes
    of a level are calculated at the same time, and the averages on the way
    back. The number of a pattern has one binary digit for each flag.

    Up to 3^13 patterns are all weighed, of more only the probable ones: see
    _probable(). At most the 3^11 patterns with the largest weights are
    averaged (more only if all of them are as good as the best one), and none
    with a log weight of 20 less than the best one. lost: share of the weight
    that is not averaged or not followed.
    """
    n, last = odds.size, len(N)
    # What no flag can change is the same in all patterns
    V = _compact(V, n)
    turn, m = V[:, n + 1:], len(V)
    N = turn @ N @ turn.T
    V = np.hstack((V[:, :n + 1], np.eye(m)))[None]

    def portions(V):
        k = max(1, 2**18//V[0].size)
        return [slice(i, i + k) for i in range(0, len(V), k)]

    def tree(no):
        # The tree of the patterns no (in ascending order): for every flag a
        # matrix with a row for every node. It holds the node to which the way
        # without the flag leads, and the one with it, or -1 if no pattern
        # takes this way.
        ways = []
        for _ in range(n):
            up = no//2
            new = np.append(True, np.diff(up) > 0)
            to = np.full((new.sum(), 2), -1)
            to[np.cumsum(new) - 1, no % 2] = np.arange(no.size)
            ways.append(to)
            no = up[new]
        return ways[::-1]

    def weights(no):
        # Log weights of the patterns no
        way, logs = tree(no), np.empty(no.size)

        def scan(V, j, i, s):
            # The nodes i of the flag j have the log weights s before it.
            if j == n:
                logs[i] = s - (V[:, :, 0]**2).sum(1)/2
                return
            on = portions(V)
            if len(on) > 1:
                for k in on:
                    scan(V[k], j, i[k], s[k])
                return
            to = way[j][i]
            off, on = np.flatnonzero(to[:, 0] >= 0), np.flatnonzero(
                to[:, 1] >= 0)
            y = _set(V[on])
            scan(np.append(V[off, :, 1:], y.V, 0), j + 1,
                 np.append(to[off, 0], to[on, 1]),
                 np.append(s[off], s[on] + odds[j] - np.log(y.d)/2))

        scan(V[:, :, :n + 1], 0, np.zeros(1, int), np.zeros(1))
        return logs

    unit = 2**(bits.sum() - np.cumsum(bits))
    total, lost = np.prod(size, dtype=float), 0.0
    if total <= 3**13:
        no = np.zeros(1, int)
        for k, one in zip(size, unit):
            no = (no[:, None] + np.arange(k)*one).ravel()
    if total > 3**11:
        if total <= 3**13:
            logs, done = weights(no), np.ones(no.size, bool)
        else:
            no, logs, done = _probable(size, bits, unit, weights)
        least = logs.max() - 20
        if (logs >= least).sum() > 3**11:
            least = min(logs.max() - 1e-6, np.sort(logs)[-3**11 - 1] + 1e-6)
        w = np.exp(logs - logs.max())
        lost = w[(logs < least) | ~done].sum()/w.sum()
        no = np.sort(no[logs >= least])
    way = tree(no)

    def walk(V, j, i):
        # Averages over the patterns after the nodes i of the flag j
        nodes, f = len(i), n - j - 1
        if j == n:
            return SimpleNamespace(
                l=-(V[:, :, 0]**2).sum(1)/2, p=np.zeros((nodes, 0)),
                M=np.zeros((nodes, 0, m + 1)),
                A=np.zeros((nodes, last, 0, 0)))
        on = portions(V)
        if len(on) > 1:
            x = [vars(walk(V[k], j, i[k])) for k in on]
            return SimpleNamespace(**{
                name: np.concatenate([y[name] for y in x]) for name in x[0]})
        to = way[j][i]
        off, on = np.flatnonzero(to[:, 0] >= 0), np.flatnonzero(to[:, 1] >= 0)
        # Behind the flag stand the f later ones, h and the units.
        y = _set(V[on], slice(None) if f else slice(1))
        x = walk(np.append(V[off, :, 1:] if f else V[off, :, 1:2], y.V, 0),
                 j + 1, np.append(to[off, 0], to[on, 1]))
        # Weights of the two ways
        without, with_ = slice(off.size), slice(off.size, None)
        weight = np.full((nodes, 2), -np.inf)
        weight[off, 0] = x.l[without]
        weight[on, 1] = x.l[with_] + odds[j] - np.log(y.d)/2
        top = weight.max(1)
        w = np.exp(weight - top[:, None])
        both = w.sum(1)
        w /= both[:, None]
        # Averages of both ways
        new, own, cross = _behind(y, x.M[with_], x.A[with_], N)
        p, M = np.zeros((nodes, f + 1)), np.zeros((nodes, f + 1, m + 1))
        A = np.zeros((nodes, last, f + 1, f + 1))
        u, v = w[off, 0], w[on, 1]
        p[off, 1:] = u[:, None]*x.p[without]
        p[on, 1:] += v[:, None]*x.p[with_]
        p[:, 0] = w[:, 1]
        M[off, 1:] = u[:, None, None]*x.M[without]
        M[on, 1:] += v[:, None, None]*x.M[with_]
        M[on, 0] = v[:, None]*new
        A[off, :, 1:, 1:] = u[:, None, None, None]*x.A[without]
        A[on, :, 1:, 1:] += v[:, None, None, None]*x.A[with_]
        A[on, :, 0, 1:] = A[on, :, 1:, 0] = v[:, None, None]*cross
        A[on, :, 0, 0] = v[:, None]*own
        # Difference between the errors of the two ways
        e = np.zeros((nodes, f + 1))
        e[off, 1:] = -x.M[without, :, 0]
        e[on, 1:] += x.M[with_, :, 0]
        e[on, 0] = new[:, 0]
        e[(w == 0).any(1)] = 0
        A[:, -1] += (w[:, 0]*w[:, 1])[:, None, None]*e[:, None]*e[:, :, None]
        return SimpleNamespace(l=top + np.log(both), p=p, M=M, A=A)

    x = walk(V, 0, np.zeros(1, int))
    M = np.append(x.M[:, :, :1], x.M[:, :, 1:] @ turn, 2)
    return SimpleNamespace(p=x.p[0], M=M, A=x.A, lost=lost)


def _near(n):
    """States that are near to a state of a sum with n states.

    A row for each state (see _model() for their order). Up to five: all other
    states. More: those that change the flag of one report, and the one in
    which the table is wrong, which has no reports wrong or all of them as
    near states.
    """
    k = np.arange(n)[:, None]
    if n <= 5:
        return (k + np.arange(1, n)) % n
    r = int(n).bit_length() - 1
    x = k ^ 2**np.arange(r)
    if n == 2**r:
        return x
    x = np.pad(x, ((0, 0), (0, 1)), constant_values=n - 1)
    x[-1] = n - 2
    x[-1, 0] = 0
    return x


def _probable(size, bits, unit, weights):
    """The probable ones of too many patterns.

    size: number of states of the sums, bits: number of their flags, unit:
    what a state adds to the number of a pattern, weights: function with the
    log weights of patterns.

    A near pattern changes one sum to a near state. The search starts from the
    pattern without a wrong figure and follows good patterns: it weighs all
    that are near to them, first those of the best pattern, then of all
    patterns within 5, 10, 15 and 20 of the best one. A pattern that is better
    than all near ones is a peak. Other peaks can differ in many sums, and all
    patterns in between can be improbable. So the search also takes all states
    of one sum in every peak, and climbs: it changes one sum, and then others,
    as long as this makes the pattern better. At most 3^13 patterns are
    weighed, the best ones are followed first, and patterns with equal weights
    together: their order would depend on rounding. Returns the numbers of the
    patterns, their log weights, and which ones have been followed (done).
    """
    most, near = 3**13, [_near(n) for n in size]
    of = np.repeat(np.arange(size.size), [x.shape[1] for x in near])

    def state(no, j):
        return no//unit[j] % 2**bits[j]

    def around(no):
        out = []
        for j, x in enumerate(near):
            k = state(no, j)
            out.append(no[:, None] + (x[k] - k[:, None])*unit[j])
        return np.hstack(out)

    def step(x):
        return 1e-9*np.maximum(1, abs(x))

    # The patterns are kept in ascending order.
    no, logs = np.zeros(0, int), np.zeros(0)
    done, peak = np.zeros((2, 0), bool)

    def find(x):
        return np.searchsorted(no, x)

    def add(new):
        # Weighs new patterns if there is room for them
        nonlocal no, logs, done, peak
        new = np.unique(new)
        at = find(new)
        fresh = np.append(no, -1)[at] != new
        new, at = new[fresh], at[fresh]
        if no.size + new.size > most:
            return False
        if new.size:
            no = np.insert(no, at, new)
            logs = np.insert(logs, at, weights(new))
            done, peak = (np.insert(x, at, False) for x in (done, peak))
        return True

    def climb(at):
        # From the peaks at: False if there is no room
        every = [(at - state(at, j)*unit[j])[:, None]
                 + np.arange(size[j])*unit[j]
                 for j in np.flatnonzero(size > 5)]
        x = around(at)
        if not add(np.concatenate([v.ravel() for v in every + [x]])):
            return False
        fixed, at = np.tile(of, at.size), x.ravel()
        best = logs[find(at)]
        while at.size:
            x = around(at)
            x = np.where(fixed[:, None] == of, at[:, None], x)
            if not add(x):
                return False
            y = logs[find(x)]
            top = y.max(1)
            i = (y >= (top - step(top))[:, None]).argmax(1)
            on = np.flatnonzero(top > best + step(best))
            at, best, fixed = x[on, i[on]], top[on], fixed[on]
        return True

    add(np.zeros(1, int))
    for window in (1e-6, 5, 10, 15, 20):
        while True:
            good = logs >= logs.max() - window
            now = np.flatnonzero(good & ~done)
            if now.size:
                room = (most - no.size)//of.size
                if now.size > room:
                    if room < most/1000:
                        return no, logs, done
                    least = np.sort(logs[now])[-room - 1]
                    now = now[logs[now] > least + 1e-6]
                    if not now.size:
                        return no, logs, done
                at = no[now]
                x = around(at)
                add(x)
                now = find(at)
                done[now] = True
                peak[now] = logs[find(x)].max(1) <= logs[now] + step(logs[now])
                continue
            now = np.flatnonzero(good & peak)
            if not now.size:
                break
            portion = max(1, most//of.size**2)
            if now.size > portion:
                now = now[np.lexsort((no[now], -np.round(1e6*logs[now])))]
                now = now[:portion]
            at, peak[now] = no[now], False
            if not climb(at):
                done[find(at)] = False
                return no, logs, done
    return no, logs, done


def _compact(V, n):
    """Orthogonal steps (Householder) that make rows of V zero.

    After them only the rows that are returned have values in the first n
    columns of V. With the largest column and the largest element of it first,
    rows of very different size keep their digits. A power of two, which
    changes no digit, keeps the squares within the range of the computer.
    """
    V, done = V.copy(), []
    rows, left = np.arange(len(V)), np.arange(n)
    while rows.size and left.size:
        part = V[rows[:, None], left]
        size = abs(part).max()
        if size == 0:
            break
        part /= 2**np.floor(np.log2(size))
        j = int((part**2).sum(0).argmax())
        x = part[:, j]
        i = int(abs(x).argmax())
        x[i] += np.sign(x[i])*np.sqrt((x**2).sum())
        now, size = V[rows], 2/(x**2).sum()
        whole = abs(now) + np.outer(abs(x), abs(x) @ abs(now))*size
        V[rows] = _trim(now - np.outer(x, x @ now)*size, whole)
        done.append(rows[i])
        rows = np.delete(rows, i)
        V[rows, left[j]] = 0
        left = np.delete(left, j)
    return V[done]


# ---- More patterns than can be added up ----------------------------------

def _rough(D, G, f, Y, on, h):
    """What the search and the comparison of the sums need.

    The search for the most probable pattern and the comparison of the sums
    with each other use M = X'X and v = X'h, which are quick to change but
    lose digits if subtotals are very precise. So here (f, Y, h) their
    standard errors are at least 1/100 of that of the table. on: rows of the
    reports in Y, effect: change of the sums by the errors of the flags, rest:
    variances of the sums if all figures are right
    """
    g, own = np.diag(G), Y[on]
    X, hat = own.T @ D.C, G @ (own @ own.T)
    coef = D.coef.copy()
    coef[D.reports:] = (f**2*D.jump/g)[D.at[D.reports:]]
    member = np.zeros((D.at.size, len(D.flags)))
    for j, i in enumerate(D.flags):
        member[i, j] = 1
    return SimpleNamespace(
        M=X.T @ X, v=X.T @ h, member=member, effect=hat[:, D.at]*coef,
        rest=f**2*np.diag(hat), R=X.T @ Y.T, odds=D.odds, flags=D.flags,
        states=D.states, size=D.size)


def _base(D, at):
    """One pattern as the base (state at[j] of the sum j).

    The others are described by the flags U that they change. With O and a of
    the base, J is I + M - M O M for flags that are not set there, -O for
    those that are and O M between the two kinds, and w is v - M a or a: see
    _changed(). sets: the flags that every state of a sum changes; effect,
    rest: as in D, for changes of the base.
    """
    n = D.v.size
    z = np.zeros(n, int)
    for i, states, k in zip(D.flags, D.states, at):
        z[i] = states[k]
    on, off = np.flatnonzero(z), np.flatnonzero(z == 0)
    J, w, a = D.M + np.eye(n), D.v.copy(), np.zeros(n)
    O, back, x = np.zeros((n, n)), np.eye(n), 0.0
    if on.size:
        both, side = np.ix_(on, on), np.ix_(on, off)
        root = np.linalg.cholesky(J[both])
        # Nothing has to be eliminated in an upper triangular matrix.
        P = np.linalg.inv(root.T).T
        P = P.T @ P
        part = J[side]
        X = P @ part
        a[on] = P @ w[on]
        x = (D.odds[on].sum() - np.log(np.diag(root)).sum()
             + (a*w).sum()/2)
        J[np.ix_(off, off)] -= part.T @ X
        J[side], J[np.ix_(off, on)], J[both] = X, X.T, -P
        w[off] -= part.T @ a[on]
        w[on] = a[on]
        O[both], back[both], back[side] = P, P, -X
    return SimpleNamespace(
        at=at, z=z, l=x, a=a, O=O, J=J, w=w,
        cost=np.where(z == 1, -D.odds, D.odds), back=back,
        sets=[i[k != z[i]] for i, states in zip(D.flags, D.states)
              for k in states],
        effect=D.effect @ back,
        rest=D.rest + ((D.effect @ O)*D.effect).sum(1))


def _changed(base, U):
    """The pattern that changes the flags U of the base.

    The errors of all flags change by back N w (mean, b = N w) and by
    back N back' (covariance matrix).
    """
    J, w = base.J[U[:, None], U], base.w[U]
    if U.size == 1:
        N, size = 1/J, log(abs(J[0, 0]))
    elif U.size == 2:
        (p, q), (r, s) = J.tolist()
        d = p*s - r*q
        N, size = np.array([[s, -q], [-r, p]])/d, log(abs(d))
    elif U.size:
        q = 1/np.sqrt(abs(np.diag(J)))
        scale = np.outer(q, q)
        N = np.linalg.inv(J*scale)*scale
        size = np.linalg.slogdet(J*scale)[1] - 2*np.log(q).sum()
    else:
        N, size = J, 0.0
    b = N @ w
    return _Pattern(float(base.cost[U].sum() - size/2 + (b*w).sum()/2), U, b,
                    N)


def _pattern(D, base, to):
    """The pattern with the states to of the sums."""
    start = np.cumsum(D.size) - D.size
    return _changed(base, np.concatenate([base.sets[k] for k in start + to]))


def _coupled(D, base):
    """Which sums are not independent of each other?

    The log weight of two flags that change together differs from the sum of
    the two by more than 0.001.
    """
    m = np.diag(base.J)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        a = base.w/m
        q, c = base.J**2/np.outer(m, m), base.w*a
        r = np.maximum(1 - q, 0)
        more = (np.add.outer(c, c)*q - 2*np.outer(a, a)*base.J)/r - np.log(r)
        far = ~(abs(more) <= 0.002)
    return D.member.T @ (far @ D.member) > 0


def _moved(base, patterns, p):
    """Some patterns with the probabilities p: what they change.

    Change of the mean of every sum and of its variance against the base
    """
    mean, square = np.zeros((2, len(base.effect)))
    for x, q in zip(patterns, p):
        if x.U.size:
            W = base.effect[:, x.U]
            e = W @ x.b
            mean += q*e
            square += q*(((W @ x.N)*W).sum(1) + e**2)
    return np.column_stack((mean, square - mean**2))


def _search(D):
    """Search for the most probable pattern, the base.

    The sum that gains most goes to its best state. If no single sum gains,
    two sums change together; if no two sums gain, every sum is put into each
    of its other states and the others follow it, one by one. The patterns
    where this ends are kept (ends). one, two: patterns that change one sum
    (all states of all sums) and two sums (pairs, the state of the first one
    runs faster).
    """
    size, start = D.size, np.cumsum(D.size) - D.size
    of = np.repeat(np.arange(size.size), size)
    no = np.arange(of.size) - start[of]

    def climb(to, stay):
        x = _pattern(D, base, to).l
        while True:
            moved = to != base.at
            near = moved | linked[:, moved].any(1)
            new = np.full(of.size, -np.inf)
            for i in np.flatnonzero(near[of] & (of != stay) & (no != to[of])):
                new[i] = _pattern(D, base, _put(to, of[i], no[i])).l
            i = _first(new, step)
            if new[i] <= x + step:
                return to, x
            to, x = _put(to, of[i], no[i]), new[i]

    def places(j):
        return range(start[j], start[j] + size[j])

    def join(a, b):
        if not base.sets[a].size:
            return one[b]
        if not base.sets[b].size:
            return one[a]
        return _changed(base, np.concatenate((base.sets[a], base.sets[b])))

    base = _base(D, np.zeros(size.size, int))
    while True:
        step = 1e-9*max(1, abs(base.l))
        one = [_changed(base, U) for U in base.sets]
        l1 = _logs(one)
        i = _first(l1, step)
        if l1[i] > step:
            base = _base(D, _put(base.at, of[i], no[i]))
            continue
        linked = _coupled(D, base)
        pairs = np.argwhere(np.triu(linked, 1))
        two = [[join(a, b) for b in places(j) for a in places(i)]
               for i, j in pairs]
        ends = []
        if not two:
            break
        top = np.array([_logs(x).max() for x in two])
        q = _first(top, step)
        if top[q] > step:
            r = divmod(_first(_logs(two[q]), step), size[pairs[q, 0]])
            base = _base(D, _put(base.at, pairs[q], r[::-1]))
            continue
        # Three or more sums. pair: log weights of all changes of two sums
        pair = np.full((of.size, of.size), -np.inf)
        for (i, j), x in zip(pairs, two):
            x = _logs(x).reshape(size[j], size[i])
            pair[np.ix_(places(j), places(i))] = x
            pair[np.ix_(places(i), places(j))] = x.T
        seen, higher = set(), None
        for i in np.flatnonzero(no != base.at[of]):
            # Does another sum follow?
            if pair[i].max() <= l1[i] + step:
                continue
            ij = [i, _first(pair[i], step)]
            to = _put(base.at, of[ij], no[ij])
            if tuple(to) in seen:
                continue
            seen.add(tuple(to))
            to, x = climb(to, of[i])
            if x > step:
                higher = to
                break
            if (to != base.at).sum() > 2:
                ends.append(to)
        if higher is None:
            break
        base = _base(D, climb(higher, -1)[0])
    return SimpleNamespace(base=base, one=one, two=two, pairs=pairs, ends=ends)


def _average(D, h, N, rough, S):
    """Averages over the patterns as in _weigh().

    _weigh() does all of it for up to 3^13 patterns. With at most 50 flags
    (the number of a pattern has a binary digit for each) it takes the
    probable patterns if they hold all but 0.001 of the weight. Otherwise the
    sums are divided into groups. The link of two sums is the largest
    difference between their joint result, the others as in the base, and that
    of the two one by one: probability, mean of a sum (in standard errors),
    standard error (relative). Some patterns with two or more changed sums are
    more probable than their parts: their sums are linked by the probability
    of the pattern, and with every other sum by what the pattern changes for
    it. Links above 0.001 lead to one group, the largest ones first and equal
    ones together, as long as the group has at most 3^13 patterns. All
    patterns of a group are added up, the other sums as in the base. The
    changes that the groups bring are added; two sums of different groups add
    what they change together beyond the two one by one. The groups are not
    used if one of their probabilities differs from that of the probable
    patterns by more than twice the weight that these have lost.

    rough: function with the result of _rough(), S: covariance matrices of the
    gaps. Returns also the change (more) of the gains by the pairs of sums, and
    near: the averages are only approximate. More than 0.001 of the weight is
    lost then, or two groups have a link above 0.001 or sums that change the
    weights of each other (_coupled()).
    """
    room, size = np.log(D.size), D.size
    most = 13*log(3) + 1e-9
    whole = _weigh(D, h, N, D.states) if D.odds.size <= 50 else None
    if whole is not None and (whole.lost <= 0.001 or room.sum() <= most):
        return SimpleNamespace(**vars(whole), more=None,
                               near=whole.lost > 0.001)
    rough = rough()
    found = _search(rough)
    base, pairs = found.base, found.pairs
    start = np.cumsum(size) - size
    one = [found.one[k:k + n] for k, n in zip(start, size)]
    p1, p2 = ([_chance(x) for x in v] for v in (one, found.two))
    e1 = [_moved(base, x, p) for x, p in zip(one, p1)]

    def far(e, v):
        # Largest change e of a sum: v is its variance
        return max((abs(e[:, 0])/np.sqrt(v)).max(),
                   (abs(e[:, 1])/(2*v)).max())

    link = np.zeros((size.size, size.size))
    l1, step = _logs(found.one), 1e-9*max(1, abs(base.l))
    joint = list(found.ends)
    for (i, j), x, p in zip(pairs, found.two, p2):
        e = _moved(base, x, p)
        link[i, j] = max(abs(p - np.outer(p1[j], p1[i]).ravel()).sum()/2,
                         far(e - e1[i] - e1[j], base.rest + e[:, 1]))
        l2 = _logs(x)
        for r in np.flatnonzero(l2 > log(0.001)):
            to = divmod(int(r), size[i])[::-1]
            if l2[r] > max(l1[start[i] + to[0]], l1[start[j] + to[1]]) + step:
                joint.append(_put(base.at, [i, j], to))
    for to in joint:
        x = _pattern(D, base, to)
        p = _logistic(x.l)
        if p <= 0.001:
            continue
        on, e = to != base.at, _moved(base, [x], [p])
        link[np.ix_(on, on)] = np.maximum(
            link[np.ix_(on, on)], max(p, far(e, base.rest + e[:, 1])))
        there = _base(rough, to)
        for k in np.flatnonzero(~on):
            x = [_changed(there, U)
                 for U in there.sets[start[k]:start[k] + size[k]]]
            q = _chance(x)
            e = _moved(there, x, q) - e1[k]
            link[k, on] = np.maximum(link[k, on], p*max(
                abs(q - p1[k]).sum()/2, far(e, base.rest + e1[k][:, 1])))
    link = np.maximum(link, link.T)
    group = np.arange(size.size)
    open_ = np.argwhere(np.tril(link > 0.001, -1))
    value = link[open_[:, 0], open_[:, 1]]
    while value.size:
        now, new = value >= value.max()*(1 - 1e-6), group.copy()
        for q in open_[now]:
            i, j = np.sort(new[q])
            new[new == j] = i
        for k in np.unique(new):
            if room[new == k].sum() <= most:
                group[new == k] = k
        open_, value = open_[~now], value[~now]
    apart = group[:, None] != group
    # The base, and what every group changes
    still = [x[[i]] for x, i in zip(D.states, base.at)]
    first = _weigh(D, h, N, still)
    lost = (link*apart).max()
    p, a, T, A = first.p, first.a, first.T, first.A
    for k in np.unique(group):
        x = _weigh(D, h, N, [free if j == k else one for free, one, j
                             in zip(D.states, still, group)])
        lost = max(lost, x.lost)
        p, a, T, A = (p + x.p - first.p, a + x.a - first.a,
                      T + x.T - first.T, A + x.A - first.A)
    # use: patterns of two sums and of one sum with their probabilities,
    # counted several times
    left = np.flatnonzero((link[pairs[:, 0], pairs[:, 1]] > 1e-6)
                          & apart[pairs[:, 0], pairs[:, 1]])
    use = [(found.two[q], p2[q], 1) for q in left]
    times = np.bincount(pairs[left].ravel(), minlength=size.size)
    use += [(one[j], p1[j], -times[j]) for j in np.flatnonzero(times)]
    n, last = D.odds.size, len(N)
    change, mean = np.zeros((2, n))
    O, between = np.zeros((2, n, n))
    count = []
    for x, chance, times in use:
        first = np.zeros(n)
        for c, q in zip(x, chance):
            U = c.U
            if q <= 1e-12 or not U.size:
                continue
            w, at = times*q, (U[:, None], U)
            change[U] += w
            mean[U] += w*c.b
            first[U] += q*c.b
            O[at] += w*c.N
            between[at] += w*np.outer(c.b, c.b)
            count.append((at, c.N, w))
        U = np.flatnonzero(first)
        between[U[:, None], U] -= times*np.outer(first[U], first[U])
    p = np.clip(p + np.where(base.z == 1, -change, change), 0, 1)
    if whole is not None and abs(whole.p - p).max() > 2*whole.lost:
        return SimpleNamespace(**vars(whole), more=None, near=True)
    back = base.back
    for q in range(last):
        H = rough.R @ S[q] @ rough.R.T
        if q == last - 1:
            H = H + np.eye(n)
        near = back.T @ H @ back
        more = between if q == last - 1 else np.zeros((n, n))
        for at, one_n, w in count:
            more[at] += w*(one_n @ near[at] @ one_n)
        side = base.O @ H @ back @ O @ back.T
        A[q] += side + side.T + back @ more @ back.T
    return SimpleNamespace(
        p=p, a=a + back @ mean, T=T, more=back @ O @ back.T @ rough.R, A=A,
        near=lost > 0.001 or bool((_coupled(rough, base) & apart).any()))
