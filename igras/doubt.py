"""Option doubt of igras(): which figure is wrong if a subtotal and the table
disagree?

A sum of cells with uncertain subtotals has several figures: its reports and
the value of the table after step 3 (given the exact subtotals). Each of them
can be wrong, with a small prior probability. A wrong figure has one more
error; its variance is 99 times that of the difference between report and
table, g + s^2. Each figure has a flag, 1 if it is wrong. Reports of the same
sum share the flag of the table. A report and the value of the table are not
wrong at the same time, so a sum with one report has three states. A pattern
is a state for every sum. It leads to a table as in step 4, and the result is
the mean of these tables, weighted by the probabilities of the patterns.

Y Y' is the inverse of the covariance matrix of the gaps of the subtotals if
all figures are right, and K the gain. C shows what the errors of the flags
(variance 1) add to the gaps. With M = C'Y Y'C and v = C'Y Y'gap, rows and
columns of the flags that are set, these errors have the covariance matrix
O = (I + M)^-1 and the mean a = O v. The log weight of the pattern is
    sum(log odds) - log|I + M|/2 + v'a/2,
and the gaps change by coef*a: coef is minus the additional standard error
for a report, and this standard error times s^2/g for the value of the table.

This file has the patterns and their average; _doubt() in reconcile.py joins
them to step 4.
"""
from collections import namedtuple
from itertools import product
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


def _model(G, s, Y, h, share):
    """Flags and states.

    G: covariance matrix of the sums, s: standard errors of the reports, Y:
    their rows of Y, h = Y'gap.
    """
    m, g = s.size, np.diag(G)
    # The same sum, or sums that exact information ties together
    same = abs(G) > (1 - 1e-9)*np.sqrt(np.outer(g, g))
    sums, of = np.unique(same.argmax(1), return_inverse=True)
    number = np.bincount(of)
    if number.max() > 10:
        raise IGRASInputError(
            "doubt: more than 10 subtotals report the same sum of cells")
    # Additional standard error of a wrong figure: the same for the reports of
    # a sum and for its value in the table
    more = np.sqrt(99*g*(1 + (number/np.bincount(of, g/s**2))[of]))
    reports = m if share[0] > 0 else 0
    tables = sums.size if share[1] > 0 else 0
    own, its = np.arange(reports), sums[:tables]
    at = np.concatenate((own, its))
    coef = np.concatenate((-more[own], (s**2*more/g)[its]))
    X = Y.T @ np.hstack((np.diag(more)[:, own], G[:, its]*(more/g)[its]))
    hat = G @ (Y @ Y.T)
    flags, states = [], []
    member = np.zeros((at.size, sums.size))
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
        member[i, j] = 1
    # effect: change of the sums by the errors of the flags, rest: variances of
    # the sums if all figures are right
    return SimpleNamespace(
        M=X.T @ X, v=X.T @ h,
        odds=np.array([_logit(p) for p, n in zip(share, (reports, tables))
                       for _ in range(n)]),
        flags=flags, states=states, size=np.array([len(x) for x in states]),
        member=member, effect=hat[:, at]*coef, rest=s**2*np.diag(hat), X=X,
        at=at, coef=coef, more=more, sum=of, reports=reports, tables=tables)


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
        P = np.linalg.inv(root)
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


def _pattern(D, base, to, on=slice(None)):
    """The pattern with the states to of the sums on, the others as in base."""
    start = (np.cumsum(D.size) - D.size)[on]
    return _changed(base, np.concatenate([base.sets[k] for k in start + to]))


def _coupled(D, base):
    """Which sums are not independent of each other?

    The log weight of two flags that change together differs from the sum of
    the two by more than 0.001.
    """
    m = np.diag(base.J)
    a = base.w/m
    q, c = base.J**2/np.outer(m, m), base.w*a
    r = np.maximum(1 - q, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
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


def _window(D, found, on):
    """Patterns of the sums on that count, the other sums as in the base.

    From the known ones all changes of one sum are looked at, first from
    patterns with at least 1/10 of the largest weight, then 1/100 and so on,
    until there are 4096.
    """
    base, inside = found.base, np.isin(np.arange(D.size.size), on)
    known = [base.at[on]]
    known += [to[on] for to in found.ends if inside[to != base.at].all()]
    for (i, j), x in zip(found.pairs, found.two):
        if inside[i] and inside[j]:
            for r in np.flatnonzero(_logs(x) >= log(1e-8)):
                known.append(_put(known[0], np.searchsorted(on, (i, j)),
                                  divmod(r, D.size[i])[::-1]))
    known = list(dict.fromkeys(tuple(to.tolist()) for to in known))
    seen, out = set(known), [_pattern(D, base, to, on) for to in known]
    x, new = _logs(out), np.ones(len(out), bool)
    for cut in range(1, 9):
        while True:
            now = np.flatnonzero(new & (x >= x.max() + log(10.0**-cut)))
            if not now.size:
                break
            new[now] = False
            more = dict.fromkeys(
                known[i][:j] + (k,) + known[i][j + 1:]
                for i in now for j in range(on.size)
                for k in range(D.size[on[j]]))
            more = [to for to in more if to not in seen]
            if len(known) + len(more) > 4096:
                return out
            known += more
            seen.update(more)
            out += [_pattern(D, base, to, on) for to in more]
            x = np.append(x, _logs(out[x.size:]))
            new = np.append(new, np.ones(len(more), bool))
    return out


def _average(D, H):
    """Averages over the patterns.

    Probability p and mean error a of every flag, mean O of the covariance
    matrices, and for every matrix h of H the mean A of O h O, to the last one
    of which the covariance matrix of a between the patterns is added.

    Up to 4096 patterns are all added up. Otherwise the sums are divided into
    groups. The link of two sums is the largest difference between their joint
    result, the others as in the base, and that of the two one by one:
    probability, mean of a sum (in standard errors), standard error
    (relative). Links above 0.01 lead to one group. Within a group the
    patterns are added up, all of them (up to 256) or those that count. The
    changes that the groups bring are added; two sums of different groups add
    what they change together beyond the two one by one.
    """
    n, size = D.v.size, D.size

    def every(on):
        # The state of the first sum runs fastest.
        return [_pattern(D, base, to[::-1], on)
                for to in product(*(range(size[j]) for j in on[::-1]))]

    # use: patterns with their probabilities, counted several times
    if np.log(size).sum() <= log(4096) + 1e-9:
        base = _base(D, np.zeros(size.size, int))
        x = every(np.arange(size.size))
        use = [(x, _chance(x), 1)]
    else:
        found = _search(D)
        base, pairs = found.base, found.pairs
        one = [found.one[k - m:k] for k, m in zip(np.cumsum(size), size)]
        p1, p2 = ([_chance(x) for x in v] for v in (one, found.two))
        e1 = [_moved(base, x, p) for x, p in zip(one, p1)]

        def most(e, v):
            # Largest change e of a sum: v is its variance
            return max((abs(e[:, 0])/np.sqrt(v)).max(),
                       (abs(e[:, 1])/(2*v)).max())

        link = np.zeros(len(pairs))
        for q, (i, j) in enumerate(pairs):
            e = _moved(base, found.two[q], p2[q])
            link[q] = max(abs(p2[q] - np.outer(p1[j], p1[i]).ravel()).sum()/2,
                          most(e - e1[i] - e1[j], base.rest + e[:, 1]))
        for to in found.ends:
            x = _pattern(D, base, to)
            p = _logistic(x.l)
            e, on = _moved(base, [x], [p]), to != base.at
            q = on[pairs].all(1)
            link[q] = np.maximum(link[q],
                                 max(p, most(e, base.rest + e[:, 1])))
        group, room = np.arange(size.size), np.log(size)
        for q in np.flatnonzero(link > 0.01):
            i, j = np.sort(group[pairs[q]])
            if i != j:
                group[group == j] = i
                room[i] += room[j]
        use = []
        for k in np.unique(group):
            on = np.flatnonzero(group == k)
            x = (one[k] if on.size == 1 else
                 every(on) if room[k] <= log(256) + 1e-9 else
                 _window(D, found, on))
            use.append((x, _chance(x), 1))
        left = np.flatnonzero(
            (link > 1e-6) & (group[pairs[:, 0]] != group[pairs[:, 1]]))
        use += [(found.two[q], p2[q], 1) for q in left]
        times = np.bincount(pairs[left].ravel(), minlength=size.size)
        use += [(one[j], p1[j], -times[j]) for j in np.flatnonzero(times)]
    p, mean = np.zeros((2, n))
    N, between = np.zeros((2, n, n))
    count = []
    for x, chance, times in use:
        first = np.zeros(n)
        for c, q in zip(x, chance):
            U = c.U
            if q <= 1e-12 or not U.size:
                continue
            w, at = times*q, (U[:, None], U)
            p[U] += w
            mean[U] += w*c.b
            first[U] += q*c.b
            N[at] += w*c.N
            between[at] += w*np.outer(c.b, c.b)
            count.append((at, c.N, w))
        U = np.flatnonzero(first)
        between[U[:, None], U] -= times*np.outer(first[U], first[U])
    O, back, A = base.O, base.back, []
    for h in H:
        near, a = back.T @ h @ back, np.zeros((n, n))
        for at, one_n, w in count:
            a[at] += w*(one_n @ near[at] @ one_n)
        side = O @ h @ back @ N @ back.T
        A.append(O @ h @ O + side + side.T + back @ a @ back.T)
    A[-1] = A[-1] + back @ between @ back.T
    return SimpleNamespace(
        p=np.clip(np.where(base.z == 1, 1 - p, p), 0, 1),
        a=base.a + back @ mean, O=O + back @ N @ back.T, A=A)
