"""Bayesian table estimates and decisions under expected WAPE."""
from types import SimpleNamespace as Record
import numpy as np
from scipy import linalg, sparse
from scipy.special import ndtr, log_ndtr, ndtri_exp, expit, logsumexp
from scipy.integrate import quad
from scipy.optimize import brentq, linprog
from .estimator import igras
from .balance import _limits
from .reconcile import _cell_limits
from ._large_table import free_cells, reduced_normal, large_table
from ._reduced import tile_fit, igras_reduced


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _num(x):
    a = np.asarray(x)
    _check(a.dtype.kind in "iuf" and np.isfinite(a).all(),
        "Expected finite numbers")
    return a.astype(float)


def _vec(x, n, scalar=False):
    a = _num(x).ravel()
    _check(len(a) == n or (scalar and len(a) == 1), "Incorrect vector length")
    return np.broadcast_to(a, n)


def _prob(x):
    v = _vec(x, 1)[0]
    _check(0 <= v <= 1, "Invalid probability")
    return v


def table_prior(mean=None, sd=None, p_change=.02, shift=0, inflation=10,
                directions=None):
    if directions is not None:
        _check(sd is None and 1 <= len(directions) <= 4,
            "Give sd or 1 to 4 directions")
    return Record(mean=mean, sd=sd, p=_prob(p_change), shift=shift,
                  inflation=inflation, directions=directions)


def scenario_prior(tables, prob, changed):
    p = _vec(prob, len(tables))
    _check(len(p) and p.max() > 0 and p.min() >= 0,
        "Invalid scenario probabilities")
    c = np.asarray(changed)
    _check(c.dtype.kind == "b" and c.shape == p.shape,
        "One change flag per table")
    p = p / p.max()
    return Record(tables=tables, prob=p/p.sum(), changed=c)


def source_prior(p_bad=.02, bad_scale=10, rho=0, p_bad_change=None,
                 correlation=None):
    return Record(p=p_bad, q=p_bad if p_bad_change is None else p_bad_change,
                  scale=bad_scale, rho=rho,
                      corr={} if correlation is None else correlation)


def _observations(dims, margins, errors, sub, source, ids, rel):
    nr, nc = dims
    n = nr*nc
    k = 0 if margins[2] is None else np.size(margins[2])
    _check((sub is not None) == (k > 0) and (k or errors[2] is None),
        "Incomplete subtotals")
    L = np.atleast_2d(sub) if k else np.empty((0, n))
    _check(L.shape == (k, n) and np.isin(L, [0, 1]).all() and (L.sum(
        1)>0).all(), "Invalid mask")
    A = np.vstack((np.repeat(np.eye(nr), nc, 1), np.tile(np.eye(nc), nr), L))
    b = np.concatenate([_vec(v, j) for v, j in zip(margins, (nr, nc, k)) if j])
    s = np.concatenate([_vec(0 if v is None else v, j, True)
                        for v, j in zip(errors, (nr, nc, k)) if j])
    _check((s>=0).all(), "Negative standard error")
    labels = [f"{name}{i+1}" for name, j in zip(("row", "col", "sub"), (nr, nc,
        k))
              for i in range(j)]

    def expand(v):
        if v is None:
            return labels
        x = [v] if isinstance(v, str) else list(v)
        _check(all(isinstance(t, str) and t for t in x), "Invalid labels")
        if len(x)==k:
            _check(set(x).isdisjoint(labels[:nr+nc]),
                "Give full list for shared margins")
            return labels[:nr+nc]+x
        _check(len(x)==len(b), "Wrong label count")
        return x

    g, rid = expand(source), expand(ids)
    copies = np.arange(len(b))
    groups = {}
    for i, key in enumerate(g):
        for j in range(i):
            if key!=g[j] or (ids is not None and rid[i]!=rid[j]):
                continue
            same = b[i]==b[j] and s[i]==s[j] and np.array_equal(A[i], A[j])
            _check(ids is None or same, "Inconsistent copies")
            if same:
                copies[i] = j
                break
        if copies[i]==i and s[i]:
            groups.setdefault(key, []).append(i)

    def param(x):
        if isinstance(x, dict):
            _check(x.keys()==groups.keys(), "Specify every uncertain source")
            return np.array([_vec(x[key], 1)[0] for key in groups])
        return _vec(x, 1)[0]

    P = np.vstack([np.broadcast_to(z, len(groups)) for z in map(param, (rel.p,
        rel.q))])
    scale, rho = param(rel.scale), param(rel.rho)
    _check(np.all((P>=0)&(P<=1)) and np.all(scale>1) and np.all(abs(rho)<1)
           and set(rel.corr)<=groups.keys(), "Invalid source prior")
    blocks = []
    for j, (key, i) in enumerate(groups.items()):
        m = len(i)
        r = np.broadcast_to(rho, len(groups))[j]
        C = r+(1-r)*np.eye(m)
        if key in rel.corr:
            _check(r==0, "Use rho or a correlation matrix")
            C = _num(rel.corr[key])
        _check(C.shape==(m, m) and np.max(abs(C-C.T))<1e-12
               and np.max(abs(C.diagonal()-1))<1e-12, "Invalid correlation")
        U = np.linalg.cholesky(C)
        blocks.append(Record(key=key, ix=i, n=m, p=P[:, j],
            scale=np.broadcast_to(scale, len(groups))[j], U=U))
    return Record(A=A, b=b, s=s, g=g, labels=labels, copies=copies,
        blocks=blocks)


def _feasible(T, h, tol=1e-9):
    return (np.all((T>=h.lo-tol)&(T<=h.hi+tol)&((h.lo<=0)|(T>0))&
                   ((h.hi>=0)|(T<0))&((h.lo!=0)|(h.hi!=0)|(T==0)), axis=-1)
            & np.all(abs(T@h.C.T-h.b)<=tol*np.maximum(1, abs(h.b)), axis=-1))


def _normalize(logw):
    w = np.exp(logw-logsumexp(logw))
    _check(np.isfinite(w).all(), "Likelihood out of range")
    return w/w.sum()


def _discrete(p, cell, unit, h, o):
    raw = np.stack([cell(a, False) for a in p.tables])
    T = raw/unit
    blocks = o.blocks
    valid = _feasible(T, h)
    q = p.prob*valid
    _check(q.sum()>0, "No possible scenario")
    q /= q.sum()
    i = q>0
    T, c = T[i], p.changed[i]
    w = np.log(q[i])
    bad = np.zeros((len(T), len(blocks)))
    for j, b in enumerate(blocks):
        # Subtract in the input units before scaling by the reported errors.
        delta = o.b[b.ix, None]-o.A[b.ix]@raw[i].T
        e = linalg.solve_triangular(b.U, delta/o.s[b.ix, None], lower=True)
        prob = b.p[c.astype(int)]
        l = .5*np.sum(e**2, 0)
        r = .5*np.sum((e/b.scale)**2, 0)
        offset = min(l[prob<1].min(initial=np.inf),
            r[prob>0].min(initial=np.inf))
        with np.errstate(divide="ignore"):
            a = np.log1p(-prob)-(l-offset)
            d = np.log(prob)-b.n*np.log(b.scale)-(r-offset)
        bad[:, j] = expit(d-a)
        ll = np.logaddexp(a, d)
        w += ll-ll.max()
    w = _normalize(w)
    out = np.zeros(len(q))
    out[i] = w
    return Record(T=T, w=w, bad=bad, c=c, prior=q@p.changed, lines=[],
                  scenarios=np.column_stack((p.changed, valid, p.prob, q, out)),
                  diagnostics=dict(approximate=False, nodes=len(w),
                      integration="discrete"))


def _condition(m, D, h):
    fixed = h.lo==h.hi
    B = h.C@D
    B[abs(B)<=1e-13*(abs(h.C)@abs(D))] = 0
    B = np.vstack((B, D[fixed]))
    rhs = np.r_[h.b-h.C@m, h.lo[fixed]-m[fixed]]
    used = B.any(1)
    if used.any():
        scale = np.max(abs(B[used]), 1)
        U, s, V = np.linalg.svd(B[used]/scale[:, None], full_matrices=True)
        r = np.count_nonzero(s>1e-12*s[0])
        m = m+D@(V[:r].T@((U[:, :r].T@(rhs[used]/scale))/s[:r]))
        Q = np.empty((len(V), 0))
        for a in V[r:].T@V[r:]:
            if Q.shape[1]==len(V)-r:
                break
            for _ in range(2):
                a = a-Q@(Q.T@a)
            if np.linalg.norm(a)>1e-10:
                Q = np.column_stack((Q, a/np.linalg.norm(a)))
        _check(Q.shape[1]==len(V)-r, "Unstable null space")
        D = D@Q
    _check(D.shape[1]<=4, "More than four dimensions")
    _check(np.all(abs(h.C@m-h.b)<=1e-9*np.maximum(1, abs(h.b))) and
           np.all(abs(m[fixed]-h.lo[fixed])<=1e-9),
               "Conflicting exact restrictions")
    m[fixed], D[fixed] = h.lo[fixed], 0
    return m, D


def _regions(m, D, h):
    A, r = np.vstack((D, -D)), np.r_[h.hi-m, m-h.lo]
    A, r = A[np.isfinite(r)], r[np.isfinite(r)]
    out = []
    for j in range(D.shape[1]-1, -1, -1):
        mag = np.max(abs(A), 1)
        i = mag>1e-13*np.max(abs(D))
        _check(np.all(r[~i]>=-1e-10), "Infeasible determined cell")
        A, r = A[i]/mag[i, None], r[i]/mag[i]
        v = A[:, j]
        def lines(i):
            return np.column_stack((r[i], -A[i, :j]))/v[i, None]
        up, down = lines(v>1e-13), lines(v< -1e-13)
        out.insert(0, (up, down))
        if j:
            _check(len(up)*len(down)<=10000, "Too many projected bounds")
            delta = (up[:, None]-down).reshape(-1, j+1)
            i = abs(v)<=1e-13
            A, r = np.vstack((A[i, :j], -delta[:, 1:])), np.r_[r[i], delta[:,
                0]]
    return out


def _grid(m, D, h, rule):
    Z, w = np.empty((1, 0)), np.zeros(1)
    for up, down in _regions(m, D, h):
        def bound(L, reduce, initial):
            y = np.full(len(Z), initial)
            for a in L:
                y = reduce(y, a[0]+Z@a[1:])
            return y
        lo, hi = bound(down, np.maximum, -np.inf), bound(up, np.minimum, np.inf)
        flip = lo>0
        b = log_ndtr(np.where(flip, -lo, hi))
        width = -np.expm1(log_ndtr(np.where(flip, -hi, lo))-b)
        _check(np.all(np.isfinite(b)&(width>0)), "Empty interval")
        w = w+b+np.log(width)
        if rule is None:
            return None, w
        u, logw = rule
        lp = b[:, None]+np.log1p(-width[:, None]*(1-u))
        z = ndtri_exp(lp)*np.where(flip, -1, 1)[:, None]
        Z = np.column_stack((np.repeat(Z, len(u), axis=0), z.ravel()))
        w = (w[:, None]+logw).ravel()
    T = m+Z@D.T
    _check(_feasible(T, h).all(), "Grid violates bounds")
    return T, w


def _orient(m, D, h, blocks):
    """Average over equally well resolved axes in tied eigenspaces."""
    if D.shape[1]<2:
        return [D]
    v = np.sum(D*D, axis=1)
    i = v>0
    Z = np.vstack([D]+[b.A@D for b in blocks]+[
        D[i]/np.hypot(np.sqrt(v[i]), m[i]-e[i])[:, None] for e in (h.lo, h.hi)])
    if not Z.any():
        return [D]
    Z /= abs(Z).max()
    w, Q = np.linalg.eigh(Z.T@Z)
    bases = [D[:, :0]]
    split = np.flatnonzero(-np.diff(w[::-1])>1e-7*w[-1])+1
    for V in np.split(Q[:, ::-1], split, axis=1):
        B = D@V
        d = B.shape[1]
        if d==1:
            bases = [np.hstack((U, B)) for U in bases]
            continue
        scale = np.linalg.norm(B, axis=1)
        axes = [np.empty((d, 0))]
        for _ in range(d):
            more = []
            for R in axes:
                P = B-(B@R)@R.T
                P -= (P@R)@R.T
                length = np.linalg.norm(P, axis=1)
                use = length>=length.max()/4
                use &= scale<=scale[use].min()+1e-9*scale.max()
                rays = []
                for i in np.flatnonzero(use&(length>=(
                    1-1e-9)*length[use].max())):
                    u = P[i]/length[i]
                    if any(abs(u@v)>1-1e-12 for v in rays):
                        continue
                    rays.append(u)
                    more.append(np.column_stack((R, u)))
                    _check(len(more)*len(bases)<=64, "Over 64 tied grids")
            axes = more
        bases = [np.hstack((U, B@R)) for U in bases for R in axes]
    return bases


def _normal(p, m, D0, sd, shift, infl, h, blocks, order, compact):
    states = []
    for c, mass in enumerate([1-p.p, p.p]):
        if not mass:
            continue
        center = m+c*shift
        scale = infl if c else np.ones_like(m)
        if hasattr(h, "space"):
            v, U = reduced_normal(center, sd*scale, h.space)
        elif D0 is None:
            fix = h.lo==h.hi
            center[fix] = h.lo[fix]
            _check(np.all(sd[~fix]>0) and np.sum(~fix)<=4+len(h.b),
                "Check SD and dimension")
            free = np.flatnonzero(~fix)
            D = np.zeros((len(m), len(free)))
            D[free, np.arange(len(free))] = (sd*scale)[free]
            v, U = _condition(center, D, h)
        else:
            D = D0*scale[:, None]
            v, U = _condition(center, D, h)
        grids = _orient(v, U, h, blocks)
        probs = np.array([b.p[c] for b in blocks])
        flags = np.where((probs>0)&(probs<1))[0]
        _check(len(flags)<=10, "Too many uncertain sources")
        states.extend((c, mass/len(grids), v, U, probs, flags) for U in grids)
    d = states[0][3].shape[1]
    _check(all(a[3].shape[1]==d for a in states), "Unstable rank")
    if order is None:
        order = [1, 121, 25, 11, 7][d]
    _check(not d or (3<=order<=301 and int(order)==order), "Invalid order")
    compact = compact and d==1
    count = sum(2**len(a[-1]) for a in states)
    size = count*(int(order)**d if not compact else 1)
    _check(size<=250000 and size*(len(m)+len(blocks))<=3000000,
        "Quadrature too large")
    rule = None
    if d and not compact:
        u, w = np.polynomial.legendre.leggauss(int(order))
        rule = (1+u[::-1])/2, np.log(w[::-1]/2)
    parts, weights, flags_out, changed, lines = [], [], [], [], []
    for c, mass, v, U, probs, flags in states:
        T, lw = _grid(v, U, h, rule)
        base = logsumexp(lw)
        design = [np.column_stack((b.y-b.A@v, b.A@U)) for b in blocks]
        for f in range(1<<len(flags)):
            bad = probs==1
            bad[flags] = f>>np.arange(len(flags)) & 1
            ll = np.log(mass)+np.log(np.where(bad, probs, 1-probs)).sum()
            z, G = v, U
            if blocks:
                k = [b.scale if flag else 1 for b, flag in zip(blocks, bad)]
                ll -= sum(b.n*np.log(s) for b, s in zip(blocks, k))
                J = np.vstack([a/s for a, s in zip(design, k)])
                y, W = J[:, 0], J[:, 1:]
                if d:
                    Q, R = np.linalg.qr(np.vstack((W, np.eye(d))))
                    a = np.linalg.solve(R, Q[:len(y)].T@y)
                    ll -= .5*(a@a)+np.log(abs(R.diagonal())).sum()
                    y = y-W@a
                    z = v+U@a
                    G = np.linalg.solve((R*np.sign(R.diagonal())[:, None]).T,
                        U.T).T
                ll -= .5*(y@y)
                T, lw = _grid(z, G, h, rule)
            if d==1:
                lines.append((z, G[:, 0], ll+logsumexp(lw)-base))
            if not compact:
                parts.append(T)
            weights.append(ll+lw-base)
            flags_out.append(np.tile(bad, (len(lw), 1)))
            changed.extend([c]*len(lw))
    w = _normalize(np.concatenate(weights))
    return Record(T=None if compact else np.vstack(parts), w=w,
        bad=np.vstack(flags_out),
                  c=np.array(changed, dtype=bool), prior=p.p, lines=lines,
                      scenarios=None,
                  diagnostics=dict(approximate=bool(d), dimensions=d,
                      grids=len(states),
                                   patterns=sum(dict((s[0],
                                       1<<len(
                                       s[-1])) for s in states).values()),
                                   nodes=0 if compact else len(w),
                                       integration="quadrature"))


def _one(lines, h, A, level):
    m, D, _ = lines[0]
    j = np.argmax(abs(D))
    if D[j]==0:
        return
    v = D/D[j]
    b = m-v*m[j]
    if any(u[j]==0 or np.max(abs(u/u[j]-v))>1e-11 or np.max(abs(
        a-v*a[j]-b))>1e-11
           for a, u, _ in lines):
        return
    signs = (h.lo>0).astype(float)-(h.hi<0)
    g, s = signs@b, signs@v
    i = v!=0
    ends = (np.stack((h.lo, h.hi))[:, i]-b[i])/v[i]
    lo, hi = ends.min(0).max(), ends.max(0).min()
    mu, sd, lw = np.asarray([(a[j], abs(u[j]), w) for a, u, w in lines]).T
    p = _normalize(lw)
    a, z = (lo-mu)/sd, (hi-mu)/sd
    mass = ndtr(z)-ndtr(a)
    if np.min(mass)<1e-5:
        return
    def pdf(t):
        return np.exp(-.5*t*t)/np.sqrt(2*np.pi)
    def F(t):
        return (ndtr((t-mu)/sd)-ndtr(a))/mass
    r = (pdf(a)-pdf(z))/mass
    variance = 1+(np.nan_to_num(a)*pdf(a)-np.nan_to_num(z)*pdf(z))/mass-r*r
    # Centering the density on a narrow box avoids loss of variance.
    for i in np.flatnonzero(z-a < .1):
        t, d = (a[i]+z[i])/2, (z[i]-a[i])/2
        prev, cur, total, first, second = 0., 1., 1., 0., 1/3
        for k in range(1, 17):
            prev, cur = cur, -d*(t*cur+d*prev)/k
            if k%2:
                first += cur/(k+2)
            else:
                total += cur/(k+1)
                second += cur/(k+3)
        r[i] = t+d*first/total
        variance[i] = d*d*(second/total-(first/total)**2)
    if np.min(variance)<1e-8:
        return
    avg = mu+sd*r
    center = p@avg
    spread = np.sqrt(p@((avg-center)**2+sd**2*variance))
    span = max(lo, min(mu-12*sd)), min(hi, max(mu+12*sd))
    def root(f):
        return brentq(f, *span, xtol=1e-14*max(1, *map(abs, span)))
    tail = (1-level)/2
    lower = root(lambda t:p@F(t)-tail)
    upper = root(lambda t:tail-p@((ndtr((mu-t)/sd)-ndtr(-z))/mass))
    def stats(x, y):
        l, u = x+y*lower, x+y*upper
        return np.column_stack((x+y*center, abs(y)*spread, np.minimum(l, u),
            np.maximum(l, u)))
    constant = np.isfinite([lo, hi]).all() and abs(s)*max(abs(lo),
        abs(hi))<=1e-12*g
    if constant:
        med = root(lambda t:p@F(t)-.5)
        def loss(t):
            below = (t-mu)*F(t)+sd*(pdf((t-mu)/sd)-pdf(a))/mass
            # Integrate the lower partial moment directly on narrow intervals.
            for i in np.flatnonzero(z-a < .1):
                width = (t-mu[i])/sd[i]-a[i]
                prev, cur, value = 0., 1., .5
                for k in range(1, 17):
                    prev, cur = cur, -width*(a[i]*cur+width*prev)/k
                    value += cur/((k+1)*(k+2))
                below[i] = sd[i]*pdf(a[i])*width**2*value/mass[i]
            return p@(avg-t+2*below)/g
    else:
        def area(t, absolute=False):
            total = 0.
            for l, u, m0, d, q in zip(np.maximum(a, -12), np.minimum(z, 12), mu,
                sd, p/mass):
                k = min(u, max(l, (t-m0)/d))
                def f(x):
                    y = m0+d*x
                    return pdf(x)/(g+s*y)*(abs(t-y) if absolute else 1)
                for left, right in [(l, k), (k, u)] if absolute else [(l, k)]:
                    if left<right:
                        # At an endpoint the remaining interval can have no
                        # interior machine number. Do not subdivide it.
                        if right-left <= 1e-12*max(1, abs(left)):
                            total += q*(right-left)*f((left+right)/2)
                        else:
                            total += q*quad(f, left, right, epsabs=0,
                                epsrel=1e-10)[0]
            return total
        total = area(np.inf)
        med = root(lambda t:area(t)/total-.5)
        def loss(t):
            return area(t, True)
    risk = 100*sum(abs(v))*np.array([loss(med), loss(center)])
    if min(risk)<0 or risk[0]>risk[1]+1e-9 or not _feasible(b+v*med, h):
        return
    return b+v*med, risk, stats(b, v), stats(A@b, A@v), constant


def _stats(T, w, level):
    ref = T[w.argmax()]
    mu = ref+w@(T-ref)
    sd = np.sqrt(w@((T-mu)**2))
    tail = (1-level)/2
    tie = min(4e-15, tail/2)
    limits = []
    for t in T.T:
        i = t.argsort()
        p = w[i].cumsum()
        p[-1] = 1
        limits.append(t[i[np.searchsorted(p, [tail-tie, 1-tail-tie])]])
    return np.column_stack((mu, sd, limits))


def _project_face(x, mu, lo, hi, C):
    """Find the nearest point to the mean among the WAPE minimizers."""
    unit = max(1., abs(x).max(), abs(mu).max())
    free = hi - lo > 1e-11 * unit
    n = int(free.sum())
    if not n:
        return x
    z = x[free] / unit
    mu = mu[free] / unit
    lo = np.minimum(lo[free] / unit, z)
    hi = np.maximum(hi[free] / unit, z)
    # Fixed entries and redundant margins do not enter the projection.
    M = C[:, free].T
    if M.shape[1]:
        Q, R, _ = linalg.qr(M, mode="economic", pivoting=True)
        M = Q[:, abs(R.diagonal()) > 1e-12]
    m = M.shape[1]
    if m == n:
        return x
    active, side = [], []
    for _ in range(20000):
        B = np.zeros((n, len(active)))
        B[active, np.arange(len(active))] = side
        A = np.column_stack((M, B))
        d = mu - z
        if A.shape[1]:
            Q, R = linalg.qr(A, mode="economic")
            _check(len(R) == A.shape[1] and np.all(abs(R.diagonal()) > 1e-12),
                   "Dependent active bounds")
            d -= Q @ (Q.T @ d)
            d -= Q @ (Q.T @ d)
        if abs(d).max() <= 1e-13:
            if not active:
                break
            price = linalg.solve_triangular(R, Q.T @ (mu - z))[m:]
            drop = np.flatnonzero(price < -1e-12)
            if not len(drop):
                break
            j = min(drop, key=active.__getitem__)
            del active[j], side[j]
        else:
            d[active] = 0
            ratio = np.full(n, np.inf)
            up, down = d > 1e-14, d < -1e-14
            ratio[up] = (hi[up] - z[up]) / d[up]
            ratio[down] = (lo[down] - z[down]) / d[down]
            j = ratio.argmin()
            z += max(0., min(1., ratio[j])) * d
            if ratio[j] < 1:
                active.append(j)
                side.append(np.sign(d[j]))
    else:
        raise ValueError("Tie projection failed to converge")
    out = x.copy()
    out[free] = z * unit
    return out


# Each table has its own sum of absolute cell values. Divide its
# probability by this sum before minimizing the absolute errors.
# Among tied estimates choose the one closest to the posterior mean.
def _decide(T, w, mu, h):
    n = T.shape[1]
    g = abs(T).sum(1)
    _check(np.all(g>0), "Zero gross")
    T, w = T[w>0], (w/g)[w>0]
    def risk(x):
        return 100*(w@abs(T-x).sum(1))
    lines = []
    for t in T.T:
        z, index = np.unique(t, return_inverse=True)
        p = np.bincount(index, weights=w/w.sum())
        lines.append((np.r_[-np.inf, z, np.inf], 2*np.r_[0, p.cumsum()]-1,
                      p@z-2*np.r_[0, (p*z).cumsum()]))
    def face(price):
        return np.clip(np.array([[z[np.sum(s<r-1e-11)], z[np.sum(s<=r+1e-11)]]
                                for r, (z, s, _) in zip(price, lines)]).T, h.lo,
                                    h.hi)
    x = np.clip(mu, *face(np.zeros(n)))
    if not _feasible(x, h, 1e-10):
        idx = np.repeat(np.arange(n), [len(s) for _, s, _ in lines])
        a = np.concatenate([s for _, s, _ in lines])
        d = np.concatenate([v for _, _, v in lines])
        rows = np.arange(len(idx))
        C = sparse.csr_matrix((np.r_[a, -np.ones_like(a)], (np.tile(rows, 2),
            np.r_[idx, n+idx])),
                              shape=(len(a), 2*n))
        fit = linprog(np.r_[np.zeros(n), np.ones(n)], C, -d, np.hstack((h.C,
            h.C*0)), h.b,
                      np.column_stack((np.r_[h.lo, np.zeros(n)], np.r_[h.hi,
                          np.full(n, np.inf)])),
                      options=dict(primal_feasibility_tolerance=1e-10,
                          dual_feasibility_tolerance=1e-10))
        _check(fit.success, fit.message)
        x = fit.x[:n]
        lo, hi = face(h.C.T@fit.eqlin.marginals)
        if np.any(hi>lo):
            x = _project_face(x, mu, lo, hi, h.C)
        _check(abs(risk(x)/(100*w.sum())-fit.fun)<=1e-8*max(1, fit.fun),
            "WAPE gap")
    return x, np.array([risk(x), risk(mu)])


def igras_bayes(b_row, b_col, ival, *, a_row=None, a_col=None, history=None,
                se_row=None, se_col=None, sub=None, b_sub=None, se_sub=None,
                bounds=None, zero_diagonal=False, prior=None, source=None,
                report_id=None, reliability=None, level=.95, order=None,
                keep=False, scalable=False, reduced=None):
    """Estimate a balanced table by minimizing posterior expected WAPE.

    Parameters
    ----------
    b_row, b_col
        Current row and column totals. A zero standard error makes a total
        exact. Use se_row and se_col for uncertain totals.
    ival
        Latest table. Supply its totals in a_row and a_col if it has missing
        cells and the current totals are uncertain.
    sub, b_sub, se_sub
        One mask per row, reading the cells across rows. Give the reported
        sums and their standard errors.
    source, report_id
        Source and report labels. Repeating the same report from one source
        adds no information.
    prior, reliability
        Use table_prior for a normal model or scenario_prior for a finite set
        of tables. Use source_prior to specify source reliability.
    scalable
        Use the joint approximation for a large normal model. Omit directions
        and order and leave keep off.
    reduced
        Block dimensions for completion and GRAS. These do not split the
        posterior calculation.

    Returns
    -------
    Result object
        x is the estimate. mean, sd, lower and upper describe the posterior of
        each cell. expected_wape gives the risks of x and mean, in percent.
        See BAYES.md for the assumptions and limits.

    Examples
    --------
    >>> from igras import igras_bayes, table_prior, source_prior
    >>> s = [100, 100]
    >>> f = igras_bayes(s, s, [[60, 40], [40, 60]],
    ...     prior=table_prior(sd=4, p_change=0),
    ...     reliability=source_prior(p_bad=0),
    ...     sub=[[1, 0, 0, 0]], b_sub=[70], se_sub=2)
    >>> print(round(f.x[0, 0], 6))
    65.0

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
    """
    p = table_prior() if prior is None else prior
    _check(isinstance(scalable, bool), "Invalid scalable option")
    if scalable:
        _check(not hasattr(p, "tables") and p.directions is None
            and order is None and not keep,
    "scalable requires cell SDs, no integration order and keep=False")
    _check(0<_prob(level)<1 and isinstance(keep, bool), "Invalid level or keep")
    x0 = np.asarray(ival, dtype=float)
    _check(x0.ndim==2 and x0.size and not np.isinf(x0).any(), "Invalid table")
    nr, nc = x0.shape
    if scalable or reduced is not None:
        rows = nr+nc+(0 if b_sub is None else np.size(b_sub))
        _check(rows*max(rows, x0.size)<=32000000, "Scalable design too large")
    o = _observations(x0.shape, (b_row, b_col, b_sub), (se_row, se_col, se_sub),
                      sub, source, report_id, reliability or source_prior())
    exact = o.s==0
    fixed = exact[:nr+nc].all()
    _check((a_row is None)==(a_col is None), "Supply both older totals")
    r, c = o.b[:nr], o.b[nr:nr+nc]
    if not fixed:
        _check(a_row is not None or not np.isnan(x0).any(),
               "Supply older totals for an incomplete table and noisy margins")
        r, c = (x0.sum(1), x0.sum(0)) if a_row is None else (a_row, a_col)
    reduction = None
    if reduced is None:
        seed = igras(r, c, x0, a_row=a_row, a_col=a_col, history=history,
            se_row=0, zero_diagonal=zero_diagonal)
        center = seed.gras.x if fixed else seed.x_seed
        phi = seed.reconcile.phi
    else:
        _check(zero_diagonal is False or zero_diagonal=="exact",
            "Invalid zero_diagonal")
        phi = None
        if history is not None:
            _check(a_row is not None or not np.isnan(x0).any(),
                "Reduced history needs older totals")
            ar, ac = (x0.sum(1), x0.sum(0)) if a_row is None else (a_row, a_col)
            past = igras(ar, ac, x0, a_row=a_row, a_col=a_col, history=history,
                se_row=0, zero_diagonal=zero_diagonal)
            x0, phi = past.x_seed, past.reconcile.phi
        seed = tile_fit(x0, r, c, a_row, a_col, reduced, zero_diagonal=="exact",
            fixed)
        center, reduction = seed.x, seed.reduction
    u = np.max(abs(center))
    _check(np.isfinite(u) and u>0, "Invalid gross")
    lo, hi = _cell_limits(center, *_limits(bounds, x0.shape, zero_diagonal))
    h = Record(C=o.A[exact], b=o.b[exact]/u, lo=lo.ravel()/u, hi=hi.ravel()/u)
    for b in o.blocks:
        a = np.column_stack((o.b[b.ix]/u, o.A[b.ix]))/(o.s[b.ix, None]/u)
        z = linalg.solve_triangular(b.U, a, lower=True)
        b.y, b.A = z[:, 0], z[:, 1:]
    def cell(x, scalar=True):
        a = _num(x)
        if scalar and a.ndim==0:
            return np.full(x0.size, float(a))
        _check(a.shape==x0.shape, "Wrong prior matrix shape")
        return a.ravel()
    line = None
    if hasattr(p, "tables"):
        _check(order is None, "Order only for continuous prior")
        post = _discrete(p, cell, u, h, o)
    else:
        m = cell(center if p.mean is None else p.mean, False)
        infl = cell(p.inflation)
        _check(np.all(infl>=1), "Invalid inflation")
        D = sd = None
        if p.directions is not None:
            D = np.column_stack([cell(v, False) for v in p.directions])/u
            _check(D.any(axis=0).all(), "Zero prior direction")
        else:
            sd = (cell(p.sd) if p.sd is not None else
                  np.sqrt(phi)*np.sqrt(abs(m)) if phi is not None
                      and phi>0 else abs(m)*.1)/u
            _check(np.all(sd>=0), "Negative prior SD")
        args = p, m/u, D, sd, cell(p.shift)/u, infl, h, o.blocks, order
        if scalable:
            space = free_cells(h)
            if len(space.i)-len(space.E)<=1:
                h.space = space
                scalable = False
        if scalable:
            post, line = large_table(p.p, m/u, sd, cell(p.shift)/u, infl, h,
                o.blocks, o.A, level, space,
                                    np.flatnonzero(~exact))
        else:
            post = _normal(*args, not keep)
        if not scalable and post.lines:
            line = _one(post.lines, h, o.A, level)
            if line is None and post.T is None:
                post = _normal(*args, False)
    w = post.w
    if line is not None:
        x, risk, stats, sums, constant = line
        if not scalable:
            post.diagnostics.update(approximate=not constant,
                integration="truncated mixture")
    else:
        stats = _stats(post.T, w, level)
        x, risk = _decide(post.T, w, stats[:, 0], h)
        sums = _stats(post.T@o.A.T, w, level)
    _check(_feasible(x, h, 1e-8) and np.isfinite(risk).all() and
           risk[0]<=risk[1]+1e-7*max(1, risk[1]), "Invalid WAPE decision")
    sums[exact] = h.b[:, None]*[1, 0, 1, 1]
    sources = []
    for b, bad in zip(o.blocks, post.bad.T):
        prob = w@post.c
        both = w@(post.c*bad)
        ordinary = w@((~post.c)*(1.-bad))
        sources.append([b.n, b.p@[1-post.prior, post.prior], w@bad, ordinary,
                        w@((~post.c)*bad), w@(post.c*(1.-bad)), both])
    copies = np.count_nonzero(o.copies!=np.arange(len(o.b)))
    post.diagnostics.update(copies=copies, max_exact_error=u*max(abs(h.C@x-h.b),
        default=0))
    return Record(x=(x*u).reshape(x0.shape), mean=(stats[:,
        0]*u).reshape(x0.shape),
        sd=(stats[:, 1]*u).reshape(x0.shape), lower=(stats[:,
            2]*u).reshape(x0.shape),
        upper=(stats[:, 3]*u).reshape(x0.shape), level=level,
            x_seed=seed.x_seed, prediction=center,
        expected_wape=risk, p_change=w@post.c, prior_change=post.prior,
        sources=np.asarray(sources).reshape(-1, 7),
            source_keys=[b.key for b in o.blocks],
        totals=np.column_stack((o.A@x, sums))*u, labels=o.labels, source=o.g,
            counted_as=o.copies,
        scenarios=post.scenarios, diagnostics=post.diagnostics,
            reduction=reduction,
        support=Record(tables=post.T*u, probability=w, changed=post.c,
            p_bad=post.bad) if keep else None)
