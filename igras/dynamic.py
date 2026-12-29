"""Dynamic finite forecasts and the preposterior value of a measurement."""
from types import SimpleNamespace
import numpy as np
from scipy.special import expit
from .bayes import igras_bayes, igras_reduced, _decide, _stats

__all__ = ["igras_dynamic", "igras_bayes", "igras_reduced"]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def num(x, n, repeat=False):
    a = np.asarray(x)
    check(a.dtype.kind in "iuf" and np.isfinite(a).all() and
          (a.size == n or (repeat and a.size == 1)), "Invalid number or length")
    return np.full(n, a.item(), float) if a.size == 1 else a.astype(
        float).ravel()


# The cells of a group share one random effect. Compute its variance
# separately from that of the individual changes.
def learn(H, groups, discount, sigma, tau, kappa, fallback):
    D = np.diff(H, axis=0)
    t, n = D.shape
    I = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    m = np.array([len(i) for i in I])
    w = discount ** np.arange(t-1, -1, -1)
    a = w.sum()
    d = (w @ D)/a if t else np.zeros(n)
    if sigma is None:
        den = 2*np.dot(w[1:], w.cumsum()[:-1])/a if t>1 else 0
        s = np.sqrt((w @ (D-d)**2).mean()/den) if t > 1 else 0
        sigma = s if s > 1e-10*fallback else fallback
    z = np.array([d[i].mean() for i in I])
    e = sigma**2/a if t else 0
    if tau is None:
        ss = sum(np.sum((d[i]-v)**2) for i, v in zip(I, z))
        tau = np.sqrt(max(0, ss/max(1, n-len(I))-e))
    r = e+tau**2
    if kappa is None:
        kappa = np.sqrt(max(0, (z*z-r/m).mean()))
    alpha = tau**2/r if t else 0
    beta = m*kappa**2/(r+m*kappa**2) if t else np.zeros(len(I))
    # Form the complements directly even when alpha or beta rounds to one.
    rest = e/r if t else 1.
    left = r/(r+m*kappa**2) if t else np.ones(len(I))
    v = sigma**2+rest*tau**2
    u = rest**2*left*kappa**2
    drift, sd = np.zeros(n), np.zeros(n)
    for j, i in enumerate(I):
        drift[i] = alpha*d[i]+rest*beta[j]*z[j]
        sd[i] = np.sqrt(v+u[j])

    def score(delta):
        R = delta-drift
        cost = np.zeros(len(R))
        for j, i in enumerate(I):
            X = R[:, i]
            avg = X.mean(1)
            cost += np.sum((X-avg[:, None])**2, axis=1)/v+m[j]*avg**2/(
                v+m[j]*u[j])
        return -cost/2
    return (drift, sd, np.array([sigma, tau, kappa, a, alpha]), score,
        D[-1] if t else np.zeros(n))


# All reports from a source have the same error state. Take their
# joint density before averaging over the two states.
def update(T, p, mask, b, se, ids, bad, scale, rho, lp, penalty):
    keys = list(dict.fromkeys(ids[se>0]))
    flag = np.zeros((len(T), len(keys)))
    count = []
    lost = np.zeros_like(lp)
    with np.errstate(divide="ignore"):
        for j, key in enumerate(keys):
            i = np.flatnonzero((se>0) & (ids==key))
            seen = set()
            keep = []
            for idx in i:
                token = (*mask[idx], b[idx], se[idx])
                if token not in seen:
                    keep.append(idx)
                    seen.add(token)
            m = len(keep)
            count.append(m)
            r = rho[j]
            check(abs(r)<1 and 1+(m-1)*r>0, "Invalid source correlation")
            res = (b[keep]-T@mask[keep].T)/se[keep]
            avg = res.mean(1)
            q = (((res-avg[:, None])**2).sum(1)/(1-r)+m*avg**2/(1+(m-1)*r))/2
            small = q if bad[j]==0 else q/scale[j]**2
            term = np.maximum(0, small-small[p>0].min())
            total = penalty+term
            check(np.isfinite(total).all(), "Source outside numerical range")
            lost += (np.maximum(penalty, term)-total)+np.minimum(penalty, term)
            penalty = total
            g = np.log1p(-bad[j])-(q-small)
            h = np.log(bad[j])-m*np.log(scale[j])
            peak = np.maximum(g, h)
            check(np.isfinite(peak).all(), "Source outside numerical range")
            flag[:, j] = expit(h-g)
            lp += (peak-peak[p>0].max())+np.log(np.exp(g-peak)+np.exp(h-peak))
    lp -= (penalty-penalty[p>0].min())+lost
    w = np.exp(lp-lp.max())
    w /= w.sum()
    return w, np.column_stack((keys, count, bad, w@flag))


def igras_dynamic(ival, b_row, b_col, *, history=None, groups=None,
                  discount=.9, innovation=None, individual=None, pooled=None,
                  robust=.05, reserve=0., tables=None, prob=None,
                  mutable=None, moves=None, sub=None, b_sub=None, se_sub=None,
                  source=None, p_bad=.02, bad_scale=10, rho=0, query=None,
                  resolution=0, mistake=0, cost=1, level=.95, reduced=None):
    """Estimate a table and rank possible additional measurements.

    Parameters
    ----------
    ival, b_row, b_col
        Latest complete table and exact current row and column totals.
    history, groups
        Give earlier complete tables from oldest to newest, one per row in row
        order. Group labels identify cells whose changes share a common
        component.
    tables, prob
        One balanced candidate per row in row order, with relative prior
        weights. Omit both for the historical forecasts.
    sub, b_sub, se_sub
        One mask per row, the reported subtotals and their standard errors.
        Use zero for an exact subtotal.
    query, cost
        One mask per proposed measurement and its cost. The calculation
        considers each measurement separately.

    Returns
    -------
    Result object
        x is the estimate and weights gives the candidate weights. The columns
        of acquisition are the number of outcomes, remaining risk, gain in
        percentage points of WAPE, gain per unit of cost and rank. See
        DYNAMIC.md for the model.

    Examples
    --------
    >>> from igras import igras_dynamic
    >>> s = [100, 100]
    >>> f = igras_dynamic([[60, 40], [40, 60]], s, s,
    ...     tables=[[60, 40, 40, 60], [70, 30, 30, 70]], prob=[.6, .4],
    ...     query=[[1, 0, 0, 0]])
    >>> print(round(f.acquisition[0, 2], 6))
    8.0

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
    shape = np.shape(ival)
    check(len(shape)==2 and min(shape)>0, "Invalid table")
    nr, nc = shape
    n = nr*nc
    raw = num(ival, n)
    unit = np.max(abs(raw))
    check(unit>0, "Zero baseline")
    v = raw/unit

    def rows(x):
        if x is None:
            return np.empty((0, n))
        a = np.asarray(x)
        if a.ndim==3 and a.shape[1:]==shape:
            a = a.reshape(-1, n)
        check(a.ndim==2 and a.shape[1]==n and len(a)>0 and a.dtype.kind in "iuf"
              and np.isfinite(a).all(), "Invalid matrix")
        return a.astype(float)

    def labels(x, k):
        a = num(x, k)
        check(np.all((a>=1)&(a==np.floor(a))), "Invalid group labels")
        return a

    def prior_sd(x, positive=False):
        if x is None:
            return None
        y = num(x, 1)[0]/unit
        check(y>0 if positive else y>=0, "Invalid prior scale")
        return y

    discount, robust, level = [num(x, 1)[0] for x in (discount, robust, level)]
    reserve = num(reserve, 1)[0]
    check(0<discount<=1 and 0<=robust<=1 and 0<=reserve<=1 and 0<level<1,
        "Invalid controls")
    r, c = num(b_row, nr), num(b_col, nc)
    H = np.vstack((rows(history)/unit, v))
    group = np.ones(n) if groups is None else labels(groups, n)
    change = np.zeros(n) if mutable is None else num(mutable, n)
    check(np.isin(change, [0, 1]).all(), "Invalid mutable mask")
    drift, sd, hyper, score, last = learn(H, group, discount,
        prior_sd(innovation, True),
                                       prior_sd(individual), prior_sd(pooled),
                                           .1*abs(v).mean())
    if tables is None:
        size = (33, 33) if reduced is None else reduced
        candidates = []
        for delta in (0, drift, last):
            seed = np.sign(v)*np.maximum(abs(v)*.05, np.sign(v)*(v+delta))
            y = igras_reduced(r, c, unit*seed.reshape(shape), size).x.ravel()
            if all(abs(row-y).max()>1e-10*unit for row in candidates):
                candidates.append(y)
        if moves is not None:
            M = np.asarray(moves)
            check(M.ndim==2 and M.shape[1]==5 and len(M)>0 and
                  M.dtype.kind in "iuf" and np.isfinite(M).all(),
                      "Invalid move")
            for row in M:
                u, z, q = row[:2], row[2:4], float(row[4])
                check(np.all(row[:4]==np.floor(row[:4])) and min(row[:4])>=1 and
                      max(u)<=nr and max(z)<=nc and u[0]!=u[1] and z[0]!=z[1]
                          and q!=0,
                      "Invalid move")
                y = candidates[0].copy().reshape(shape)
                ix = np.ix_(u.astype(int)-1, z.astype(int)-1)
                block = y[ix]+[[q, -q], [-q, q]]
                block[abs(block)<1e-13*abs(q)] = 0
                y[ix] = block
                candidates.append(y.ravel())
        T = np.stack(candidates)
    else:
        check(reduced is None and moves is None,
            "Moves and reduced require automatic tables")
        T = rows(tables)
    k = len(T)
    S = rows(sub)
    j = len(S)
    check(k*n<=3000000 and (nr+nc+j)*n<=32000000, "Design too large")
    check(np.all(abs(T).sum(1)>0), "Zero candidate")
    check(np.all((np.sign(T)==np.sign(v))|(change==1)),
        "Undeclared structural change")
    check(np.isin(S, [0, 1]).all() and np.all(S.sum(1)>0),
        "Invalid report mask")
    b = num(b_sub, j) if j or b_sub is not None else np.empty(0)
    se = np.zeros(j) if se_sub is None else num(se_sub, j, True)
    check(np.all(se>=0), "Invalid report error")
    ids = np.arange(1, j+1) if source is None else labels(source, j)
    l = len(np.unique(ids[se>0]))
    bad, scale, rho = (num(x, l, True) for x in (p_bad, bad_scale, rho))
    check(np.all((bad>=0)&(bad<=1)&(scale>=1)), "Invalid reliability")
    Y = T/unit
    C = np.vstack((np.kron(np.eye(nr), np.ones((1, nc))), np.tile(np.eye(nc),
        nr)))
    check(np.max(abs(Y@C.T-np.r_[r, c]/unit))<=1e-10, "Inconsistent margins")
    C = np.vstack((C, S[se==0]))
    target = np.r_[r, c, b[se==0]]/unit
    ok = np.max(abs(Y@C.T-target), axis=1)<=1e-10
    p = np.ones(k) if prob is None else num(prob, k)
    check(np.all(p>=0) and np.any(ok & (p>0)), "No feasible prior")
    # Keep support and log weights separate from displayed probabilities.
    live = ok & (p>0)
    def standardize(x):
        z = x-x[live].max()
        return z-np.log(np.exp(z[live]).sum())
    with np.errstate(divide="ignore"):
        lp = standardize(np.log(p*ok))
    p = np.exp(lp)
    s = score((T-raw)/unit) if len(H)>1 else np.zeros(k)
    check(np.isfinite(s).all(), "History outside numerical range")
    penalty = np.maximum(0, s[live].max()-s)
    model_log = standardize(lp-penalty)
    model = np.exp(model_log)
    if robust==0 and reserve==0:
        prior = model
    else:
        with np.errstate(divide="ignore"):
            mix = np.logaddexp(np.log1p(-robust)+model_log, np.log(robust)+lp)
            lp[live] = np.logaddexp(np.log1p(-reserve)+mix[live],
                np.log(reserve)-np.log(live.sum()))
        prior = np.exp(lp)
        penalty.fill(0)
    w, sources = update(T, live, S, b, se, ids, bad, scale, rho, lp, penalty)
    h = SimpleNamespace(C=C, b=target, lo=np.where((change==0)&(v>=0), 0.,
        -np.inf),
                        hi=np.where((change==0)&(v<=0), 0., np.inf))

    def solve(q):
        return _decide(Y, q, q@Y, h)
    x, risk = solve(w)
    mu, dev, lo, hi = _stats(Y, w, level).T
    f = SimpleNamespace(x=(unit*x).reshape(shape), mean=(unit*mu).reshape(
        shape),
        sd=(unit*dev).reshape(shape), lower=(unit*lo).reshape(shape),
            upper=(unit*hi).reshape(shape),
        expected_wape=risk, drift=(unit*drift).reshape(shape),
            forecast_sd=(unit*sd).reshape(shape),
        hyper=hyper*[unit, unit, unit, 1, 1], candidates=T,
            weights=np.column_stack((p, model, prior, w)),
        sources=sources, opened=(w@((v==0)&(T!=0))).reshape(shape),
        closed=(w@((v!=0)&(T==0))).reshape(shape),
        flipped=(w@(np.sign(v)*np.sign(T)<0)).reshape(shape))
    # For each possible reading, choose the table again. Weight the
    # resulting losses by the probabilities of the readings.
    Q = rows(query)
    m = len(Q)
    if m:
        check(np.isin(Q, [0, 1]).all() and np.all(Q.sum(1)>0),
            "Invalid query mask")
        width = num(resolution, m, True)/unit
        err, price = num(mistake, m, True), num(cost, m, True)
        check(np.all((width>=0)&(err>=0)&(err<=1)&(price>0)),
            "Invalid query controls")
        result = []
        for i, y in enumerate(Q@Y.T):
            if width[i]>0:
                y = np.floor(y/width[i]+.5+1e-12)
            bins, g, loss = np.zeros(k), 0, 0.
            for j in np.argsort(y):
                if w[j]>0:
                    if not g or y[j]>anchor+1e-10:
                        g, anchor = g+1, y[j]
                    bins[j] = g
            for j in range(1, g+1):
                q = w*((1-err[i])*(bins==j)+err[i]/g)
                loss += q.sum()*solve(q/q.sum())[1][0]
            gain = max(0., risk[0]-loss)
            check(loss<=risk[0]+1e-8, "Negative information value")
            result.append([g, loss, gain, gain/price[i]])
        merit = np.array(result)[:, 3]
        f.acquisition = np.column_stack((result, 1+(merit>merit[:,
            None]+1e-10).sum(1)))
    return f
