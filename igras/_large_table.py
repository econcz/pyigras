"""Reduced Gaussian conditioning, expectation propagation and balanced WAPE."""
from types import SimpleNamespace as Record
import numpy as np
from scipy import linalg
from scipy.special import ndtr, softmax


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def density(t):
    return np.exp(-.5*t*t)/np.sqrt(2*np.pi)


def free_cells(h):
    fixed = h.lo == h.hi
    v = np.where(fixed, h.lo, 0.)
    while True:
        i = np.flatnonzero(~fixed)
        C, b = h.C[:, i], h.b-h.C@v
        d = np.linalg.norm(C, axis=1)
        use = d>0
        B = C[use]/d[use, None]
        if len(B):
            eig, V = linalg.eigh(B@B.T)
            k = eig>1e-12*eig[-1]
            U = V[:, k].T/np.sqrt(eig[k, None])
            E, y = U@B, U@(b[use]/d[use])
        else:
            E, y = B, np.empty(0)
        z = E.T@y
        check(np.all(abs(C@z-b)<=1e-9*np.maximum(1, abs(b))),
            "Inconsistent exact observations")
        pin = (E*E).sum(0)>=1-1e-12
        if not pin.any():
            return Record(i=i, v=v, E=E, y=y, lo=h.lo[i], hi=h.hi[i])
        v[i[pin]] = z[pin]
        fixed[i[pin]] = True
        check(np.all((v[fixed]>=h.lo[fixed]-1e-10)&(
            v[fixed]<=h.hi[fixed]+1e-10)),
              "An exact amount contradicts a bound")


def reduced_normal(m, sd, space):
    """Condition a diagonal prior on a point or line in the original cells."""
    i, E = space.i, space.E
    v = space.v.copy()
    if not len(i):
        return v, np.zeros((len(v), 0))
    check((sd[i]>0).all(), "Nonpositive prior SD")
    j = np.argmax(1-(E*E).sum(0))
    ray = -(E.T@E[:, j])
    ray[j] += 1
    ray /= np.linalg.norm(ray/sd[i])
    a = E.T@space.y
    v[i] = a+ray*((ray/sd[i])@((m[i]-a)/sd[i]))
    D = np.zeros((len(v), 1))
    D[i, 0] = ray
    return v, D


# Condition on the reported sums in the space of the reports.
# This avoids a full covariance matrix for all the cells.
def ep(m, sd, space, A, b, noise, totals):
    i = space.i
    u, d = m[i], sd[i]
    check((d>0).all(), "Nonpositive prior SD")
    lo, hi = (space.lo-u)/d, (space.hi-u)/d
    B, r = A*d, b-A@u
    tau, eta = np.zeros(len(i)), np.zeros(len(i))
    for iteration in range(1, 151):
        v = 1/(1+tau)
        a = v*eta
        D = B*np.sqrt(v)
        if len(B):
            K = D@D.T
            K[np.diag_indices_from(K)] += noise
            L = linalg.cholesky(K, lower=True)
            Z = linalg.solve_triangular(L, np.column_stack((r-B@a, D)),
                lower=True)
            z, U = Z[:, 0], Z[:, 1:]
            mu = a+np.sqrt(v)*(U.T@z)
            var = v*(1-(U*U).sum(0))
            logZ = -np.log(L.diagonal()).sum()-.5*(z@z)
        else:
            mu, var, logZ, U = a, v, 0., D
        den = 1-tau*var
        check(np.all((var>0)&(den>0)), "Singular Gaussian conditioning")
        t, s = (mu-eta*var)/den, np.sqrt(var/den)
        l, h = (lo-t)/s, (hi-t)/s
        # Subtract survival probabilities in the right tail.
        side = 1-2*(l>0)
        mass = side*(ndtr(side*h)-ndtr(-abs(l)))
        check((mass>1e-9).all(), "EP encountered severe truncation")
        f, g = density(l), density(h)
        delta = (f-g)/mass
        factor = 1+(np.where(np.isfinite(l), l, 0)*f-np.where(np.isfinite(h), h,
            0)*g)/mass-delta**2
        check((factor>1e-7).all(), "EP encountered a very narrow bound")
        if max(abs((t+s*delta-mu)/s).max(), abs(factor-den).max())<1e-13:
            break
        prec = np.maximum(0, 1/factor-1)/s**2
        tau += .65*(prec-tau)
        eta += .65*(prec*t+delta/(s*factor)-eta)
    else:
        raise ValueError("Bound approximation did not converge")
    c0 = np.log(mass)-.5*np.log(factor)+.5*((t/s)**2-(t/s+delta)**2/factor)
    logZ += np.sum(c0+.5*(np.log(v)+eta*a))
    if totals is None:
        return Record(logZ=logZ)
    x = space.v.copy()
    x[i] = u+d*mu
    X = totals[:, i]*(d*np.sqrt(v))
    P = X@U.T
    size = (X*X).sum(1)
    vv = size-(P*P).sum(1)
    k = vv<1e-7*size
    if k.any():
        # Sum squares when a report is nearly determined by the hard facts.
        z = linalg.solve_triangular(L.T, P[k].T)
        vv[k] = ((X[k]-P[k]@U)**2).sum(1)+noise@(z*z)
    return Record(logZ=logZ, iterations=iteration, x=x, sigma=d*np.sqrt(var),
        loc=u+d*t,
                  scale=d*s, l=l, mass=mass, sums=totals@x,
                      sumsd=np.sqrt(np.maximum(0, vv)))


def large_table(p, m, sd, shift, infl, h, blocks, A, level, space, soft):
    i, E = space.i, space.E
    # The likelihood still uses all reports, even for known sums.
    if len(soft):
        X = A[np.ix_(soft, i)]
        soft = soft[np.linalg.norm(X-X@E.T@E, axis=1)>1e-12*np.maximum(1,
            np.linalg.norm(X, axis=1))]
    varying = A[soft]
    B = np.vstack([E]+[b.A[:, i] for b in blocks])
    y = np.concatenate([space.y]+[b.y-b.A@space.v for b in blocks])
    sizes = np.array([b.n for b in blocks], int)
    scales = np.array([b.scale for b in blocks])
    states, logs, flags, change = [], [], [], []
    for reg, prior_prob in enumerate((1-p, p)):
        if not prior_prob:
            continue
        mean0, d = (m+shift, sd*infl) if reg else (m, sd)
        prob = np.array([b.p[reg] for b in blocks])
        j = np.flatnonzero((prob>0)&(prob<1))
        check(len(j)<=10, "Over ten uncertain sources")
        check((len(states)+2**len(j))*max(A.shape)<=3000000,
            "Too many cells times source patterns")
        prior = ep(mean0, d, space, E, space.y, np.zeros(len(E)),
            None if blocks else varying)
        for r in range(2**len(j)):
            bad = prob==1
            bad[j] = (r>>np.arange(len(j)))&1
            noise = np.r_[np.zeros(len(E)), np.repeat(np.where(bad, scales,
                1.)**2, sizes)]
            fit = ep(mean0, d, space, B, y, noise, varying) if blocks else prior
            logs.append(np.log(prior_prob)+np.log(np.where(bad, prob,
                1-prob)).sum()+
                        (fit.logZ-prior.logZ))
            states.append(fit)
            flags.append(bad)
            change.append(bool(reg))
    w = softmax(logs)
    check(np.isfinite(w).all(), "Invalid pattern weights")
    def stack(k):
        return np.column_stack([getattr(f, k) for f in states])
    X, sigma, loc, scale, l, mass = map(stack, ("x", "sigma", "loc", "scale",
        "l", "mass"))
    side = 1-2*(l>0)
    base = ndtr(-abs(l))
    mean = X@w
    weight = w/abs(X).sum(0)
    q = weight/weight.sum()
    def mixture(x):
        part = side*(ndtr(side*((x[:, None]-loc)/scale))-base)
        return np.clip(part/mass, 0, 1)
    def risk(x):
        dx = x[:, None]-loc
        loss = X[i]-x[:, None]+2*(dx*mixture(x)+scale*(density(
            dx/scale)-density(l))/mass)
        return 100*(loss@weight).sum()
    def quant(M, S, cdf):
        tail = (1-level)/2
        for prob in (tail, 1-tail):
            a, b = (M-14*S).min(1), (M+14*S).max(1)
            for _ in range(52):
                t = (a+b)/2
                left = cdf(t)@w<prob
                a, b = np.where(left, t, a), np.where(left, b, t)
            yield (a+b)/2
    stats = np.column_stack((mean, np.zeros_like(mean), mean, mean))
    stats[i, 1] = np.sqrt((sigma**2+(X[i]-mean[i, None])**2)@w)
    stats[i, 2], stats[i, 3] = quant(loc, scale, mixture)
    known = A@mean
    sums = np.column_stack((known, 0*known, known, known))
    if len(soft):
        M, S = stack("sums"), stack("sumsd")
        def total_cdf(t):
            return np.where(S>0, ndtr((t[:, None]-M)/np.where(S>0, S, 1)), t[:,
                None]>=M)
        ym = M@w
        sums[soft] = np.column_stack((ym, np.sqrt((S*S+(M-ym[:, None])**2)@w),
            *quant(M, S, total_cdf)))
    x = mean[i]
    initial = risk(x)
    for step in range(1, 71):
        grad = mixture(x)@q-.5
        w2 = 1/np.maximum((density((x[:, None]-loc)/scale)/scale/mass)@q, 1e-7)
        direction = -w2*grad
        if len(E):
            proj = E*np.sqrt(w2)
            direction -= w2*(E.T@linalg.solve(proj@proj.T, E@direction,
                assume_a="pos"))
        err = abs(direction/w2).max()
        if err<1e-13:
            break
        use = direction!=0
        limit = np.where(direction<0, space.lo, space.hi)
        alpha = min(1., .995*np.min((limit[use]-x[use])/direction[use]))
        slope = 200*(grad@direction)*weight.sum()
        old = risk(x)
        while alpha>1e-12 and risk(
            x+alpha*direction)>old+.01*alpha*slope+1e-13*max(1, old):
            alpha *= .5
        check(alpha>1e-12, "Unstable WAPE step")
        x = x+alpha*direction
    else:
        raise ValueError("WAPE approximation did not converge")
    action = mean.copy()
    action[i] = x
    diag = dict(approximate=True, integration="expectation propagation",
        dimensions=len(i)-len(E),
                patterns=len(w), iterations=max(f.iterations for f in states),
                    steps=step, projected_gradient=err)
    post = Record(w=w, c=np.array(change), bad=np.array(flags, dtype=float),
        prior=p,
                  scenarios=None, diagnostics=diag)
    return post, (action, np.array([risk(x), initial]), stats, sums, False)
