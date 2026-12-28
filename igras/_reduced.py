"""Coordinated reduced CLSP-PI and GRAS, retaining whole-table margins."""
from types import SimpleNamespace
import numpy as np


def _require(ok, msg):
    if not ok:
        raise ValueError(msg)


def _axis(n, cap, shifted):
    first = max(1, min(n, cap)//2) if shifted else cap
    return [slice(0, min(first, n))]+[slice(j, min(n, j+cap)) for j in range(first, n, cap)]


def _size(x):
    return np.max(np.abs(x))


def _sums(x, plan):
    r, c = np.zeros(x.shape[0]), np.zeros(x.shape[1])
    for i, j in plan:
        y = x[i,j]
        r[i] += y.sum(axis=1)
        c[j] += y.sum(axis=0)
    return r, c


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
        for i,j in plan:
            g[i,j] += (r[i]-a[i])[:,None]+(c[j]-b[j])
        if zero:
            np.fill_diagonal(g, 0)
        err = _size(g)/max(1., _size(x), _size(r), _size(c))
        if err <= 2e-14:
            break
        norm = np.sum(g*g)
        p = g+(norm/old)*p
        a,b = _sums(p, plan)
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


def _factor(p,n,b):
    _require(not np.any(((p==0)&(n==0)&(b!=0)) | ((p==0)&(n>0)&(b>=0)) |
                        ((n==0)&(p>0)&(b<=0))), "Reduced GRAS: incompatible signs")
    z = np.ones_like(b)
    root = np.abs(b)/2+np.sqrt((b/2)**2+p*n)
    i = (b>=0)&(p>0)
    z[i] = root[i]/p[i]
    i = b<0
    z[i] = n[i]/root[i]
    _require(np.all(np.isfinite(z)&(z>0)), "Reduced GRAS: invalid factor")
    return z


def _gras(x,r,c,plan):
    u = max(_size(x), _size(r), _size(c))
    _require(np.isfinite(u) and u>0, "Invalid reduced table")
    r, c, z = r/u, c/u, x/u
    def mass():
        return _sums(np.maximum(z,0),plan), _sums(np.maximum(-z,0),plan)
    for _ in range(1001):
        (pr,pc),(nr,nc) = mass()
        err = max(_size(pr-nr-r), _size(pc-nc-c))
        if err<=2e-14:
            break
        row = _factor(pr,nr,r)
        for i,j in plan:
            v = z[i,j]
            v[:] = np.maximum(v,0)*row[i,None]+np.minimum(v,0)/row[i,None]
        (_,pc),(_,nc) = mass()
        col = _factor(pc,nc,c)
        for i,j in plan:
            v = z[i,j]
            v[:] = np.maximum(v,0)*col[j]+np.minimum(v,0)/col[j]
    _require(err<=2e-14 and np.all(np.isfinite(z*u)&(np.sign(z*u)==np.sign(x))),
             "Reduced GRAS did not converge or lost a sign")
    return z*u,err


def tile_fit(v,r,c,ar,ac,size,zero,exact):
    size = np.asarray(size).ravel()
    _require(size.dtype.kind in "iuf" and size.size==2 and np.isfinite(size).all() and
             np.all((size>=3)&(size==np.floor(size))), "Reduced size needs two integers >= 3")
    v = np.array(v, dtype=float, copy=True)
    _require(v.ndim==2 and v.size and not np.isinf(v).any(), "Invalid table")
    nr,nc = v.shape
    def vector(v,n):
        a = np.asarray(v,dtype=float)
        _require(a.size==n and np.isfinite(a).all() and a.squeeze().ndim<=1,"Invalid margin")
        return a.ravel()
    r,c = vector(r,nr),vector(c,nc)
    _require((ar is None)==(ac is None),"Supply both older totals")
    if zero:
        _require(np.all(np.isnan(v.diagonal())|(v.diagonal()==0)), "Reduced diagonal must be zero")
        np.fill_diagonal(v,0)
    if ar is not None:
        ar,ac = vector(ar,nr),vector(ac,nc)
        if not np.isnan(v).any():
            _require(max(_size(v.sum(1)-ar),_size(v.sum(0)-ac))<=1e-6*max(1.,_size(ar),_size(ac)),
                     "Older totals differ from the table")
    else:
        ar,ac = r,c
    for a,b in [(ar,ac)]+([(r,c)] if exact else []):
        _require(abs(a.sum()-b.sum())<=1e-12*max(_size(a),_size(b)), "Reduced margins have different sums")
    def solve(offset):
        rows = _axis(nr,int(size[0])-1,offset)
        cols = _axis(nc,int(size[1])-1,offset)
        plan = [(i,j) for i in rows for j in cols]
        seed,loss = _fill(v,ar,ac,plan,zero)
        x,err = _gras(seed,r,c,plan) if exact else (seed,0.)
        return seed,x,[*size,len(rows),len(cols),loss,err]
    seed,x,info = solve(False)
    other,y,_ = solve(True)
    gap = [_size(a-b)/max(1e-300,_size(a),_size(b)) for a,b in ((seed,other),(x,y))]
    _require(max(gap)<=1e-9, "Reduced estimates depend on partition")
    return SimpleNamespace(x_seed=seed,x=x,reduction=np.array(info+gap))


def igras_reduced(b_row,b_col,ival,reduced,*,a_row=None,a_col=None,zero_diagonal=False):
    """Two-stage point fit. Block dimensions include the two margin strips."""
    _require(zero_diagonal is False or zero_diagonal=="exact","Invalid zero_diagonal")
    return tile_fit(ival,b_row,b_col,a_row,a_col,reduced,zero_diagonal=="exact",True)
