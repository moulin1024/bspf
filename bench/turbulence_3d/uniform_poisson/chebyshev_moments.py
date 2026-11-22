"""Mixed-precision correction for the original curved Chebyshev–Galerkin system."""
from time import perf_counter
from types import SimpleNamespace

import cupy as cp
import numpy as np
from numpy.polynomial.chebyshev import chebvander
from scipy.linalg import eigh

from pilot import BOX, Field
from sweep import axis_for, cg, coords, gauss, transform
from poisson_moments import metric_terms, tensor, PAIRS
from fast_moments import make_refinement
from gpu_timing import warm_solve


def prepare(n):
    """Modal Chebyshev basis, moment tables, packed stiffness terms and quadrature metric."""
    z, w = gauss(max(90, int(np.ceil(1.5*n))))
    B, D = axis_for('Chebyshev', n).evaluate(z, 1)
    mass = B.T @ (w[:, None]*B)
    lam, V = eigh(D.T @ (w[:, None]*D), mass)
    V[:, 0] = 1/np.sqrt(mass.sum())
    lam[0] = 0
    denom = lam[:, None, None] + lam[None, :, None] + lam[None, None, :]
    denom[0, 0, 0] = np.inf
    inverse = cp.asarray(1/denom)
    poly = chebvander(2*z-1, 24)
    projection = cp.asarray(np.linalg.pinv(poly))
    V, B, D, z, w = map(cp.asarray, (V, B, D, z, w))
    bm, dm = B@V, D@V
    dm[:, 0] = 0
    basis = (bm, dm)
    polynomial_weights = cp.asarray(poly.T)*w
    tables = {(a,b): cp.asnumpy(basis[a].T @
              (polynomial_weights[:,:,None]*basis[b][None,:,:]))
              for a,b in ((0,0),(1,0),(1,1))}
    tables[0,1] = tables[1,0].transpose(0,2,1)
    q = len(z)
    metric = cp.empty((6,q,q,q))
    weights = cp.empty((q,q,q))
    for j in range(0,q,6):
        sl = slice(j,j+6)
        _, J, det = BOX.map(coords(z,z,z[sl],cp),cp)
        inv = cp.linalg.inv(J)
        weights[sl] = det*w[sl,None,None]*w[None,:,None]*w[None,None,:]
        for i,(a,b) in enumerate(PAIRS):
            metric[i,sl] = det*(inv[...,a,:]*inv[...,b,:]).sum(axis=-1)
    terms = []
    quadrature = w[:,None,None]*w[None,:,None]*w[None,None,:]
    for i,(a,b) in enumerate(PAIRS):
        coeff = tensor(metric[i], projection)
        # Tensor axes are z,y,x; the Jacobian component indices are x,y,z.
        terms.extend(metric_terms(cp.asnumpy(coeff),tables,(2-a,2-b)))
        metric[i] *= quadrature
    return SimpleNamespace(z=z, w=w, B=B, D=D, V=V, inverse=inverse, projection=projection,
                           tables=tables, terms=terms, metric=metric, weights=weights,
                           quadrature=quadrature, bm=bm, dm=dm)


def run(n, benchmark=None, *, field=None, timed=True):
    """Reuse operator setup across the paired MMS or return a single pressure."""
    if benchmark is None and field not in ('wave', 'gaussian'):
        raise ValueError('Select wave or gaussian for a single pressure')
    sync = cp.cuda.get_current_stream().synchronize
    sync()
    start = perf_counter()
    s = prepare(n)
    z, w, B, D, V, inverse = s.z, s.w, s.B, s.D, s.V, s.inverse
    metric, weights, terms, bm, dm = s.metric, s.weights, s.terms, s.bm, s.dm
    del s
    @cp.fuse()
    def flux(g1,g2,g3,x,y,z):
        return g1*x+g2*y+g3*z

    def stiffness(u, value, deriv):
        mats = ((deriv,value,value),(value,deriv,value),(value,value,deriv))
        grad = [transform(u,*m,cp) for m in mats]
        out = cp.zeros_like(u)
        for indices, m in zip(((0,1,2),(1,3,4),(2,4,5)), mats):
            f = flux(*(metric[i] for i in indices), *grad)
            out += transform(f, *(v.T for v in m), cp)
        return out

    modal_op = lambda u: stiffness(u,bm,dm)
    nodal_op = lambda u: stiffness(u,B,D)
    refine = make_refinement(terms,inverse,modal_op,2e-12,4)
    sync()
    setup = perf_counter()-start
    for field in (('wave','gaussian') if field is None else (field,)):
        sync()
        start = perf_counter()
        b, correction = Field(name=field+'_mms').weak_load(z,w,B)
        b -= b.mean()
        rhs = tensor(b,V.T)
        rhs[0,0,0] = 0.
        bn = float(cp.linalg.norm(b))

        def solve():
            result = refine(rhs)
            if result is None:
                raise ArithmeticError('Refinement stalled')
            return result

        def baseline():
            pre = lambda r: tensor(tensor(r,V.T)*inverse,V)
            u,it,_ = cg(nodal_op,pre,b,cp)
            return u,it

        def measure(solver):
            return warm_solve(solver) if timed else (solver(), [])

        fallback = False
        discarded = 0.
        try:
            (modal,it), samples = measure(solve)
            u = tensor(modal,V)
            residual = float(cp.linalg.norm(b-nodal_op(u)))/bn
            if not residual <= 8e-10:
                discarded = sum(samples)
                raise ArithmeticError('Full FP64 nodal residual failed')
        except ArithmeticError:
            fallback = True
            (u,it), samples = measure(baseline)
            residual = float(cp.linalg.norm(b-nodal_op(u)))/bn
        if not residual <= 8e-10:
            raise ValueError(('Chebyshev residual',field,n,residual))
        u -= (weights*tensor(u,B)).sum()/weights.sum()
        host = cp.asnumpy(u)
        sync()
        wall = setup+perf_counter()-start-sum(samples)-discarded
        info = dict(linear_samples_seconds=samples,
                  setup_inclusive_wall_s=wall,shared_setup_s=setup,residual=residual,
                  iterations=it,fp64_fallback=fallback,compatibility_source_correction=correction,
                  solver='FP64 PCG' if fallback else 'graded refinement')
        if benchmark is None:
            return host, info
        benchmark('Chebyshev',n,field,host,info)
