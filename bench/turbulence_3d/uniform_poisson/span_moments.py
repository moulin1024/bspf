"""Integrals of native BSPF value/derivative products using only coefficients."""
import os
from math import factorial
from pathlib import Path
import subprocess

import numpy as np
from numpy.polynomial import legendre as leg
from scipy.interpolate import BSpline, make_interp_spline
from scipy.special import spherical_jn


def mul_coordinate(c):
    """Multiply a column of Legendre coefficients by the local coordinate."""
    ell=np.arange(len(c))[:,None]
    scaled=c/(2*ell+1)
    out=np.zeros_like(c)
    out[1:]+=(ell[:-1]+1)*scaled[:-1]
    out[:-1]+=ell[1:]*scaled[1:]
    return out


def polynomial_span(derivatives,half):
    degree=len(derivatives)-1
    c=np.zeros((degree+1,len(derivatives[0])))
    for row in derivatives:
        c=half*mul_coordinate(c)
        c[0]+=row
    return c


def native_parts(n):
    p=9
    binary=Path(os.environ['BSPF_TOOLCHAIN_ROOT'])/'build/uniform-poisson/axis'
    args=[binary,str(n),'0','-2','refined8','12','12','1e-12','0','4']
    data=np.frombuffer(subprocess.check_output(args),np.float64)
    nb=(len(data)-p-1)//(n+1)
    knots=data[:nb+p+1]
    fit=data[nb+p+1:].reshape(nb,n,order='F')
    x=np.linspace(0,1,n)
    spl=BSpline(knots,np.eye(nb),p)
    # Reconstruct mean plus BSPF applied to mean-free data.
    fit=fit-fit.mean(axis=1,keepdims=True)
    return x,spl,fit


def span_expansions(n, tail, extra_knots=()):
    x,spl,fit=native_parts(n)
    knots,p=spl.t,spl.k
    spectrum=np.fft.rfft(np.eye(n)-spl(x)@fit,axis=0)/n
    spectrum[1:]*=2
    if n%2==0: spectrum[-1]*=.5
    freq=2*np.pi*np.arange(len(spectrum))*(n-1)/n
    breaks=np.unique(np.r_[knots,extra_knots])
    # Merge ULP differences where two knot sequences describe the same breakpoint.
    breaks=breaks[np.r_[True,np.diff(breaks)>8*np.finfo(float).eps]]
    # Extract the polynomial in the interior of each span. At a merged knot
    # the two representations of its endpoint may differ by an ULP.
    centers=breaks[:-1]+np.diff(breaks)/2
    poly=np.stack([spl(centers,nu=k)/factorial(k) for k in range(p,-1,-1)])
    for span,(a,b) in enumerate(zip(breaks[:-1],breaks[1:])):
        half=(b-a)/2
        s=polynomial_span(poly[:,span,:],half)@fit
        ds=leg.legder(s,axis=0)/half
        length=int(np.ceil(freq[-1]*half))+tail
        ell=np.arange(length)
        kernel=((2*ell+1)*(1j**ell))[:,None]*spherical_jn(ell[:,None],half*freq)
        kernel*=np.exp(1j*freq*(a+half))
        values=(kernel@spectrum).real
        slopes=(kernel@(1j*freq[:,None]*spectrum)).real
        values[:p+1]+=s
        slopes[:p]+=ds
        values[0]-=(values[0].sum()-1)/n
        values[1:]-=values[1:].sum(axis=1,keepdims=True)/n
        slopes-=slopes.sum(axis=1,keepdims=True)/n
        yield a,b,values,slopes


def spline_load_matrix(n,degree,endpoint_points=None):
    x=np.linspace(0.,1.,n)
    bc = None
    if endpoint_points is not None:
        # Clamped endpoint jets derived from original forcing samples.
        m = endpoint_points
        if not (degree//2 < m <= n):
            raise ValueError("invalid endpoint stencil size")
        coords = np.linspace(-1., 1., m)
        fit = np.linalg.solve(leg.legvander(coords, m-1), np.eye(m))
        bc = ([], [])
        for order in range(1, 1+degree//2):
            deriv = leg.legder(fit, m=order, axis=0) * (2*(n-1)/(m-1))**order
            left, right = np.zeros(n), np.zeros(n)
            left[:m] = leg.legval(-1, deriv)
            right[-m:] = leg.legval(1, deriv)
            bc[0].append((order, left))
            bc[1].append((order, right))
    spline=make_interp_spline(x,np.eye(n),k=degree,bc_type=bc)
    matrix=np.zeros((n,n))
    for a,b,values,_ in span_expansions(n,32,spline.t):
        center=a+(b-a)/2
        source=polynomial_span([spline(center,nu=k)/factorial(k) for k in range(degree,-1,-1)],(b-a)/2)
        matrix+=(values[:degree+1].T*((b-a)/(2*np.arange(degree+1)+1)))@source
    return matrix


def cell_load_matrix(n,degree,endpoint_degree=9):
    """C0 polynomial spline load on every native cell, in a local cardinal basis."""
    x=np.linspace(0,1,n)
    matrix=np.zeros((n,n))
    for a,b,values,_ in span_expansions(n,32,x):
        center=(a+b)/2
        cell=min(n-2,int(center*(n-1)))
        # Allow shorter one-sided stencils at the physical boundary.
        p=min(n-1,degree,endpoint_degree+2*min(cell,n-2-cell))
        start=max(0,min(n-p-1,cell-(p-1)//2))
        indices=np.arange(start,start+p+1)
        # Product formula for each Lagrange cardinal, in local Legendre coefficients.
        source=np.zeros((p+1,p+1));source[0]=1
        for k in range(p):
            j=(np.arange(p+1)+k+1)%(p+1)
            den=x[indices]-x[indices[j]]
            source=((center-x[indices[j]])*source+(b-a)/2*mul_coordinate(source))/den
        matrix[:,indices]+=(values[:p+1].T*((b-a)/(2*np.arange(p+1)+1)))@source
    return matrix


def span_tables(n, metric_degree, tail=32, modal_basis=None):
    pairs=((0,0),(1,0),(1,1))
    gram={pair:np.zeros((metric_degree+1,n,n)) for pair in pairs}
    max_tail=0.
    for a,b,values,slopes in span_expansions(n,tail):
        width=b-a
        if modal_basis is not None:
            values=values@modal_basis
            slopes=slopes@modal_basis
            values[:,0]=0
            values[0,0]=modal_basis[0,0]
            slopes[:,0]=0
        max_tail=max(max_tail,float(np.max(abs(slopes[-2:]))))
        basis=[np.pad(v,((0,metric_degree+1),(0,0))) for v in (values,slopes)]
        # Orthogonality integrates each product exactly for the retained coefficients.
        norm=width/(2*np.arange(len(basis[0]))+1)
        weighted=[v.T*norm for v in basis]
        prev=[np.zeros_like(v) for v in basis]
        curr=basis
        for k in range(metric_degree+1):
            for l,r in pairs: gram[l,r][k]+=weighted[l]@curr[r]
            # T_k(2x-1) recurrence in the local Legendre representation.
            nxt=[(1 if k==0 else 2)*((a+b-1)*v+width*mul_coordinate(v))-u
                 for v,u in zip(curr,prev)]
            prev,curr=curr,nxt
    gram[0,1]=gram[1,0].transpose(0,2,1)
    return gram,max_tail


def gpu_modal_tables(n,degree,V):
    """Accumulate all metric-weighted modal Gram matrices on the GPU."""
    import cupy as cp
    device_basis=cp.asarray(V)
    sums={key:cp.zeros((degree+1,n,n)) for key in ((0,0),(1,0),(1,1))}
    tail=0.
    for a,b,values,slopes in span_expansions(n,32):
        width=b-a
        count=len(values)
        value=cp.asarray(values)@device_basis
        slope=cp.asarray(slopes)@device_basis
        value[:,0]=0.
        value[0,0]=V[0,0]
        slope[:,0]=0.
        tail=max(tail,float(cp.max(abs(slope[-2:]))))
        # Each column is one Legendre mode. Form the m multiplication maps
        # on this span once and use them for both values and gradients.
        current=np.eye(count+degree+1,count)
        previous=np.zeros_like(current)
        maps=np.empty((degree+1,count,count))
        for k in range(degree+1):
            maps[k]=current[:count]
            product=(a+b-1)*current+width*mul_coordinate(current)
            previous,current=current,(1 if k==0 else 2)*product-previous
        maps=cp.asarray(maps.reshape(-1,count))
        norm=cp.asarray(width/(2*np.arange(count)+1))
        weighted_value=value.T*norm
        weighted_slope=slope.T*norm
        projected=(maps@value).reshape(degree+1,count,n)
        sums[0,0]+=weighted_value@projected
        sums[1,0]+=weighted_slope@projected
        projected=(maps@slope).reshape(degree+1,count,n)
        sums[1,1]+=weighted_slope@projected
    gram={key:cp.asnumpy(table) for key,table in sums.items()}
    gram[0,1]=gram[1,0].transpose(0,2,1)
    return gram,tail
