"""Neumann convergence campaign; p has zero physical volume mean."""
from functools import lru_cache
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.linalg import eigh
from scipy.interpolate import BarycentricInterpolator
from numpy.polynomial.legendre import leggauss, Legendre

from generate import BOX, ROOT, kernel_sampler
sys.path.insert(0,str(ROOT.parent/'curved_poisson/src'))
from optimized_bvp import HybridAxis
from chebyshev_poisson.axis import ChebyshevAxis

DATA=ROOT/'evidence/vortex_pressure_400/vortices.npz'


def field_name():
    return {'0':'vortex_pressure','1':'mixed_mms','wave':'wave_mms','gaussian':'gaussian_mms'}[
        os.getenv('PRESSURE_MMS','0')]


def gauss(q,e=1):
    z,w=leggauss(q)
    return ((np.arange(e)[:,None]+(z+1)/2)/e).ravel(),np.tile(w/(2*e),e)


def gll(p):
    return (np.r_[-1.,Legendre.basis(p).deriv().roots(),1.]+1)/2


def piece(e,p,z,derivative=False):
    nodes=gll(p)
    ip=BarycentricInterpolator(nodes,np.eye(p+1))
    cell=np.clip((z*e).astype(int),0,e-1)
    t=z*e-cell
    a=np.zeros((len(z),e*p+1))
    a[np.arange(len(z))[:,None],cell[:,None]*p+np.arange(p+1)]=ip.derivative(t)*e if derivative else ip(t)
    return a


@lru_cache(maxsize=2)
def axis_for(method,n):
    return HybridAxis((n-9)//2,degree=8,nodes='symmetric_qr') if method=='BSPF' else ChebyshevAxis(n)


def transform(u,bx,by,bz,xp):
    for a,m in zip((2,1,0),(bx,by,bz)):
        u=xp.moveaxis(xp.moveaxis(u,a,-1)@m.T,-1,a)
    return u


def coords(x,y,z,xp):
    zz,yy,xx=xp.meshgrid(z,y,x,indexing='ij')
    return xp.stack((xx,yy,zz),axis=-1)


def cg(op,pre,b,xp,eigen_coordinates=False):
    def project(v):
        if eigen_coordinates:v[0,0,0]=0.
        else:v-=v.mean()
        return v
    dot=lambda a,b:float(xp.vdot(a,b))
    b=project(b.copy())
    x=xp.zeros_like(b);r=b.copy();z=project(pre(r));p=z.copy();rz=dot(r,z);bn=dot(b,b)**.5
    for it in range(1,241):
        ap=op(p);alpha=rz/dot(p,ap);x+=alpha*p;r-=alpha*ap
        project(r)
        if dot(r,r)**.5 < 2e-11*bn:
            defect=b-op(x)
            true=dot(defect,defect)**.5/bn
            if true<8e-10:return x,it,true
            r=project(defect);z=project(pre(r));p=z.copy();rz=dot(r,z)
            continue
        z=project(pre(r));rz1=dot(r,z);p=z+(rz1/rz)*p;rz=rz1
    raise ValueError(('PCG failed',it,float(xp.linalg.norm(b-op(x)))/bn))


def galerkin(method,n,e,p,*,axis=None,rule=None,modal_retry=False,timed=False,accelerated=False):
    import cupy as cp
    if accelerated:
        if method!='Chebyshev' or axis is not None or rule is not None or field_name() not in ('wave_mms','gaussian_mms'):
            raise ValueError('Accelerated Chebyshev requires the native MMS basis and quadrature')
        path=str(ROOT/'uniform_poisson')
        if path not in sys.path:
            sys.path.insert(0,path)
        from chebyshev_moments import run
        return run(n,field=field_name().split('_')[0],timed=timed)
    if method=='Reference':
        z,w=gauss(p+4,e);B=piece(e,p,z);D=piece(e,p,z,True)
    else:
        z,w=gauss(max(90,int(np.ceil(n*1.5)))) if rule is None else rule
        B,D=(axis if axis is not None else axis_for(method,n)).evaluate(z,1)
    lam,V=eigh(D.T@(w[:,None]*D),B.T@(w[:,None]*B))
    denom=lam[:,None,None]+lam[None,:,None]+lam[None,None,:]
    denom[0,0,0]=np.inf
    invden=cp.asarray(1/denom);V=cp.asarray(V)
    B,D=cp.asarray(B),cp.asarray(D);q=len(z);z=cp.asarray(z);w=cp.asarray(w)
    G=cp.empty((6,q,q,q));wt=cp.empty((q,q,q))
    mixed=field_name()!='vortex_pressure'
    flux=None if mixed else cp.empty((3,q,q,q))
    sample=None if mixed else kernel_sampler(np.load(DATA)['eddies'])
    for start in range(0,q,4):
        sl=slice(start,start+4)
        ref=coords(z,z,z[sl],cp)
        X,J,det=BOX.map(ref,cp);inv=cp.linalg.inv(J);measure=det*w[sl,None,None]*w[None,:,None]*w[None,None,:]
        wt[sl]=measure
        met=(inv@inv.swapaxes(-1,-2))*measure[...,None,None]
        for idx,(a,b) in enumerate(((0,0),(0,1),(0,2),(1,1),(1,2),(2,2))):
            G[idx,sl]=met[...,a,b]
        if mixed:continue
        acc=sample(X)[...,4:7]
        flux[:,sl]=cp.moveaxis(-measure[...,None]*(inv@acc[...,None])[...,0],-1,0)
    mats=((D,B,B),(B,D,B),(B,B,D))
    T=lambda u,m:transform(u,*m,cp)
    def project(f):
        return sum(T(v,[t.T for t in m]) for v,m in zip(f,mats))
    if mixed:
        from mixed import Field
        b,correction=Field(name=field_name()).weak_load(z,w,B)
    else:b=project(flux)
    del flux
    @cp.fuse()
    def metric_row(a,b,c,x,y,z):
        return a*x+b*y+c*z
    def op(u):
        x,y,z=(T(u,m) for m in mats)
        # Project each flux as soon as it is available on large audit-quality grids.
        if q > 700:
            return project(metric_row(G[i],G[j],G[k],x,y,z)
                           for i,j,k in ((0,1,2),(1,3,4),(2,4,5)))
        return project((G[0]*x+G[1]*y+G[2]*z,G[1]*x+G[3]*y+G[4]*z,G[2]*x+G[4]*y+G[5]*z))
    def pre(r):return T(T(r,(V.T,)*3)*invden,(V,)*3)
    coordinates='nodal'
    try:
        if timed:
            from gpu_timing import warm_solve
            (u,it,res),samples=warm_solve(lambda: cg(op,pre,b,cp))
        else:u,it,res=cg(op,pre,b,cp)
    except ValueError:
        if not mixed or (method!='BSPF' and not modal_retry):raise
        # Solve the same Galerkin equations in the mass-orthonormal eigenbasis.
        # This avoids amplifying roundoff in the tensor product of nodal factors.
        bm=B@V;dm=D@V
        mats=((dm,bm,bm),(bm,dm,bm),(bm,bm,dm))
        rhs,correction=Field(name=field_name()).weak_load(z,w,bm,trace=V[[0,-1]])
        coeff,it,res=cg(op,lambda r:r*invden,rhs,cp,eigen_coordinates=True)
        u=T(coeff,(V,)*3)
        coordinates='mass-orthonormal eigenbasis'
        if modal_retry:
            mats=((D,B,B),(B,D,B),(B,B,D))
            res=float(cp.linalg.norm(b-op(u))/cp.linalg.norm(b))
            if res>=8e-10:
                raise ValueError(('PCG failed nodal residual check after modal solve',res))
    u-=(wt*T(u,(B,)*3)).sum()/wt.sum()
    info=dict(iterations=it,residual=res,solve_coordinates=coordinates)
    if timed:info["linear_samples_seconds"]=samples
    if mixed:info["compatibility_source_correction"]=correction
    return cp.asnumpy(u),info


def save(folder,u,meta):
    folder.mkdir(parents=True,exist_ok=True)
    from gauge import center
    u,offset=center(u,meta)
    meta.update(gauge='zero physical volume mean',gauge_rule='tensor moments, element-aligned for FEM',
                removed_mean=meta.get('removed_mean',0.)+offset)
    np.save(folder/'pressure.npy',u)
    (folder/'case.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(meta,flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('method');a.add_argument('out',type=Path)
    a.add_argument('--nodes',nargs='+',type=int,default=[17,33,65,129])
    a.add_argument('--degree',type=int,default=12);a.add_argument('--elements',nargs='+',type=int,default=[8,12,16])
    args=a.parse_args();method=args.method
    for size in (args.elements if method=='Reference' else args.nodes):
        p=args.degree if method=='Reference' else 8
        e=size if method=='Reference' else (size-1)//8
        n=e*p+1 if method=='Reference' else size
        folder=args.out.resolve()/method/str(n);folder.mkdir(parents=True,exist_ok=True)
        if method in ('BSPF','Chebyshev','Reference'):u,info=galerkin(method,n,e,p)
        elif method=='FC-Gram':
            from sweep_fc import solve
            u,info=solve(n)
        else:
            from sweep_native import solve
            u,info=solve(method,n,e,folder)
        save(folder,u,dict(method=method,n=n,e=e,p=p,field=field_name(),**info))
