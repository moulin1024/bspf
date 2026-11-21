"""Neumann convergence campaign; p has zero physical volume mean."""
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


def axis_for(method,n):
    return HybridAxis((n-9)//2,degree=8,nodes='symmetric_qr') if method=='BSPF' else ChebyshevAxis(n)


def transform(u,bx,by,bz,xp):
    for a,m in zip((2,1,0),(bx,by,bz)):
        u=xp.moveaxis(xp.moveaxis(u,a,-1)@m.T,-1,a)
    return u


def coords(x,y,z,xp):
    zz,yy,xx=xp.meshgrid(z,y,x,indexing='ij')
    return xp.stack((xx,yy,zz),axis=-1)


def cg(op,pre,b,xp):
    dot=lambda a,b:float(xp.vdot(a,b))
    b=b-b.mean()
    x=xp.zeros_like(b);r=b.copy();z=pre(r);p=z.copy();rz=dot(r,z);bn=dot(b,b)**.5
    for it in range(1,241):
        ap=op(p);alpha=rz/dot(p,ap);x+=alpha*p;r-=alpha*ap
        if dot(r,r)**.5 < 2e-11*bn:
            true=dot(b-op(x),b-op(x))**.5/bn
            if true<8e-10:return x,it,true
        z=pre(r);rz1=dot(r,z);p=z+(rz1/rz)*p;rz=rz1
    raise ValueError(('PCG failed',it,dot(r,r)**.5/bn))


def galerkin(method,n,e,p):
    import cupy as cp
    if method=='Reference':
        z,w=gauss(p+4,e);B=piece(e,p,z);D=piece(e,p,z,True)
    else:
        z,w=gauss(max(90,int(np.ceil(n*1.5))))
        B,D=axis_for(method,n).evaluate(z,1)
    lam,V=eigh(D.T@(w[:,None]*D),B.T@(w[:,None]*B))
    denom=lam[:,None,None]+lam[None,:,None]+lam[None,None,:]
    denom[0,0,0]=np.inf
    invden=cp.asarray(1/denom);V=cp.asarray(V)
    B,D=cp.asarray(B),cp.asarray(D);q=len(z);z=cp.asarray(z);w=cp.asarray(w)
    G=cp.empty((6,q,q,q)); flux=cp.empty((3,q,q,q));wt=cp.empty((q,q,q))
    mixed=field_name()!='vortex_pressure'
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
    def op(u):
        x,y,z=(T(u,m) for m in mats)
        return project((G[0]*x+G[1]*y+G[2]*z,G[1]*x+G[3]*y+G[4]*z,G[2]*x+G[4]*y+G[5]*z))
    def pre(r):return T(T(r,(V.T,)*3)*invden,(V,)*3)
    u,it,res=cg(op,pre,b,cp)
    u-=(wt*T(u,(B,)*3)).sum()/wt.sum()
    info=dict(iterations=it,residual=res)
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
