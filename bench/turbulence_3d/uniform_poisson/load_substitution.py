"""Isolate volume and Neumann load errors with one fixed BSPF stiffness matrix."""
import sys
import cupy as cp
import numpy as np

import five_gpu
from pilot import BOX, Field, UniformAxis, gauss
from poisson_moments import run


def reference_loads(n,order):
    axis=UniformAxis(n,'refined8',(12,12,1e-12,0,4))
    panels=max(9,(n-1)//8)
    breaks=[0.]
    for j in range(panels):
        parts=4 if j<2 or j>=panels-2 else 1
        breaks.extend((j+np.arange(1,parts+1)/parts)/panels)
    g,w=gauss(order)
    h=np.diff(breaks)
    z=(np.asarray(breaks[:-1])[:,None]+h[:,None]*g).ravel()
    basis=cp.asarray(axis.evaluate(z,0)[0])
    w=cp.asarray((h[:,None]*w).ravel())
    z=cp.asarray(z)
    field=Field(name='gaussian_mms')
    volume=cp.zeros((n,n,n))
    for start in range(0,len(z),4):
        sl=slice(start,start+4)
        ref=cp.stack(cp.meshgrid(z[sl],z,z,indexing='ij'),axis=-1)
        X,_,det=BOX.map(ref,cp)
        values=field.values(X)[1]*det*w[sl,None,None]*w[None,:,None]*w[None,None,:]
        section=basis.T@values@basis
        volume+=(basis[sl].T@section.reshape(-1,n*n)).reshape(n,n,n)
    face=cp.zeros_like(volume)
    for j in range(3):
        for side,index in ((-1,0),(1,-1)):
            lines=[z,z,z]
            lines[j]=cp.asarray([float(side==1)])
            X,J,det=BOX.map(cp.stack(cp.meshgrid(*lines,indexing='ij'),axis=-1),cp)
            area=side*cp.cross(J[...,:,(j+1)%3],J[...,:,(j+2)%3])
            flux=(field.values(X)[2]*area).sum(axis=-1).squeeze(axis=j)
            sl=[slice(None)]*3
            sl[j]=index
            face[tuple(sl)]+=basis.T@(flux*w[:,None]*w[None,:])@basis
    return volume,face


def experiment(n):
    root=five_gpu.HERE/'results'/'load_substitution'
    def variants(field,volume,faces):
        yield 'native',volume+faces
        for order in (16,22):
            v,f=reference_loads(n,order)
            for label,b in [('reference_volume',v+faces),('reference_faces',volume+f),('reference_both',v+f)]:
                yield f'{label}_q{order}',b
    coarse_pressures={}
    def record(method,size,field,u,info,**kw):
        # A diagnostic shares both stiffness and reference loads across cases.
        info.pop('setup_inclusive_wall_s')
        variant=info['load_variant']
        if variant.endswith('_q16'):
            coarse_pressures[variant[:-4]]=u
        elif variant.endswith('_q22'):
            other=coarse_pressures.pop(variant[:-4])
            change=float(np.linalg.norm(u-other)/np.linalg.norm(u))
            if not change<1e-10:
                raise ValueError(('Reference integration unresolved',variant,change))
            info['reference_refinement_relative_change']=change
        five_gpu.OUT=root/variant
        five_gpu.record(method,size,field,u,info,**kw)
    run(n,benchmark=record,load_variants=variants,fields=('gaussian',))


if __name__=='__main__':
    experiment(int(sys.argv[1]))
