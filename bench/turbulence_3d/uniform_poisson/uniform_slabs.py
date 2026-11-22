"""Apply the same tensor weak form in z slabs for large uniform integration grids."""
import cupy as cp
import numpy as np
from scipy.linalg import eigh

from mixed import Field
from sweep import BOX, cg, coords, field_name, transform


# Cofactor columns of the CurvedBox Jacobian give det(J) J^-1 J^-T.
flux_kernel=cp.ElementwiseKernel(
    'float64 x,float64 y,float64 z,float64 w,float64 ux,float64 uy,float64 uz,'
    'float64 ax,float64 ay,float64 az',
    'float64 fx,float64 fy,float64 fz', '''
    double X=1-2*x,Y=1-2*y,Z=1-2*z;
    double px=4*x*(1-x),py=4*y*(1-y),pz=4*z*(1-z);
    double a=1-2*ax*py*pz,b=4*ax*X*Y*pz,c=4*ax*X*Z*py;
    double d=4*ay*Y*X*pz,e=1-2*ay*px*pz,f=4*ay*Y*Z*px;
    double g=4*az*Z*X*py,h=4*az*Z*Y*px,zz=1-2*az*px*py;
    double r0=e*zz-f*h,r1=c*h-b*zz,r2=b*f-c*e;
    double s0=f*g-d*zz,s1=a*zz-c*g,s2=c*d-a*f;
    double t0=d*h-e*g,t1=b*g-a*h,t2=a*e-b*d;
    double v0=r0*ux+s0*uy+t0*uz,v1=r1*ux+s1*uy+t1*uz,v2=r2*ux+s2*uy+t2*uz;
    double scale=w/(a*r0+b*s0+c*t0);
    fx=scale*(r0*v0+r1*v1+r2*v2);
    fy=scale*(s0*v0+s1*v1+s2*v2);
    fz=scale*(t0*v0+t1*v1+t2*v2);
''','uniform_poisson_metric_flux')


def solve(axis,rule):
    z,w=rule
    bc,dc=axis.evaluate(z,1)
    lam,V=eigh(dc.T@(w[:,None]*dc),bc.T@(w[:,None]*bc))
    den=lam[:,None,None]+lam[None,:,None]+lam[None,None,:]
    den[0,0,0]=np.inf
    invden=cp.asarray(1/den)
    V=cp.asarray(V)
    z,w,B,D=map(cp.asarray,(z,w,bc,dc))
    n,q=axis.n,len(z)
    exact=Field(name=field_name())
    load=cp.zeros((n,n,n))
    moments=cp.zeros_like(load)
    wxy=w[:,None]*w[None,:]

    def project(v,bx,by,bz):
        xy=(by.T@v)@bx
        return (bz.T@xy.reshape(len(bz),-1)).reshape((n,)*3)

    for j in range(0,q,2):
        sl=slice(j,j+2)
        xyz,_,det=BOX.map(coords(z,z,z[sl],cp),cp)
        measure=det*(w[sl,None,None]*wxy)
        load+=project(measure*exact.values(xyz)[1],B,B,B[sl])
        moments+=project(measure,B,B,B[sl])
    for direction in range(3):
        for side in (0,1):
            axes=[z,z,z];axes[direction]=cp.asarray([float(side)])
            xyz,J,det=BOX.map(coords(*axes,cp),cp)
            area=(2*side-1)*det[...,None]*cp.linalg.inv(J)[...,direction,:]
            face=(exact.values(xyz)[2]*area).sum(axis=-1).squeeze(axis=2-direction)
            sl=[slice(None)]*3;sl[2-direction]=0 if side==0 else -1
            load[tuple(sl)]+=B.T@(wxy*face)@B
    volume=moments.sum()
    correction=load.sum()/volume
    load-=correction*moments
    amps=tuple(float(v) for v in BOX.amplitudes)
    slab=max(2,min(32,50_000_000//(q*q)))

    def op(u):
        result=cp.zeros_like(u)
        for j in range(0,q,slab):
            sl=slice(j,j+slab)
            bz,dz=B[sl],D[sl]
            uz=(bz@u.reshape(n,-1)).reshape(-1,n,n)
            duz=(dz@u.reshape(n,-1)).reshape(-1,n,n)
            val=uz@B.T
            fx,fy,fz=flux_kernel(z[None,None,:],z[None,:,None],z[sl,None,None],
                                 w[sl,None,None]*wxy,B@(uz@D.T),D@val,B@(duz@B.T),*amps)
            result+=project(fx,D,B,bz)+project(fy,B,D,bz)+project(fz,B,B,dz)
        return result

    def pre(r):
        return transform(transform(r,V.T,V.T,V.T,cp)*invden,V,V,V,cp)
    u,it,res=cg(op,pre,load,cp)
    u-=(moments*u).sum()/volume
    return cp.asnumpy(u),dict(iterations=it,residual=res,compatibility_source_correction=float(correction),
                              solve_coordinates='nodal slab')
