"""Generate a curved-box pressure-Poisson load from a calibrated Gaussian-vortex snapshot."""
import argparse
import json
from pathlib import Path
import sys

import h5py
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mms import CurvedBox, PlaneWaveMMS

SEED = 400
DENSITY = 1.
BOX = CurvedBox()


def sample(points, eddies, gradient=True):
    """Physical velocity and optional gradient G[i,j] = d v_i / d X_j."""
    points = np.asarray(points)
    v = np.zeros_like(points, dtype=float)
    G = np.zeros(points.shape+(3,)) if gradient else None
    for cx,cy,cz,s,ex,ey,ez,amplitude in eddies:
        r = (points-[cx,cy,cz])/s
        envelope = amplitude*np.exp(-.5*np.sum(r*r, axis=-1))
        tangent = np.cross([ex,ey,ez], r)
        v += envelope[...,None]*tangent
        if gradient:
            skew = np.array([[0.,-ez,ey],[ez,0.,-ex],[-ey,ex,0.]])
            G += (envelope/s)[...,None,None]*(skew-tangent[...,None]*r[...,None,:])
    return v,G


def load(points, eddies, density=DENSITY):
    _,G = sample(points, eddies)
    return density*np.einsum('...ij,...ji->...',G,G)


def statistics(eddies, wave, seed):
    """Quadratic forms for velocity variance and five binned physical increments."""
    rng = np.random.default_rng(seed)
    n = 8192
    s = rng.random((n,3))
    direction = rng.normal(size=s.shape)
    direction /= np.linalg.norm(direction,axis=1)[:,None]
    other = s + direction*np.exp(rng.uniform(np.log(.01),np.log(.43),n))[:,None]
    keep = np.all((other>=0)&(other<=1),axis=1)
    x,_,jac = BOX.map(s)
    y = BOX.map(other[keep])[0]
    distance=np.linalg.norm(y-x[keep],axis=1)
    points=np.vstack((x,y))
    bands=np.stack([sample(points,eddies[eddies[:,3]==w],False)[0]
                    for w in np.unique(eddies[:,3])],axis=-1)
    reference=wave.evaluate(points,derivatives=False)['velocity'][...,None]
    bounds=[.012,.025,.05,.10,.20,.40]
    def grams(values):
        centered=values[:n]-np.average(values[:n],axis=0,weights=jac)
        increments=values[n:]-values[:n][keep]
        def gram(z,weights):
            return np.einsum('nci,ncj,n->ij',z,z,weights/weights.sum(),optimize=True)
        result=[gram(centered,jac)]
        for lo,hi in zip(bounds,bounds[1:]):
            sel=(distance>=lo)&(distance<hi)
            result.append(gram(increments[sel],jac[keep][sel]))
        return np.stack(result)
    return grams(bands),grams(reference)[:,0,0],bounds


def kernel_sampler(eddies):
    import cupy as cp
    kernel=cp.RawKernel((Path(__file__).with_name('sample.cu')).read_text(),'vortices',options=('--std=c++11',))
    rows=cp.asarray(eddies)
    def evaluate(points):
        shape=points.shape[:-1]
        xyz=cp.ascontiguousarray(cp.asarray(points,dtype=cp.float64)).reshape(-1,3)
        out=cp.empty((len(xyz),8),cp.float64)
        kernel(((len(xyz)+127)//128,),(128,),(xyz,rows,np.int32(len(xyz)),np.int32(len(rows)),out))
        return out.reshape(shape+(8,))
    return evaluate


def generate(out):
    import cupy as cp
    out.mkdir(parents=True,exist_ok=True)
    parent=ROOT/'evidence/gaussian_mixture_400_400components/modes.npz'
    with np.load(parent) as d:
        centers=d['gaussian_centers']; widths=d['gaussian_sigmas'][:,0]; amplitudes=d['gaussian_amplitudes']
    axes=np.random.default_rng(SEED+1).normal(size=centers.shape)
    axes/=np.linalg.norm(axes,axis=1)[:,None]
    eddies=np.column_stack((centers,widths,axes,amplitudes))
    wave=PlaneWaveMMS.load(ROOT/'evidence/nonperiodic_curved_gaussian/modes.npz')
    gram,target,bins=statistics(eddies,wave,93824)
    def predict(g,scales):return np.einsum('i,kij,j->k',scales,g,scales)
    fit=least_squares(lambda s:np.log(predict(gram,np.exp(s))/target),np.zeros(5),bounds=(-8,8))
    if not fit.success:raise RuntimeError(fit.message)
    scales=np.exp(fit.x)
    eddies[:,7]*=scales[np.unique(widths,return_inverse=True)[1]]
    val_g,val_target,_=statistics(eddies,wave,1591)
    val_prediction=predict(val_g,np.ones(5))
    np.savez(out/'vortices.npz',eddies=eddies,columns=['cx','cy','cz','width','ex','ey','ez','U'],
             density=DENSITY,geometry=BOX.amplitudes,axis_seed=SEED+1)
    evaluate=kernel_sampler(eddies)
    probes=np.vstack((centers,BOX.map(np.random.default_rng(492).random((200,3)))[0]))
    v,G=sample(probes,eddies)
    rhs=DENSITY*np.einsum('nij,nji->n',G,G)
    actual=cp.asnumpy(evaluate(probes))
    tensor=np.column_stack((v,rhs,np.einsum('nij,nj->ni',G,v),np.trace(G,axis1=1,axis2=2)))
    np.testing.assert_allclose(actual,tensor,atol=5e-9,rtol=2e-11)
    # Independent check: differentiate v_i v_j twice, using velocity only.
    def flux(a,i,j):
        v=sample(a,eddies,False)[0]
        return v[:,i]*v[:,j]
    steps=2e-5*np.eye(3)
    dd=np.zeros(len(probes));h=steps[0,0]
    for i,di in enumerate(steps):
        dd+=(flux(probes+di,i,i)-2*v[:,i]**2+flux(probes-di,i,i))/h**2
        for j in range(i):
            dj=steps[j]
            dd+=(flux(probes+di+dj,i,j)-flux(probes+di-dj,i,j)
                 -flux(probes-di+dj,i,j)+flux(probes-di-dj,i,j))/(2*h*h)
    fd_error=np.linalg.norm(DENSITY*dd-rhs)/np.linalg.norm(rhs)
    if fd_error>2e-5:raise ValueError(fd_error)

    def faces(z):
        a,b=np.meshgrid(z,z,indexing='ij')
        uv=np.stack((a,b),axis=-1)
        for axis in range(3):
            for side in range(2):
                x,area=BOX.face(axis,side,uv)
                vec=cp.asnumpy(evaluate(x))[...,4:7]
                measure=np.linalg.norm(area,axis=-1)
                yield axis,side,-DENSITY*np.sum(vec*area,axis=-1)/measure,measure
    def volume(z):
        for a in range(0,len(z),6):
            zz,yy,xx=cp.meshgrid(cp.asarray(z[a:a+6]),cp.asarray(z),cp.asarray(z),indexing='ij')
            x,_,det=BOX.map(cp.stack((xx,yy,zz),axis=-1),cp)
            yield a,cp.asnumpy(evaluate(x)),cp.asnumpy(det)

    n=129; z=np.linspace(0,1,n)
    with h5py.File(out/'pressure_load.h5','w') as file:
        file['reference_nodes']=z
        file.attrs['equation']='-Delta p = pressure_load; outward derivative p = neumann; volume mean(p) = 0'
        file.attrs['axis_order']='z,y,x; velocity components in physical x,y,z'
        file.attrs['density']=DENSITY
        vel=file.create_dataset('velocity',(n,n,n,3),dtype='f8',chunks=(3,n,n,3),compression='lzf')
        src=file.create_dataset('pressure_load',(n,n,n),dtype='f8',chunks=(3,n,n),compression='lzf')
        for a,vv,_ in volume(z):
            vel[a:a+len(vv)]=vv[...,:3]; src[a:a+len(vv)]=vv[...,3]
        for axis,side,g,_ in faces(z):
            face=file.create_dataset(f'neumann/axis{axis}_side{side}',data=g)
            face.attrs['reference_axes']=[(axis+1)%3,(axis+2)%3]

    audit=[]
    for order in (96,128,160):
        z,w=np.polynomial.legendre.leggauss(order); z=(z+1)/2; w=w/2
        integral=scale=0.
        for a,vv,det in volume(z):
            wt=det*w[a:a+len(vv),None,None]*w[None,:,None]*w[None,None,:]
            integral+=np.sum(wt*vv[...,3]); scale+=np.sum(wt*abs(vv[...,3]))
        flux_integral=sum(np.sum(w[:,None]*w[None,:]*area*g) for _,_,g,area in faces(z))
        audit.append(dict(order=order,volume=float(integral),outward_flux=float(flux_integral),
                          normalized_defect=float(abs(integral+flux_integral)/scale)))
    if audit[-1]['normalized_defect']>1e-7:raise ValueError(audit)
    meta=dict(eddy_count=len(eddies),widths=np.unique(widths).tolist(),amplitude_multipliers=scales.tolist(),
              density=DENSITY,structure_function_bin_edges=bins,stat_order='trace of velocity covariance, then five increment bins',
              calibration_seed=93824,validation_seed=1591,calibration_target=target.tolist(),
              calibration_achieved=predict(gram,scales).tolist(),validation_target=val_target.tolist(),
              validation_achieved=val_prediction.tolist(),validation_ratio=(val_prediction/val_target).tolist(),
              max_probe_divergence=float(abs(actual[:,7]).max()),finite_difference_relative_error=float(fd_error),
              compatibility=audit)
    (out/'checks.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps(meta,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'evidence/vortex_pressure_400')
    generate(parser.parse_args().out)
