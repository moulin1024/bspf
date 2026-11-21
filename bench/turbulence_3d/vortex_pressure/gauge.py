"""Physical pressure mean from tensor moments of the Q2 geometry determinant."""
import numpy as np
from scipy.interpolate import BarycentricInterpolator
from sweep import BOX,coords,gauss,piece,axis_for,transform


def interpolation(meta,z):
    method=meta['method']
    if method in ('BSPF','Chebyshev'):
        return axis_for(method,meta['n']).evaluate(z,0)[0]
    if method=='FC-Gram':
        from sweep_fc import basis
        return basis(meta['n'],z)
    return piece(meta['e'],meta['p'],z)


def center(u,meta):
    # det(J) of a tensor Q2 map is at most degree five per coordinate.
    z,_=gauss(6)
    det=BOX.map(coords(z,z,z,np))[2]
    if meta['method'] in ('Reference','MFEM','nekRS'):
        points,w=gauss(meta['p']+4,meta['e'])
    else:
        points,w=gauss(24,16)
    weights=BarycentricInterpolator(z,np.eye(6))(points).T@(w[:,None]*interpolation(meta,points))
    reduced=transform(u,weights,weights,weights,np)
    volume=np.einsum('kji,k,j,i',det,*([weights.sum(1)]*3))
    mean=float(np.sum(reduced*det)/volume)
    return u-mean,mean
