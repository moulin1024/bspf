import json
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import cupy as cp
import numpy as np
from numpy.polynomial.legendre import Legendre
from scipy.interpolate import BarycentricInterpolator
from sweep import field_name,ROOT,DATA,BOX,kernel_sampler,gll,gauss,piece,coords


def solve(method,n,e,folder):
    mixed=field_name()!='vortex_pressure'
    if mixed:
        from mixed import Field
        from scipy.spatial import cKDTree
        nodes=(np.arange(e)[:,None]+gll(8))/e
        nodes=np.r_[nodes[:,:-1].ravel(),1.]
        if method=='MFEM':z,w=gauss(11,e);B=piece(e,8,z)
        else:
            z=nodes;B=np.eye(n);local=1/(8*9*Legendre.basis(8)(2*gll(8)-1)**2*e)
            w=np.zeros(n)
            for j in range(e):w[8*j:8*j+9]+=local
        b,correction=Field(name=field_name()).weak_load(z,w,B)
        assembled=cp.asnumpy(b).ravel()
    else:sample=kernel_sampler(np.load(DATA)['eddies'])
    sys.path.insert(0,str(ROOT/'mfem_poisson'))
    import run as mf
    p=8
    if method=='MFEM':
        args=SimpleNamespace(binary=Path(os.environ['BSPF_TOOLCHAIN_ROOT'])/'build/mfem-poisson/mfem_poisson3d',
            device='ceed-cuda:/gpu/cuda/gen',repeats=1,preconditioner='lor-amg',refine_residual=True)
        mf.native(args,folder,e,p,11,'export')
        a=mf.read_bundle(folder/'coordinates.bin'); count=int(a['count'].item())
        points=np.column_stack([a[k].ravel()[:count] for k in ('x','y','z')])
        if mixed:
            tree=cKDTree(BOX.map(coords(nodes,nodes,nodes,np))[0].reshape(-1,3))
            nd=int(a['ndofs'].item())
            dist,idx=tree.query(np.column_stack([a[k].ravel()[:nd] for k in ('bx','by','bz')]))
            if max(dist)>1e-11 or len(np.unique(idx))!=n**3:raise ValueError('MFEM nodal ordering')
            a['pressure_neumann_load']=assembled[idx].reshape(-1,1)
        else:
            a['negative_acceleration']=np.empty((count,3))
            for j in range(0,count,65536):
                sl=slice(j,j+65536);a['negative_acceleration'][sl]=-cp.asnumpy(sample(points[sl])[:,4:7])
        a['boundary']=np.zeros_like(a['bx']);a['forcing']=np.zeros_like(a['x'])
        mf.write_bundle(folder/'samples.bin',a)
        del a,points
        mf.native(args,folder,e,p,11,'solve')
        out=mf.read_bundle(folder/'solution_local.bin')
        vals=out['coefficients'].reshape(-1,9,9,9);origins=out['origins']
        info=json.loads((folder/'timing.json').read_text());res=info['relative_residual']
    else:
        import importlib.util
        sys.path.insert(0,str(ROOT/'nekrs_poisson'))
        spec=importlib.util.spec_from_file_location('pressure_nekrs',ROOT/'nekrs_poisson/run.py')
        nek=importlib.util.module_from_spec(spec);spec.loader.exec_module(nek)
        for name in ('poisson.udf','poisson.par'):shutil.copyfile(ROOT/'nekrs_poisson'/name,folder/name)
        par=folder/'poisson.par';par.write_text(par.read_text().replace('zeroDirichlet','zeroNeumann'))
        os.environ['BSPF_VORTEX_NEUMANN']='1'
        nek.write_mesh(folder/'poisson.re2',e);nek.native(folder,True)
        xyz=np.fromfile(folder/'reference.bin').reshape(-1,9,9,9,3)
        local_nodes=gll(p);D=BarycentricInterpolator(local_nodes,np.eye(p+1)).derivative(local_nodes)
        w=1/(p*(p+1)*Legendre.basis(p)(2*local_nodes-1)**2)
        weight=w[:,None,None]*w[None,:,None]*w[None,None,:]/e**2
        b=np.zeros(xyz.shape[:-1])
        if mixed:
            near=np.searchsorted(nodes,xyz)
            hi=np.clip(near,0,n-1);lo=np.clip(near-1,0,n-1)
            ijk=np.where(abs(xyz-nodes[hi])<abs(xyz-nodes[lo]),hi,lo)
            if np.max(abs(nodes[ijk]-xyz))>1e-12:raise ValueError('nekRS nodal ordering')
            ix,iy,iz=np.moveaxis(ijk,-1,0);ids=ix+n*(iy+n*iz)
            mult=np.bincount(ids.ravel(),minlength=n**3)
            b=assembled[ids]/mult[ids]
        for j in range(0,0 if mixed else len(xyz),32):
            sl=slice(j,j+32)
            x,J,det=BOX.map(cp.asarray(xyz[sl]),cp)
            acc=sample(x)[...,4:7]
            flux=cp.asnumpy(-(cp.linalg.inv(J)@acc[...,None])[...,0]*det[...,None])*weight[...,None]
            for a in range(3):
                b[sl]+=np.moveaxis(np.moveaxis(flux[...,a],3-a,-1)@D,-1,3-a)
        if abs(b.sum())>1.e-12*np.abs(b).sum():raise ValueError('Incompatible assembled load')
        b.tofile(folder/'force.bin');np.zeros_like(b).tofile(folder/'exact.bin')
        nek.native(folder)
        vals=np.fromfile(folder/'solution.bin').reshape(-1,9,9,9);origins=xyz[:,0,0,0,:]
        res=json.loads((folder/'residual.json').read_text())['relative_residual']
    if not np.isfinite(res) or res>1.e-9:raise ValueError((method,res))
    u=np.empty((n,)*3);u.fill(np.nan)
    for origin,v in zip(origins,vals):
        ix,iy,iz=np.rint(e*origin).astype(int)*p
        u[iz:iz+p+1,iy:iy+p+1,ix:ix+p+1]=v
    if not np.isfinite(u).all():raise ValueError('Missing nodal values')
    info=dict(residual=res)
    if mixed:info["compatibility_source_correction"]=correction
    return u,info
