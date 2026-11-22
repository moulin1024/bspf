"""Accuracy on common uniform pressure nodes and warmed GPU linear-solve wall time."""
import json
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import cupy as cp
import numpy as np
from pilot import HERE, BOX, Field
from sweep import coords, transform, piece, axis_for, galerkin
from sweep_fc import solve as fc_solve
from sweep_native import solve as native_solve

OUT=HERE/'results'/'five_gpu_degree9'


def record(method,n,field,u,info,xyz_order=False):
    samples=info['linear_samples_seconds']
    if len(samples)!=3 or not all(np.isfinite(t) and t>0 for t in samples):
        raise ValueError(('timing',method,samples))
    z=np.linspace(0,1,n)
    if method=='MFEM':
        interp=cp.asarray(piece((n-1)//8,8,z))
    elif method=='Chebyshev':
        interp=cp.asarray(axis_for(method,n).evaluate(z,0)[0])
    else:interp=None
    # Remove a constant before interpolation to avoid loss of precision for native Neumann solutions.
    v=cp.asarray(u);v=v-v.mean()
    if xyz_order:v=v.transpose(2,1,0)
    if interp is not None:v=transform(v,interp,interp,interp,cp)
    z=cp.asarray(z)
    exact=cp.empty_like(v); w=cp.ones(n);w[[0,-1]]=.5
    volume=cp.zeros(()); pmean=cp.zeros(()); emean=cp.zeros(())
    mms=Field(name=field+'_mms')
    for i in range(0,n,8):
        sl=slice(i,i+8)
        X,_,det=BOX.map(coords(z,z,z[sl],cp),cp)
        exact[sl]=mms.values(X)[0]
        weights=det*w[sl,None,None]*w[None,:,None]*w[None,None,:]
        volume+=weights.sum();pmean+=(v[sl]*weights).sum();emean+=(exact[sl]*weights).sum()
    v-=pmean/volume;exact-=emean/volume
    err=float(cp.linalg.norm(v-exact)/cp.linalg.norm(exact))
    if not np.isfinite(err) or not np.isfinite(info['residual']) or info['residual']>2e-9:
        raise ValueError((method,n,field,err,info))
    result=dict(method=method,n=n,field=field,nodal_relative_rms=err,
                wall_median_s=float(np.median(samples)),gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
                **info)
    dest=OUT/method
    dest.mkdir(parents=True,exist_ok=True)
    path=dest/f'{n}-{field}.json'
    path.with_suffix('.tmp').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    path.with_suffix('.tmp').replace(path)
    print(method,n,field,err,result['wall_median_s'],flush=True)


def run(method,n,scratch):
    if method not in ('BSPF','Chebyshev','FC-Gram','MFEM'):
        raise ValueError(f'Unknown solver: {method}')
    if n<33 or (n-1)%8:
        raise ValueError('The fixed comparison requires N >= 33 and (N-1) divisible by eight')
    if method=='BSPF':
        from poisson_moments import run as moments
        moments(n,24,9,1,benchmark=record,accelerated=False)
        return
    for field in ('wave','gaussian'):
        path=OUT/method/f'{n}-{field}.json'
        if path.exists() and 'setup_inclusive_wall_s' in json.loads(path.read_text()):continue
        os.environ['PRESSURE_MMS']=field
        cp.cuda.get_current_stream().synchronize()
        start=perf_counter()
        if method=='MFEM':
            with tempfile.TemporaryDirectory(dir=scratch) as tmp:
                case=Path(tmp)/f'n{n}'
                case.mkdir()
                u,info=native_solve(method,n,(n-1)//8,case,p=8,repeats=3)
                stop=perf_counter()
        elif method=='FC-Gram':u,info=fc_solve(n,8,timed=True)
        else:u,info=galerkin('Chebyshev',n,0,0,timed=True)
        if method!='MFEM':
            cp.cuda.get_current_stream().synchronize()
            stop=perf_counter()
        info['setup_inclusive_wall_s']=stop-start-info.get('repeat_wall_s',sum(info['linear_samples_seconds']))
        record(method,n,field,u,info)


if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]),sys.argv[3])
