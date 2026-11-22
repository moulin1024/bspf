"""Compare native interpolatory and endpoint-corrected uniform Poisson integration."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.linalg import eigvalsh

from pilot import HERE, Field, UniformAxis, audit, galerkin
sys.path.insert(0,str(HERE.parents[2]/'examples'/'pde'))
from uniform_quadrature import endpoint_weights

FITS={'compact': (8,8,'1e-12','1e-6'), 'local': (12,12,'1e-12',0,4)}
OUT=HERE/'results'/'uniform_integration'


def corrected(q,order=10):
    z=np.linspace(0,1,q)
    w=np.ones(q)
    edge=endpoint_weights(order).copy()
    edge[0]-=.5
    w[:len(edge)]+=edge
    w[-len(edge):]+=edge[::-1]
    return z,w/(q-1)


def native(axis):
    weights=subprocess.run([axis.bin,str(axis.n),'0','-1',axis.preset,*axis.fit],
                           stdout=subprocess.PIPE,check=True)
    w=np.frombuffer(weights.stdout,np.float64).copy()
    # Integrate mean plus reconstruction of the mean-free samples, as in UniformAxis.
    w+=(1-w.sum())/axis.n
    return axis.x,w


def run(n, fit, factor, order=10):
    dest=OUT/fit/str(n)
    if os.getenv('BSPF_UNIFORM_SLAB_CHECK'): dest=dest/'slab_check'
    if order!=10: dest=dest/f'order{order}'
    dest.mkdir(parents=True,exist_ok=True)
    axis=UniformAxis(n,'refined8',FITS[fit])
    rule=native(axis) if not factor else corrected(factor*(n-1)+1,order)
    z,w=rule
    b,d=axis.evaluate(z,1)
    mass=b.T@(w[:,None]*b)
    stiff=d.T@(w[:,None]*d)
    mass_ev=eigvalsh(mass)
    stiff_ev=eigvalsh(stiff)
    metrics=dict(fit=fit,n=n,factor=factor,endpoint_order=order if factor else None,q=len(z),min_weight=float(w.min()),negative_weights=int((w<0).sum()),
                 min_mass_eigenvalue=float(mass_ev[0]),min_stiffness_eigenvalue=float(stiff_ev[0]))
    assert abs(w.sum()-1)<1e-12
    for field in ('wave','gaussian'):
        path=dest/f'{factor}-{field}.json'
        if path.exists() and json.loads(path.read_text())['status']!='residual check failed':
            continue
        os.environ['PRESSURE_MMS']=field
        result=dict(**metrics,field=field)
        if mass_ev[0]<=0 or stiff_ev[0]<-1e-10*stiff_ev[-1]:
            result.update(status='indefinite',negative_mass_modes=int((mass_ev<0).sum()))
        else:
            try:
                if len(z)>800 or os.getenv('BSPF_UNIFORM_SLAB_CHECK'):
                    from uniform_slabs import solve
                    u,info=solve(axis,rule)
                else:
                    u,info=galerkin('uniform',n,0,0,axis=axis,rule=rule,modal_retry=True)
            except ValueError as err:
                if 'PCG failed' not in str(err):raise
                result.update(status='residual check failed',diagnostic=str(err))
            else:
                # Use independent integration counts, including grids nonnested with assembly.
                qs=[max(321,3*n+4),max(449,4*n+7)]
                sums=[audit(u,axis,Field(name=field+'_mms'),None,rule=corrected(q)) for q in qs]
                mean=sums[-1][1]/sums[-1][0]
                errors=[float(np.sqrt((s[3]-2*mean*s[4]+mean*mean*s[0])/s[5])) for s in sums]
                result.update(status='solved',audit_nodes=qs,audit_errors=errors,relative_l2=errors[-1],**info)
        print(result,flush=True)
        path.write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2],int(sys.argv[3]),int(sys.argv[4]) if len(sys.argv)>4 else 10)
