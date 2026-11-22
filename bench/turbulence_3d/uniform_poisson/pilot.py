"""Original uniform cardinal BSPF reconstruction in the curved Neumann weak form."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import cupy as cp
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'vortex_pressure'))
from sweep import BOX, coords, gauss, galerkin, transform
from mixed import Field


class UniformAxis:
    def __init__(self,n,preset,fit=()):
        self.fit=tuple(map(str,fit))
        self.n=n
        self.preset=preset
        self.x=np.linspace(0.,1.,n)
        self.bin=Path(os.environ['BSPF_TOOLCHAIN_ROOT'])/'build/uniform-poisson/axis'
        self.constant_defects=[0.,0.]

    def evaluate(self,z,order=1):
        z=np.asarray(z,dtype=np.float64)
        run=subprocess.run([self.bin,str(self.n),str(len(z)),str(order),self.preset,*self.fit],
                           input=z.tobytes(),stdout=subprocess.PIPE,check=True)
        a=np.frombuffer(run.stdout,dtype=np.float64).reshape(order+1,len(z),self.n).copy()
        # Reconstruct the mean-free samples and add the constant analytically.
        # This enforces the exact Neumann nullspace even for regularized endpoint fits.
        for k,b in enumerate(a):
            defect=b.sum(1)-(1. if k==0 else 0.)
            self.constant_defects[k]=max(self.constant_defects[k],float(np.max(abs(defect))))
            b-=defect[:,None]/self.n
        return a


def assembly_rule(n,preset,extra):
    panels=min(n,24)-5 if preset=='default' else 18-9
    if preset in ('refined','refined8','refined12pt'):
        panels=max(9,(n-1)//8)
        return gauss(max(12,int(np.ceil(1.35*n/panels))+5)+extra,panels)
    return gauss(max(12,int(np.ceil(1.35*n/panels))+8)+extra,panels)


def audit(u,axis,field,order,panels=16,rule=None):
    z,w=gauss(order,panels) if rule is None else rule
    b=cp.asarray(axis.evaluate(z,0)[0])
    u=cp.asarray(u)
    values=transform(u,b,b,b,cp)
    z,w=cp.asarray(z),cp.asarray(w)
    sums=cp.zeros(6)
    for i in range(0,len(z),6):
        sl=slice(i,i+6)
        x,_,det=BOX.map(coords(z,z,z[sl],cp),cp)
        wt=det*w[sl,None,None]*w[None,:,None]*w[None,None,:]
        exact=field.values(x)[0];diff=values[sl]-exact
        sums+=cp.stack([wt.sum(),(wt*values[sl]).sum(),(wt*exact).sum(),
                        (wt*diff**2).sum(),(wt*diff).sum(),(wt*exact**2).sum()])
    return cp.asnumpy(sums)


def run(n,preset,extra,fit=(),fine_audit=False):
    label = preset if not fit else preset + "-" + "-".join(map(str,fit))
    axis=UniformAxis(n,preset,fit)
    card=float(np.max(abs(axis.evaluate(axis.x,0)[0]-np.eye(n))))
    if card>5e-7:
        # A non-cardinal axis cannot represent the prescribed nodal unknowns.
        folder=HERE/'results'/label
        folder.mkdir(parents=True,exist_ok=True)
        record=dict(method=preset,n=n,status='failed cardinality check',
                    cardinal_defect=card,cardinal_tolerance=5e-7)
        (folder/f'{n}-cardinality.json').write_text(json.dumps(record,indent=2)+'\n')
        print(record,flush=True)
        return
    rule=assembly_rule(n,preset,extra)
    if len(fit)==5:
        panels=max(9,(n-1)//8)
        parts=int(fit[4])
        zlist,wlist=[],[]
        for j in range(panels):
            count=parts if j<2 or j>=panels-2 else 1
            order=max(12,int(np.ceil(1.35*n/(panels*count)))+5)+extra
            z,w=gauss(order,count)
            zlist.append((j+z)/panels)
            wlist.append(w/panels)
        rule=np.concatenate(zlist),np.concatenate(wlist)
    for mode in ('wave','gaussian'):
        os.environ['PRESSURE_MMS']=mode
        u,info=galerkin('uniform',n,0,0,axis=axis,rule=rule)
        field=Field(name=mode+'_mms')
        checks=[audit(u,axis,field,k) for k in (18,24)]
        gauge=checks[-1][1]/checks[-1][0]
        errors=[float(np.sqrt((s[3]-2*gauge*s[4]+gauge**2*s[0])/s[5])) for s in checks]
        if not all(np.isfinite(errors)):raise ValueError(errors)
        result=dict(method=preset,fit=fit,n=n,field=mode,q=len(rule[0]),extra=extra,
                    spacing=1/(n-1),cardinal_defect=card,raw_constant_defects=axis.constant_defects,
                    mean_removed=gauge,audit_means=[s[1]/s[0]-gauge for s in checks],
                    relative_l2=errors[-1],audit_errors=errors,**info)
        if fine_audit:
            checks=[audit(u,axis,field,k,32) for k in (24,32)]
            shift=checks[-1][1]/checks[-1][0]
            result['fine_audit_errors']=[float(np.sqrt((s[3]-2*shift*s[4]+shift**2*s[0])/s[5])) for s in checks]
            result['fine_audit_nodes']=[768,1024]
        path=HERE/'results'/label/f'{n}-{mode}-qplus{extra}.json'
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(result,indent=2)+'\n')
        print(preset,n,mode,errors,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('n',type=int);p.add_argument('preset',choices=['default','jets6','refined','jets8','refined8','refined12pt'])
    p.add_argument('--extra',type=int,default=0)
    p.add_argument('--fit', nargs=4, metavar=('WINDOW','MODES','ALPHA','LAMBDA'))
    p.add_argument('--end-subspans',type=int,choices=range(1,9))
    p.add_argument('--fine-audit',action='store_true')
    a=p.parse_args()
    if a.fit and a.preset != 'refined8': p.error('--fit requires refined8')
    if a.end_subspans and not a.fit: p.error('--end-subspans requires --fit')
    run(a.n,a.preset,a.extra,(a.fit or [])+([str(a.end_subspans)] if a.end_subspans else []),a.fine_audit)
