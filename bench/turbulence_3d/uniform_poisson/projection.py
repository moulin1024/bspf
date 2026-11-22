"""Project the exact Gaussian pressure independently of the Poisson operator."""
import json
import sys
from types import SimpleNamespace

from pilot import HERE, UniformAxis, assembly_rule, audit, Field, BOX, coords, cp, np
sys.path.insert(0,str(HERE.parent/'acoustics'))
from acoustic import line, Operator, tensor


def diagnose(n, preset):
    field=Field(name='gaussian_mms')
    axis=UniformAxis(n,preset)
    z,w=assembly_rule(n,preset,4)
    bases=line(axis,z,w)
    z,w=cp.asarray(z),cp.sqrt(cp.asarray(w))
    det=cp.empty((len(z),)*3)
    weighted=cp.empty_like(det)
    for j in range(0,len(z),4):
        sl=slice(j,j+4)
        x,_,det[sl]=BOX.map(coords(z,z,z[sl],cp),cp)
        weighted[sl]=field.values(x)[0]*det[sl]*w[sl,None,None]*w[None,:,None]*w[None,None,:]
    op=Operator(SimpleNamespace(det=det),[bases]*3)
    rhs=tensor(weighted,op.bt)
    del weighted
    coeff=op.invmass(rhs,tol=5e-14)
    residual=float(cp.linalg.norm(op.mass(coeff)-rhs)/cp.linalg.norm(rhs))
    u=tensor(coeff,(bases[2],)*3)
    errors=[]
    for k in (18,24):
        v,mu,_,err2,errmean,exact2=audit(u,axis,field,k)
        offset=mu/v
        errors.append(float(np.sqrt((err2-2*offset*errmean+v*offset**2)/exact2)))
    return dict(n=n,preset=preset,mass_relative_residual=residual,audit_errors=errors)


if __name__=='__main__':
    preset=sys.argv[1]
    data=[]
    for n in (177,257):
        data.append(diagnose(n,preset))
        print(data[-1],flush=True)
    (HERE/'results'/preset/'gaussian-projection.json').write_text(json.dumps(data,indent=2)+'\n')
