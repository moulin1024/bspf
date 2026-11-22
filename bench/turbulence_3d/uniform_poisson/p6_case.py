"""One resolution of the degree-six matched pressure campaign."""
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
from pilot import HERE, Field, UniformAxis, assembly_rule, audit
from sweep import axis_for, galerkin, piece
from sweep_fc import basis, solve as solve_fc
from sweep_native import solve as solve_native


class Reconstruction:
    def __init__(self, evaluate):
        self.values = evaluate

    def evaluate(self, z, order):
        assert order == 0
        return [self.values(z)]


def run(method, index, scratch):
    e = 3 + (39*index + 15)//30
    n = 6*e + 1
    out = HERE / 'results' / 'matched_p6' / method
    out.mkdir(parents=True, exist_ok=True)
    native = method in ('MFEM', 'nekRS')
    for field in ('wave', 'gaussian'):
        path = out / f'{n}-{field}.json'
        if path.exists() and (not native or json.loads(path.read_text()).get('centered_before_audit')):
            continue
        os.environ['PRESSURE_MMS'] = field
        if native:
            with tempfile.TemporaryDirectory(dir=scratch) as tmp:
                u, info = solve_native(method,n,e,Path(tmp),p=6)
            from gauge import center
            u, offset = center(u,dict(method=method,n=n,e=e,p=6))
            info.update(centered_before_audit=True, preaudit_gauge_shift=offset)
            axis = Reconstruction(lambda z: piece(e,6,z))
        elif method == 'FC-Gram':
            u, info = solve_fc(n,d=6)
            axis = Reconstruction(lambda z: basis(n,z,d=6))
        elif method == 'BSPF':
            axis = UniformAxis(n,'refined12pt')
            if np.max(abs(axis.evaluate(axis.x,0)[0]-np.eye(n))) > 5e-7:
                raise ValueError('Cardinality')
            u, info = galerkin('uniform',n,0,0,axis=axis,rule=assembly_rule(n,'refined12pt',4))
        else:
            assert method == 'Chebyshev'
            axis = axis_for(method,n)
            u, info = galerkin(method,n,0,0,axis=axis)
        panels = e
        orders = [max(8,math.ceil(target/e)) for target in (288,384)]
        exact = Field(name=field+'_mms')
        checks = [audit(u,axis,exact,k,panels) for k in orders]
        shift = checks[-1][1]/checks[-1][0]
        errors = [float(np.sqrt((s[3]-2*shift*s[4]+shift**2*s[0])/s[5])) for s in checks]
        result = dict(method=method,n=n,field=field,degree=6 if native else None,
                      elements=e if native else None,panels=panels,orders=orders,
                      relative_l2=errors[-1],audit_errors=errors,gauge_shift=shift,**info)
        text = json.dumps(result,allow_nan=False)
        path.with_suffix('.tmp').write_text(text+'\n')
        path.with_suffix('.tmp').replace(path)
        print(method,n,field,errors,flush=True)


if __name__ == '__main__':
    run(sys.argv[1],int(sys.argv[2]),sys.argv[3])
