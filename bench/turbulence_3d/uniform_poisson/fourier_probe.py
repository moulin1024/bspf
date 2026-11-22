"""Validate and time the full structured refresh inside the existing graded solve."""
import sys
import numpy as np
import five_gpu
from poisson_moments import run
from fourier_metric import FourierExperiment

if __name__=='__main__':
    n=int(sys.argv[1])
    root=five_gpu.HERE/'results'/'fourier_metric'
    pressures={}
    for label,factory in [('dense',None),('structured',FourierExperiment())]:
        five_gpu.OUT=root/label
        def record(method,size,field,u,info,**kw):
            if factory:
                info.update(factory.stats)
                # Setup above includes independent operator checks and microbenchmarks.
                info.pop('setup_inclusive_wall_s')
                change=float(np.linalg.norm(u-pressures[field])/np.linalg.norm(pressures[field]))
                if info['fp64_fallback'] or not change<1e-10:
                    raise ValueError(('Structured solve rejected',change))
                info['relative_pressure_difference']=change
            else:
                pressures[field]=u
            five_gpu.record(method,size,field,u,info,**kw)
        run(n,benchmark=record,operator_factory=factory,fields=('gaussian',))
