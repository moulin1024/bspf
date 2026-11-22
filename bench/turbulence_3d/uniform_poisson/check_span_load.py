"""Regression check for nearly coincident load and pressure knots."""
import os
from pathlib import Path
import subprocess

import numpy as np
from scipy.interpolate import make_interp_spline
from span_moments import spline_load_matrix

binary=Path(os.environ['BSPF_TOOLCHAIN_ROOT'])/'build/uniform-poisson/axis'
for n in (65,97,225):
    x=np.linspace(0,1,n)
    raw=subprocess.check_output([binary,str(n),'0','-1','refined8','12','12','1e-12','0','4'])
    pressure_moments=np.frombuffer(raw,np.float64)
    pressure_moments=pressure_moments+(1-pressure_moments.sum())/n
    load_moments=make_interp_spline(x,np.eye(n),k=9).integrate(0,1)
    cross=spline_load_matrix(n,9)
    np.testing.assert_allclose(cross.sum(axis=1),pressure_moments,rtol=0,atol=2e-12)
    np.testing.assert_allclose(cross.sum(axis=0),load_moments,rtol=0,atol=2e-12)
    print(n,'cross-mass marginal identities passed')
