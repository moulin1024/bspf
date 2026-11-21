"""Show the components and total exact pressure on a curved-box section."""
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from mms import CurvedBox
from poisson_features import PoissonFeatures
d=json.loads((here/'definition.json').read_text())
s=np.linspace(0,1,251);y,x=np.meshgrid(s,s,indexing='ij')
X=CurvedBox().map(np.stack((x,y,np.full_like(x,.5)),axis=-1))[0]
wave=np.sin(X@d['wavevector']+d['phase'])
features=PoissonFeatures.load(here.parents[1]/'evidence/gaussian_mixture_400_400components/modes.npz')
local=d['gaussian_multiplier']*features.evaluate(X)[0]
fig,axes=plt.subplots(1,3,figsize=(11,3.6),layout='constrained')
for ax,v,title in zip(axes,[wave,local,wave+local-d['pressure_mean_before_centering']],
                      ['Oblique plane wave','400 signed Gaussians','Exact mean-zero pressure']):
    im=ax.imshow(v,origin='lower',extent=(0,1,0,1),cmap='RdBu_r',vmin=-2.5,vmax=2.5)
    ax.set(title=title,xlabel='Reference x',ylabel='Reference y')
fig.colorbar(im,ax=axes,shrink=.75,label='Pressure')
fig.savefig(here/'field.pdf')

for case,values,title in [('wave_mms',wave,'Oblique plane wave'),
                          ('gaussian_mms',local,'400 signed Gaussians')]:
    folder=here.with_name(case)
    mean=json.loads((folder/'definition.json').read_text())['pressure_mean_before_centering']
    fig,ax=plt.subplots(figsize=(4.8,4),layout='constrained')
    im=ax.imshow(values-mean,origin='lower',extent=(0,1,0,1),cmap='RdBu_r',vmin=-2.5,vmax=2.5)
    ax.set(title=title,xlabel='Reference x',ylabel='Reference y')
    fig.colorbar(im,ax=ax,label='Mean-zero pressure')
    fig.savefig(folder/'field.pdf')
