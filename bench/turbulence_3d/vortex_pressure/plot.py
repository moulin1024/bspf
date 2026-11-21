"""Plot the pressure source and compare velocity increments on held-out points."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('folder',type=Path)
folder=parser.parse_args().folder
with h5py.File(folder/'pressure_load.h5') as data:
    z=data['reference_nodes'][:]
    idx=len(z)//2
    speed=np.linalg.norm(data['velocity'][idx],axis=-1)
    rhs=data['pressure_load'][idx]
stats=json.loads((folder/'checks.json').read_text())
fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
for ax,title,values,cmap in zip(axes,['Velocity magnitude','Pressure–Poisson load'],[speed,rhs],['viridis','RdBu_r']):
    vmax=np.max(np.abs(values))
    im=ax.imshow(values,origin='lower',extent=(0,1,0,1),cmap=cmap,vmin=0 if cmap=='viridis' else -vmax,vmax=vmax)
    ax.set(title=title,xlabel='Reference x',ylabel='Reference y')
    fig.colorbar(im,ax=ax,shrink=.72)
edges=np.array(stats['structure_function_bin_edges'])
r=np.sqrt(edges[:-1]*edges[1:])
for key,marker,label in [('validation_target','o','Plane-wave velocity'),('validation_achieved','s','Gaussian vortices')]:
    axes[2].loglog(r,stats[key][1:],marker=marker,label=label)
axes[2].set(title='Independent sample pairs',xlabel='Physical separation',ylabel='Velocity structure function')
axes[2].legend(frameon=False)
fig.suptitle(f'400 Gaussian vortices · curved-box section at reference z = {z[idx]:.2f}')
fig.savefig(folder/'pressure_load.pdf')
