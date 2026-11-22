"""Plot audited pressure errors and observed refinement rates."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('folder',type=Path)
folder=parser.parse_args().folder
data=json.loads((folder/'results.json').read_text())
fine=[r for r in data if r['q']==max(x['q'] for x in data)]
methods=['BSPF','Chebyshev','MFEM','nekRS','FC-Gram']
refs=sorted((r for r in fine if r['method']=='Reference'),key=lambda r:r['n'])
fig,ax=plt.subplots(figsize=(7,4.5),layout='constrained')
rows=[]
grids=sorted(r['n'] for r in fine if r['method']==methods[0])
if grids not in ([17,33,65,129], list(range(17,258,8))):raise ValueError(grids)
for name,marker in zip(methods,['o','+','s','^','D']):
    rr=sorted((r for r in fine if r['method']==name),key=lambda r:r['n'])
    ns=np.array([r['n'] for r in rr])
    if list(ns)!=grids:raise ValueError((name,ns))
    err=np.array([r['relative_l2'] for r in rr])
    rates=np.log(err[:-1]/err[1:])/np.log((ns[1:]-1)/(ns[:-1]-1))
    for r,rate in zip(rr,[None,*rates]):
        rows.append(dict(method=name,n=r['n'],relative_l2=r['relative_l2'],observed_rate=rate,
                         physical_mean=r['mean'],algebraic_residual=r['residual']))
    ax.loglog(ns,err,marker=marker,markersize=4,label=name)
if refs:ax.axhline(refs[-2]['relative_l2'],ls=':',color='gray',label='Last reference refinement')
field_title={'wave_mms':'Oblique plane wave','gaussian_mms':'400 signed Gaussians'}
if fine[0].get('field') in field_title:
    ax.set_title(field_title[fine[0]['field']])
ax.set(xlabel='Physical nodes per axis',ylabel='Relative physical $L^2$ pressure error')
ticks=[n for n in (17,33,65,129,257) if n in grids]
ax.set_xticks(ticks,labels=list(map(str,ticks)))
ax.tick_params(axis='x',which='minor',labelbottom=False)
ax.grid(alpha=.25);ax.legend(ncols=2);fig.savefig(folder/'convergence.pdf')
with (folder/'convergence.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
