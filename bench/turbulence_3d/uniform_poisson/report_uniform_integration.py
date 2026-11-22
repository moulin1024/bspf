"""Collect the two-fit uniform integration comparison and matched reference errors."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

results=Path(__file__).resolve().parent/'results'
out=results/'uniform_integration'
fields=('wave','gaussian')
references={'compact':'refined8-8-8-1e-12-1e-6','local':'refined8-12-12-1e-12-0-4'}
sizes=(65,129,257)
rows=[]
fig,axes=plt.subplots(2,2,figsize=(9,7.3),sharex=True)
for i,(fit,ref) in enumerate(references.items()):
    for j,field in enumerate(fields):
        ax=axes[i,j]
        reference=[]
        for n in sizes:
            r=json.loads((results/ref/f'{n}-{field}-qplus4.json').read_text())
            reference.append(r.get('fine_audit_errors',r['audit_errors'])[-1])
        ax.loglog(sizes,reference,'k--',marker='o',ms=4,label='Gauss reference')
        for factor,color,marker in [(0,'#98498c','v'),(2,'#b64b10','s'),(4,'#138565','^'),(8,'#0068a0','o'),(3,'0.6','.')]:
            plotted=[]
            for n,base in zip(sizes,reference):
                r=json.loads((out/fit/str(n)/f'{factor}-{field}.json').read_text())
                err=r.get('relative_l2')
                ratio=err/base if err is not None else None
                rows.append(dict(fit=fit,field=field,n=n,rule='native' if not factor else 'endpoint-corrected',
                                 factor=factor or 1,q=r['q'],status=r['status'],gauss_reference=base,
                                 relative_l2=err,ratio_to_reference=ratio,coarse_audit=(r.get('audit_errors') or [None])[0],
                                 true_residual=r.get('residual'),min_mass_eigenvalue=r['min_mass_eigenvalue']))
                if err is not None:plotted.append((n,err))
            if plotted and factor!=3:
                x,y=zip(*plotted)
                ax.loglog(x,y,color=color,marker=marker,ms=4,label='Native, original nodes' if not factor else f'Uniform {factor}×')
        if i==0:ax.set_title(['Oblique plane wave','400-Gaussian mixture'][j])
        if i==1:ax.set_xlabel('Uniform pressure nodes per axis')
        if j==0:ax.set_ylabel(('Compact fit' if i==0 else 'Localized fit')+'\nRelative pressure error')
        ax.set_xticks(sizes,labels=sizes);ax.xaxis.set_minor_formatter(NullFormatter());ax.grid(alpha=.2)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
fig.subplots_adjust(left=.11,right=.98,top=.94,bottom=.17,wspace=.25,hspace=.15)
for ext in ('pdf','png'):fig.savefig(out/f'convergence.{ext}',dpi=180)
with (out/'comparison.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
