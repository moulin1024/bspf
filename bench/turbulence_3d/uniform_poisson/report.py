"""Compare the uniform pilot with the earlier curved-domain pressure sweep."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt

here=Path(__file__).resolve().parent
sizes=(17,33,65,129,161,177,257)
rows=[]
fig,axes=plt.subplots(1,2,figsize=(10,4.4),layout='constrained',sharey=True)
for field,ax in zip(('wave','gaussian'),axes):
    for preset,label in [('default','Uniform BSPF, default'),('jets6','Fixed spans, order 6'),
                         ('jets8','Fixed spans, order 8'),('refined','Refined spans, order 6'),
                         ('refined8','Refined spans, order 8')]:
        group=[]
        for n in sizes:
            path=here/'results'/preset/f'{n}-{field}-qplus0.json'
            rejected=path.parent/f'{n}-cardinality.json'
            if not path.exists() and rejected.exists():
                status=json.loads(rejected.read_text())['status']
                group.append(float('nan'))
                rows.append(dict(field=field,method=label,n=n,relative_l2=None,status=status))
            else:
                v=json.loads(path.read_text())
                group.append(v['relative_l2'])
                rows.append(dict(field=field,method=label,n=n,relative_l2=v['relative_l2'],status='solved'))
        ax.loglog(sizes,group,'o-',ms=4,label=label)
    path=here.parent/'vortex_pressure'/(field+'_mms')/'convergence.csv'
    with path.open() as f:prior=list(csv.DictReader(f))
    for method,label in [('BSPF','Symmetric-QR BSPF'),('Chebyshev','Chebyshev–Galerkin')]:
        group=[row for row in prior if row['method']==method and int(row['n']) in sizes]
        for row in group:rows.append(dict(field=field,method=label,n=int(row['n']),relative_l2=float(row['relative_l2']),status='solved'))
        ax.loglog([int(r['n']) for r in group],[float(r['relative_l2']) for r in group],'s--',ms=3,label=label)
    ax.axhline(1e-8,color='gray',lw=.8,ls=':')
    ax.set(title='Oblique plane wave' if field=='wave' else '400 signed Gaussians',xlabel='Solution nodes per axis')
    ax.set_xticks([17,33,65,129,257],labels=['17','33','65','129','257'])
    ax.tick_params(axis='x',which='minor',labelbottom=False)
    ax.grid(alpha=.22)
axes[0].set_ylabel('Relative physical pressure $L^2$ error')
axes[1].legend(fontsize=8)
fig.savefig(here/'convergence.pdf')
with (here/'comparison.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
