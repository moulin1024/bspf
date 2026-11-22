"""Compare the degree sweeps using original-grid RMS pressure errors."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt

out=Path(__file__).resolve().parent/'results'/'span_moments'
rows=[]
for path in sorted(out.rglob('*.json')):
    r=json.loads(path.read_text())
    rows.append(dict(configuration=str(path.parent.relative_to(out)),**r))
columns=list(dict.fromkeys(k for r in rows for k in r))
with (out/'comparison.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=columns)
    w.writeheader()
    w.writerows(rows)
fig,axes=plt.subplots(1,2,figsize=(9,4.7))
for ax,field,title in zip(axes,('wave','gaussian'),('Oblique plane wave','400-Gaussian mixture')):
    for degree,color,marker in [(9,'#0072b2','o'),(11,'#00875d','s'),(13,'#8a5494','^'),(15,'#bc501a','D')]:
        data=sorted((r['n'],r['nodal_relative_rms']) for r in rows
                    if r['field']==field and r['configuration']==f'load_spline_{degree}')
        assert [n for n,_ in data]==[65,129,177,257]
        ax.loglog(*zip(*data),marker=marker,color=color,label=f'Degree {degree}',ms=4)
    direct=sorted((r['n'],r['nodal_relative_rms']) for r in rows if r['field']==field
                  and r['configuration']=='direct_modal/load_spline_9')
    if direct:
        ax.loglog(*zip(*direct),marker='x',ls='--',color='#333333',label='Degree 9, direct modal')
    ax.set(title=title,xlabel='Uniform nodes per axis')
    ax.set_xticks([65,129,177,257],labels=['65','129','177','257'])
    ax.minorticks_off()
    ax.grid(alpha=.2)
axes[0].set_ylabel('Relative RMS pressure error on original nodes')
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False,title='Source and flux B-spline degree')
fig.subplots_adjust(left=.10,right=.98,top=.92,bottom=.29,wspace=.26)
for suffix in ('png','pdf'):fig.savefig(out/f'convergence.{suffix}',dpi=180)
