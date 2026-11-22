"""Compare accuracy per resolution and per measured wall second on one GPU."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np

out=Path(__file__).resolve().parent/'results'/'five_gpu_degree9'
styles={
    'BSPF':('BSPF · degree-9 load','#0072b2','o'),
    'MFEM':('MFEM · p = 8','#00865e','^'),
    'FC-Gram':('FC-Gram · d = 8','#cc5316','s'),
    'Chebyshev':('Global Chebyshev–Galerkin','#303030','D'),
}
fields={'wave':'Oblique plane wave','gaussian':'400-Gaussian mixture'}
sizes=list(range(33,258,8))
rows=[]
for method in styles:
    for field in fields:
        for n in sizes:
            r=json.loads((out/method/f'{n}-{field}.json').read_text())
            assert (r['method'],r['field'],r['n'])==(method,field,n)
            if method=='BSPF':
                assert (r['load_degree'],r['metric_degree'],r['direct_modal'],r['span_origin'])==(9,24,1,'midpoint')
            samples=r['linear_samples_seconds']
            assert len(samples)==3 and all(np.isfinite(samples)) and min(samples)>0
            assert np.isfinite(r['setup_inclusive_wall_s']) and r['setup_inclusive_wall_s']>0
            assert r['wall_median_s']==np.median(samples) and r['residual']<=2e-9
            assert np.isfinite(r['nodal_relative_rms']) and r['nodal_relative_rms']>0
            rows.append(dict(method=method,field=field,n=n,unknowns=n**3,
                             nodal_relative_rms=r['nodal_relative_rms'],wall_median_s=r['wall_median_s'],
                             setup_inclusive_wall_s=r['setup_inclusive_wall_s'],wall_1_s=samples[0],wall_2_s=samples[1],wall_3_s=samples[2],
                             residual=r['residual'],gpu=r['gpu'],preconditioner=r.get('preconditioner','')))
assert len({r['gpu'] for r in rows})==1
def write_csv(name,records):
    with (out/name).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=records[0]);writer.writeheader();writer.writerows(records)
write_csv('four_solver_gpu.csv',rows)
thresholds=[]
for metric,title in [('n','convergence'),('wall_median_s','accuracy_wall_time'),
                     ('setup_inclusive_wall_s','accuracy_setup_inclusive_time')]:
    fig,axes=plt.subplots(1,2,figsize=(10.1,5.3),sharey=True)
    for ax,(field,label) in zip(axes,fields.items()):
        for method,(legend,color,marker) in styles.items():
            data=[r for r in rows if r['method']==method and r['field']==field]
            x=[r[metric] for r in data];y=[r['nodal_relative_rms'] for r in data]
            if metric=='n':
                ax.loglog(x,y,color=color,marker=marker,ms=4,markevery=3,lw=1.5,label=legend,mfc='white')
            else:
                ax.loglog(x,y,color=color,marker=marker,ms=4,ls='none',alpha=.68,label=legend,mfc='none')
                # Connect the nondominated measured points. All cases remain visible.
                best=float('inf');points=[]
                for pt in sorted(zip(x,y)):
                    if pt[1]<best:
                        points.append(pt);best=pt[1]
                ax.plot(*zip(*points),color=color,lw=1.15)
                for tol in (1e-6,1e-8,1e-10):
                    accepted=[r for r in data if r['nodal_relative_rms']<tol]
                    fastest=min(accepted,key=lambda r:r[metric]) if accepted else {}
                    thresholds.append(dict(time_metric=metric,field=field,method=method,tolerance=tol,
                        fastest_n=fastest.get('n'),fastest_seconds=fastest.get(metric),
                        attained_error=fastest.get('nodal_relative_rms')))
        ax.axhline(1e-8,ls=':',color='0.5',lw=.9)
        ax.set_title(label)
        ax.set_xlabel({'n':'Nodes per axis','wall_median_s':'Median warm linear-solve wall time (s)',
                       'setup_inclusive_wall_s':'Setup-inclusive wall time for one pressure (s)'}[metric])
        if metric=='n':
            ticks=[33,49,65,97,129,177,257];ax.set_xticks(ticks,labels=ticks)
            ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(which='major',alpha=.18)
    axes[0].set_ylabel('Relative RMS pressure error on common uniform nodes')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
    fig.subplots_adjust(left=.095,right=.98,top=.92,bottom=.23,wspace=.12)
    for ext in ('pdf','png'):fig.savefig(out/f'{title}.{ext}',dpi=190)
    plt.close(fig)
write_csv('time_to_accuracy.csv',thresholds)
for r in thresholds:
    if r['tolerance']==1e-8:print(r)
