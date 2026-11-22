"""Report the order-eight uniform pressure ablation from completed GPU solves."""
import csv
import json
from functools import lru_cache

import numpy as np
from numpy.polynomial import chebyshev
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

@lru_cache()
def seventh_derivative_gain(window, modes, alpha):
    """Euclidean norm of the dimensionless stencil h^7 D_left^(7)."""
    design = chebyshev.chebvander(np.linspace(-1, 1, window), modes-1)
    penalty = (np.arange(modes)/(modes-1))**4
    penalty[:2] = 0
    augmented = np.vstack((design, np.sqrt(alpha)*np.diag(penalty)))
    projector = np.linalg.lstsq(augmented, np.eye(window+modes, window), rcond=None)[0]
    jet = chebyshev.chebval(-1., chebyshev.chebder(projector, m=7))
    return np.linalg.norm(jet)*(2/(window-1))**7


root = Path(__file__).resolve().parent / 'results'
report = root / 'order8_study'
report.mkdir(exist_ok=True)
rows = []
for folder in sorted(root.glob('refined8-*')):
    for path in sorted(folder.glob('*-qplus4.json')):
        r = json.loads(path.read_text())
        window, modes, alpha, lam, *parts = r['fit']
        rows.append(dict(n=r['n'], field=r['field'], window=window, modes=modes,
                         alpha=alpha, spline_lambda=lam, end_subspans=parts[0] if parts else 1,
                         scaled_seventh_jet_gain=seventh_derivative_gain(int(window),int(modes),float(alpha)),
                         relative_l2=r['relative_l2'], audit18=r['audit_errors'][0],
                         audit768=(r.get('fine_audit_errors') or ['', ''])[0],
                         audit1024=(r.get('fine_audit_errors') or ['', ''])[1],
                         cardinal_defect=r['cardinal_defect'], residual=r['residual']))
with (report/'ablation.csv').open('w') as f:
    writer = csv.DictWriter(f,fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)

cases = [
    ('refined12pt','Order 6 · 12 samples (reference)','#666666','--','^'),
    ('refined8-16-12-1e-12-1e-6','Order 8 · original 16-sample fit','#c94912','-','s'),
    ('refined8-12-12-1e-12-1e-6','Order 8 · 12 samples alone','#9467a2',':','x'),
    ('refined8-8-8-1e-12-1e-6','Order 8 · 8 samples, uniform knots','#188052','-.','+'),
    ('refined8-12-12-1e-12-0-4','Order 8 · local splines, 12 samples, λ = 0','#0072b2','-','o'),
]
fig, axes = plt.subplots(1,2,figsize=(10,5.4),sharey=True)
for field, title, ax in zip(('wave','gaussian'),('Oblique plane wave','400-Gaussian mixture'),axes):
    for folder,label,color,style,marker in cases:
        values = [json.loads(path.read_text()) for path in (root/folder).glob(f'*-{field}-qplus4.json')]
        values = sorted((r['n'],r.get('fine_audit_errors',[r['relative_l2']])[-1]) for r in values if r['n']>=65)
        assert values[0][0]==65 and values[-1][0]==257, (folder,field)
        n,y = zip(*values)
        ax.loglog(n,y,linestyle=style,color=color,marker=marker,ms=4,markevery=max(1,len(n)//9),label=label)
    ax.set(title=title,xlabel='Uniform pressure nodes per axis')
    ticks = [65,97,129,177,257]
    ax.set_xticks(ticks,labels=ticks)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(alpha=.2)
axes[0].set_ylabel(r'Relative physical $L^2$ pressure error')
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
fig.subplots_adjust(left=.085,right=.98,bottom=.28,top=.92,wspace=.1)
for ext in ('png','pdf'):
    fig.savefig(report/f'order8_convergence.{ext}',dpi=180)
