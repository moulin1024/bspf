"""Plot the two manufactured pressure fields using the selected uniform BSPF fit."""
import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

folder = Path(__file__).resolve().parent / 'results' / 'refined12pt'
sizes = list(range(17, 258, 8))
fields = [('wave', 'Oblique plane wave', '#005a9c', 'o'),
          ('gaussian', '400-Gaussian mixture', '#bd4b18', 's')]
fig, ax = plt.subplots(figsize=(7.6, 4.8), layout='constrained')
rows = []
for field, label, color, marker in fields:
    errors = []
    for n in sizes:
        case = json.loads((folder / f'{n}-{field}-qplus4.json').read_text())
        if (case['method'], case['field'], case['n'], case['extra']) != ('refined12pt', field, n, 4):
            raise ValueError(f'Unexpected case for {field} at {n}')
        error = case['relative_l2']
        if not (math.isfinite(error) and error > 0 and case['residual'] < 8e-10):
            raise ValueError(f'Invalid result for {field} at {n}')
        errors.append(error)
        rows.append(dict(field=field, nodes_per_axis=n, relative_l2=error,
                         audit18_l2=case['audit_errors'][0], algebraic_residual=case['residual']))
    ax.loglog(sizes, errors, color=color, marker=marker, markersize=4,
              markerfacecolor='white', lw=1.7, label=label)
    print(field, 'first below 1e-8:', next((n for n,e in zip(sizes,errors) if e<1e-8), None),
          'finest:', errors[-1])
ax.axhline(1e-8, color='0.45', ls=':', lw=1, label=r'$10^{-8}$ target')
ax.set(title='Uniform BSPF · order-six matching, 12-point endpoint window',
       xlabel='Uniform solution nodes per axis', ylabel=r'Relative physical $L^2$ pressure error')
ticks = [17, 33, 65, 97, 129, 177, 257]
ax.set_xticks(ticks, labels=[str(n) for n in ticks])
ax.xaxis.set_minor_formatter(NullFormatter())
ax.grid(which='major', alpha=.22)
ax.legend(frameon=False)
fig.savefig(folder / 'convergence.pdf')
fig.savefig(folder / 'convergence.png', dpi=180)
with (folder / 'convergence.csv').open('w') as f:
    writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
