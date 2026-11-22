"""Plot matched-grid acoustic stability limits after independent-start checks."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

folder = Path(__file__).resolve().parent/'results'/'uniform_acoustics'
rows = []
for n in (33, 97, 177, 257):
    data = json.loads((folder/f'{n}.json').read_text())
    check = json.loads((folder/f'{n}-check.json').read_text())
    rows.append(dict(n=n, uniform_dt=data['critical_dt'], chebyshev_dt=data['chebyshev_dt'],
                     ratio=data['dt_ratio'], lambda_max=data['lambda_max'],
                     relative_residual=data['relative_residual'],
                     independent_dt_relative_difference=check['independent_dt_relative_difference']))
with (folder/'comparison.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)

n = np.array([row['n'] for row in rows])
fig, ax = plt.subplots(figsize=(5.8, 4))
for key, color, marker, label in [('uniform_dt', '#0072b2', 'o', 'Uniform BSPF'),
                                  ('chebyshev_dt', '#ac4900', 's', 'Chebyshev–Galerkin')]:
    ax.loglog(n, [row[key] for row in rows], color=color, marker=marker, label=label)
ax.set_xticks(n, labels=n)
ax.tick_params(axis='x', which='minor', bottom=False, labelbottom=False)
ax.set(xlabel='Nodes per axis', ylabel='Critical leapfrog timestep', title='Curved 3D acoustics, unit sound speed')
ax.grid(axis='y', which='major', alpha=.25)
ax.legend(frameon=False)
fig.tight_layout()
for ext in ('pdf', 'png'):
    fig.savefig(folder/f'stability.{ext}', dpi=180)
