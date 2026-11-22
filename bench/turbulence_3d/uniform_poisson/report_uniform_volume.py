"""Collect uniform-volume experiments and compare both MMS pressure errors."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent/'results'
out = root/'uniform_volume'
grids = (97, 177, 257)
fields = ('gaussian', 'wave')
folders = {p.name: p/'BSPF' for p in sorted(out.iterdir()) if (p/'BSPF').is_dir()}
folders['Chebyshev'] = root/'optimized_degree9'/'paired_chebyshev'/'fast_chebyshev'/'Chebyshev'
rows = []
for label, folder in folders.items():
    for n in grids:
        for field in fields:
            data = json.loads((folder/f'{n}-{field}.json').read_text())
            rows.append(dict(reconstruction=label, n=n, field=field, **{
                key: data[key] for key in ('nodal_relative_rms', 'wall_median_s', 'residual')}))
with (out/'comparison.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)

fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharex=True)
for ax, field, title in zip(axes, fields, ('400-Gaussian pressure', 'Plane-wave pressure')):
    for label in folders:
        subset = [r for r in rows if r['field'] == field and r['reconstruction'] == label]
        style = dict(color='#b3b8bc', linewidth=.9, alpha=.7, zorder=1)
        caption = 'Experimental volume fits' if label == next(iter(folders)) else None
        if label in ('native', 'Chebyshev'):
            color = '#0072b2' if label == 'native' else '#ac4900'
            style = dict(color=color, linewidth=2, marker='o', zorder=2)
            caption = 'BSPF degree-nine spline' if label == 'native' else 'Chebyshev–Galerkin'
        if label == 'spline_7':
            style = dict(color='#6843a2', linewidth=1.8, marker='s', linestyle='--', zorder=2)
            caption = 'BSPF degree-seven volume spline'
        ax.semilogy(grids, [r['nodal_relative_rms'] for r in subset], label=caption, **style)
    if field == 'gaussian':
        ref = root/'load_substitution'/'reference_volume_q22'/'BSPF'/'177-gaussian.json'
        ax.scatter(177, json.loads(ref.read_text())['nodal_relative_rms'], marker='*', s=95,
                   color='#008755', label='Reference volume at 177³', zorder=3)
    ax.set(title=title, xlabel='Nodes per axis', xticks=grids)
    ax.grid(axis='y', alpha=.2)
axes[0].set_ylabel('Relative RMS pressure error')
axes[0].legend(fontsize=8, frameon=False)
fig.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(out/f'comparison.{ext}', dpi=170)
