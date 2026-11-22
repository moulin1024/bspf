"""Compare uniform BSPF, six-point FC-Gram and three archived pressure sweeps."""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

parser = argparse.ArgumentParser()
parser.add_argument('--p6', action='store_true', help='Use the 31 degree-six compatible grids')
p6 = parser.parse_args().p6
here = Path(__file__).resolve().parent
out = here / 'results' / ('matched_p6' if p6 else 'refined12pt')
sizes = list(range(17, 258, 8))
if p6:
    sizes = [6*(3+(39*i+15)//30)+1 for i in range(31)]
degree = 6 if p6 else 8
styles = {
    'Uniform BSPF (order 6, 12-point window)': ('#0072b2', 'o', '-'),
    'FC-Gram (d = 6)': ('#d55e00', 's', '--'),
    f'MFEM (p = {degree})': ('#009e73', '^', '-.'),
    f'nekRS (p = {degree})': ('#8c448e', 'x', ':'),
    'Chebyshev–Galerkin': ('#383838', 'D', '--'),
}
bspf, fc, mfem, nek, cheb = styles
fig, axes = plt.subplots(1, 2, figsize=(10.4, 5.2), sharex=True, sharey=True)
records = []
for ax, (field, title) in zip(axes, [('wave', 'Oblique plane wave'), ('gaussian', '400-Gaussian mixture')]):
    curves = {label: {} for label in styles}
    if p6:
        for method, label in zip(('BSPF','FC-Gram','MFEM','nekRS','Chebyshev'), styles):
            for n in sizes:
                case=json.loads((out/method/f'{n}-{field}.json').read_text())
                assert (case['method'],case['n'],case['field']) == (method,n,field)
                if method in ('MFEM','nekRS'):
                    assert case['degree']==6 and case['elements']*6+1==n
                assert case['residual']<=2e-9
                curves[label][n]=case['relative_l2']
    else:
        with (out / 'convergence.csv').open() as f:
            for row in csv.DictReader(f):
                if row['field'] == field:
                    curves[bspf][int(row['nodes_per_axis'])] = float(row['relative_l2'])
        archive = here.parent / 'vortex_pressure' / (field + '_mms')
        names = {'MFEM': mfem, 'nekRS': nek, 'Chebyshev': cheb}
        with (archive / 'convergence.csv').open() as f:
            for row in csv.DictReader(f):
                if row['method'] in names:
                    curves[names[row['method']]][int(row['n'])] = float(row['relative_l2'])
        for n in sizes:
            case = json.loads((here / 'results' / 'fc6' / f'{n}-{field}.json').read_text())
            assert (case['n'], case['field'], case['d'], case['c']) == (n, field, 6, 25)
            assert case['residual'] <= 2e-9
            curves[fc][n] = case['relative_l2']
    for label, curve in curves.items():
        assert sorted(curve) == sizes
        errors = [curve[n] for n in sizes]
        assert all(math.isfinite(e) and e > 0 for e in errors)
        color, marker, line = styles[label]
        ax.loglog(sizes, errors, color=color, ls=line, marker=marker, markevery=(list(styles).index(label)%3, 3),
                  mfc='white', ms=4.5, lw=1.65, label=label)
        records.extend((field, label, n, curve[n]) for n in sizes)
        print(field, label, next((n for n in sizes if curve[n] < 1e-8), None), errors[-1])
    ax.axhline(1e-8, color='0.6', ls=':', lw=.8, zorder=0)
    ax.text(.025, 1.45e-8, r'$10^{-8}$ target', transform=ax.get_yaxis_transform(),
            fontsize=8, color='0.35')
    ax.set(title=title, xlabel='Solution nodes per axis')
    ticks = [19, 37, 73, 145, 253] if p6 else [17, 33, 65, 129, 257]
    ax.set_xticks(ticks, labels=ticks)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(which='major', alpha=.18)
axes[0].set_ylabel(r'Relative physical $L^2$ pressure error')
fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False)
fig.subplots_adjust(bottom=.24, left=.09, right=.98, top=.92, wspace=.1)
for ext in ('pdf', 'png'):
    fig.savefig(out / ('five_solver_convergence.' + ext), dpi=200)
with (out / 'five_solver_convergence.csv').open('w') as f:
    writer = csv.writer(f)
    writer.writerow(('field', 'method', 'nodes_per_axis', 'relative_l2'))
    writer.writerows(records)
