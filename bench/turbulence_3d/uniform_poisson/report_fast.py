"""Report measured accuracy and time for three solvers paired by grid and GPU."""
import csv
import json
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

ROOT = Path(__file__).resolve().parent / 'results' / 'optimized_degree9' / 'paired'
METHODS = {
    'original': ('Original BSPF', 'BSPF', '#70767b', 's'),
    'accelerated': ('Optimized BSPF', 'BSPF', '#0072b2', 'o'),
    'chebyshev': ('Global Chebyshev–Galerkin', 'Chebyshev', '#c45317', '^'),
}
FIELDS = {'wave': 'Oblique plane wave', 'gaussian': '400-Gaussian mixture'}


def write_csv(name, rows):
    with (ROOT / name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def read_cases():
    rows = []
    for n in range(33, 258, 8):
        pairs = set()
        for field in FIELDS:
            errors = {}
            for key, (_, method, _, _) in METHODS.items():
                path = ROOT / key / method / f'{n}-{field}.json'
                r = json.loads(path.read_text())
                assert (r['n'], r['field'], r['method']) == (n, field, method)
                pairs.add((r['node'], r['job'], r['device'], r['gpu']))
                samples = r['linear_samples_seconds']
                assert len(samples) == 3 and min(samples) > 0 and np.all(np.isfinite(samples))
                assert r['wall_median_s'] == np.median(samples)
                assert 0 < r['setup_inclusive_wall_s'] < np.inf and 0 <= r['residual'] <= 8e-10
                errors[key] = r['nodal_relative_rms']
                assert 0 < errors[key] < np.inf
                rows.append(dict(solver=key, field=field, n=n, relative_rms=errors[key],
                                 warm_s=r['wall_median_s'], first_pressure_s=r['setup_inclusive_wall_s'],
                                 residual=r['residual'], iterations=r['iterations'],
                                 fp64_fallback=r.get('fp64_fallback', False),
                                 sample1_s=samples[0], sample2_s=samples[1], sample3_s=samples[2],
                                 gpu=r['gpu'], node=r['node'], job=r['job'], order=r['order']))
            if 'fast_chebyshev' in errors:
                if errors['fast_chebyshev'] > 1.01*errors['chebyshev'] + 3e-13:
                    raise ValueError(('Chebyshev accuracy regression', n, field, errors))
            elif abs(errors['original'] - errors['accelerated']) > max(3e-13, 1e-5 * errors['original']):
                raise ValueError((n, field, errors))
        if len(pairs) != 1:
            raise ValueError(f'Unpaired measurements at N={n}: {pairs}')
    return rows


def plot(rows, xkey, xlabel, filename):
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.9), sharey=True)
    for ax, (field, title) in zip(axes, FIELDS.items()):
        for key, (label, _, color, marker) in METHODS.items():
            data = [r for r in rows if r['field'] == field and r['solver'] == key]
            x = [r[xkey] for r in data]
            y = [r['relative_rms'] for r in data]
            if xkey == 'n':
                ax.loglog(x, y, marker=marker, color=color, label=label,
                          linestyle='--' if key == 'original' else '-', linewidth=1.4,
                          markevery=(list(METHODS).index(key), 4), markersize=4, mfc='white')
            else:
                ax.loglog(x, y, marker=marker, markersize=4, color=color, mfc='none',
                          linestyle='none', label=label)
                best = np.inf
                frontier = []
                for time, error in sorted(zip(x, y)):
                    if error < best:
                        frontier.append((time, error))
                        best = error
                ax.plot(*zip(*frontier), color=color, linewidth=1.25)
        ax.axhline(1e-8, color='0.55', linestyle=':', linewidth=0.9)
        ax.set(title=title, xlabel=xlabel)
        ax.grid(which='major', alpha=0.18)
        if xkey == 'n':
            ticks = [33, 49, 65, 97, 129, 177, 257]
            ax.set_xticks(ticks, labels=ticks)
            ax.xaxis.set_minor_formatter(NullFormatter())
    axes[0].set_ylabel('Relative RMS pressure error on common uniform nodes')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False)
    fig.subplots_adjust(left=.093, right=.985, top=.92, bottom=.20, wspace=.12)
    for ext in ('png', 'pdf'):
        fig.savefig(ROOT / f'{filename}.{ext}', dpi=190)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--both-optimized', action='store_true')
    if parser.parse_args().both_optimized:
        ROOT = ROOT.parent / 'paired_chebyshev'
        METHODS = {
            'chebyshev': ('Original Chebyshev–Galerkin', 'Chebyshev', '#70767b', 's'),
            'fast_chebyshev': ('Optimized Chebyshev–Galerkin', 'Chebyshev', '#c45317', '^'),
            'accelerated': ('Optimized BSPF', 'BSPF', '#0072b2', 'o'),
        }
    rows = read_cases()
    write_csv('gpu_comparison.csv', rows)
    targets = []
    for field in FIELDS:
        for key in METHODS:
            data = [r for r in rows if r['field'] == field and r['solver'] == key]
            for tol in (1e-6, 1e-8, 1e-10):
                for timer in ('warm_s', 'first_pressure_s'):
                    qualifying = [r for r in data if r['relative_rms'] < tol]
                    best = min(qualifying, key=lambda r: r[timer]) if qualifying else {}
                    targets.append(dict(field=field, solver=key, tolerance=tol, timer=timer,
                                        n=best.get('n'), seconds=best.get(timer),
                                        relative_rms=best.get('relative_rms')))
    write_csv('time_to_accuracy.csv', targets)
    plot(rows, 'warm_s', 'Median warm solve time (s)', 'accuracy_wall_time')
    plot(rows, 'first_pressure_s', 'Setup-inclusive time for one pressure (s)', 'accuracy_first_pressure')
    plot(rows, 'n', 'Nodes per axis', 'convergence')
