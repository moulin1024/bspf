"""Time-to-accuracy for the forced acoustic marches (acoustic_march.py results)."""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE/'results'/'acoustic_march'
TOLERANCES = [1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9]
STYLE = {'BSPF': dict(color='#2a78d6', marker='o', label='uniform BSPF'),
         'Chebyshev': dict(color='#eb6834', marker='s', label='Chebyshev')}
INK, MUTED, GRID = '#0b0b0b', '#898781', '#e1e0d9'


def load(integrator):
    rows = []
    for path in sorted((ROOT/integrator).glob('*/*.json')):
        rec = json.loads(path.read_text())
        fixed = rec['setup_s'] + rec['lanczos_s']
        for t in rec['trials']:
            rows.append(dict(method=rec['method'], field=rec['field'], n=rec['n'], steps=t['steps'],
                             dt=t['dt'], dt_over_critical=t['dt_over_critical'], critical_dt=rec['critical_dt'],
                             march_s=t['march_s'], total_s=fixed + t['march_s'], seconds_per_step=t['seconds_per_step'],
                             error=t['relative_rms']))
    return rows


def best(rows, method, field, tol, timer):
    ok = [r for r in rows if r['method'] == method and r['field'] == field and r['error'] <= tol]
    return min(ok, key=lambda r: r[timer]) if ok else None


def front(rows, method, field):
    """Pareto staircase: least march time reaching each error level."""
    pts = sorted((r['march_s'], r['error']) for r in rows if r['method'] == method and r['field'] == field)
    out, low = [], float('inf')
    for t, e in pts:
        if e < low:
            out.append((t, e))
            low = e
    return out


def main(integrator='lf4'):
    rows = load(integrator)
    out = ROOT/integrator
    with open(out/'time_to_accuracy.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['field', 'tolerance', 'timer', 'method', 'n', 'steps', 'dt', 'dt_over_critical',
                    'seconds', 'error', 'chebyshev_over_bspf'])
        for field in ('gaussian', 'wave'):
            for tol in TOLERANCES:
                for timer in ('march_s', 'total_s'):
                    picks = {m: best(rows, m, field, tol, timer) for m in STYLE}
                    ratio = (picks['Chebyshev'][timer]/picks['BSPF'][timer]
                             if picks['BSPF'] and picks['Chebyshev'] else '')
                    for m, r in picks.items():
                        if r:
                            w.writerow([field, tol, timer, m, r['n'], r['steps'], r['dt'], r['dt_over_critical'],
                                        r[timer], r['error'], ratio])
                        else:
                            w.writerow([field, tol, timer, m, '', '', '', '', '', '', ''])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    titles = {'gaussian': '400-Gaussian pressure (multiscale)', 'wave': 'Oblique plane wave (smooth)'}
    for ax, field in zip(axes, ('gaussian', 'wave')):
        for m, st in STYLE.items():
            pts = [(r['march_s'], r['error']) for r in rows if r['method'] == m and r['field'] == field]
            if not pts:
                continue
            ax.scatter(*zip(*pts), s=14, color=st['color'], marker=st['marker'], alpha=.28, linewidths=0)
            f = front(rows, m, field)
            xs, ys = zip(*f)
            ax.step(xs, ys, where='post', color=st['color'], lw=2)
            ax.plot(xs, ys, ls='none', marker=st['marker'], ms=5, color=st['color'],
                    markeredgecolor='#fcfcfb', markeredgewidth=1, label=st['label'])
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_title(titles[field], color=INK, fontsize=11, loc='left')
        ax.set_xlabel('GPU march wall time to t = 0.5 (s, one A100)', color=MUTED)
        ax.grid(True, which='major', color=GRID, lw=.6)
        ax.tick_params(colors=MUTED)
        for s in ax.spines.values():
            s.set_color('#c3c2b7')
        ax.legend(frameon=False, labelcolor=INK)
    axes[0].set_ylabel('final relative RMS pressure error', color=MUTED)
    fig.suptitle(f'Forced acoustics, {integrator} explicit stepping at 0.9 of each method\'s stability limit and halvings',
                 color=INK, fontsize=11)
    fig.savefig(out/'time_to_accuracy.png', dpi=160)
    fig.savefig(out/'time_to_accuracy.pdf')
    print((out/'time_to_accuracy.csv').read_text())


if __name__ == '__main__':
    main(*sys.argv[1:])
