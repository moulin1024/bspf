# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare endpoint estimators on sin(3x) + exp(x/2), using 60-digit references.

Run from the checkout with PYTHONPATH=python python3 bench/compare_endpoint_calculus.py.
Errors are maximum absolute differences divided by the maximum absolute reference
value on the same grid (on the two endpoints for the jet comparison).
"""
import csv
import sys

import mpmath as mp
import numpy as np

from bspf_cpp import Line

CONFIGS = {
    "fd": {},
    "cheb": {"endpoint_method": "chebyshev"},
    "cheb-12mode": {"endpoint_method": "chebyshev", "constraint_order": 4,
                    "boundary_points": 16, "chebyshev_modes": 12},
    "cheb-matched": {"endpoint_method": "chebyshev", "constraint_order": 4,
                     "boundary_points": 9, "chebyshev_modes": 9},
}


def reference(x, order):
    """Positive order differentiates; negative order integrates from x[0]."""
    with mp.workdps(60):
        left = mp.mpf(float(x[0]))

        def mode(w, t):
            if order >= 0:
                return w ** order * mp.exp(w * t)
            k = -order
            z = w * (t - left)
            taylor = sum(z ** j / mp.factorial(j) for j in range(k))
            return mp.exp(w * left) * (mp.exp(z) - taylor) / w ** k

        points = [mp.mpf(float(t)) for t in x]
        return np.array([float(mode(3 * mp.j, t).imag + mode(mp.mpf(".5"), t).real)
                         for t in points])


def rel(actual, expected):
    return np.max(np.abs(actual - expected)) / np.max(np.abs(expected))


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("method", "n", "order", "endpoint_jet", "derivative", "primitive", "roundtrip"))
    for n in (33, 65, 129, 257):
        x = np.linspace(-.3, 1.7, n)
        f = np.sin(3*x) + np.exp(.5*x)
        exact = {k: reference(x, k) for k in range(-4, 5) if k}
        for name, options in CONFIGS.items():
            line = Line(x, **options)
            jets = line.jets()(f).reshape(2, line.constraint_order)
            for k in range(1, 5):
                d = line.derivative(k)
                integral = line.primitive(k)(f)
                jet = rel(jets[:, k], exact[k][[0, -1]]) if k < line.constraint_order else None
                writer.writerow((name, n, k, jet, rel(d(f), exact[k]), rel(integral, exact[-k]),
                                 rel(d(integral), f)))


if __name__ == "__main__":
    main()
