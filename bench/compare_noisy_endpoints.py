# SPDX-License-Identifier: GPL-3.0-or-later
"""Paired white-noise test of the native BSPF line operators.

From the checkout: PYTHONPATH=python python3 bench/compare_noisy_endpoints.py
Sigma is the input noise standard deviation divided by max(abs(clean input)).
Errors are computed for each realization before taking trial statistics.
"""
import csv
from pathlib import Path

import numpy as np

from bspf_cpp import Line
from compare_endpoint_calculus import CONFIGS, reference

SIZES = (33, 65, 129, 257)
SIGMAS = (0., 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2)
TRIALS = 256
SEED = 20261204
OUTPUT = Path(__file__).resolve().parents[1] / "output" / "endpoint-noise"


def relative_max(value, target):
    return np.max(np.abs(value - target), axis=0) / np.max(np.abs(target), axis=0)


def evaluate(derivative, primitive, samples, clean, exact_d, exact_i):
    integral = primitive(samples)
    recovered = derivative(integral)
    return {
        "derivative": relative_max(derivative(samples), exact_d),
        "integral": relative_max(integral, exact_i),
        "roundtrip": relative_max(recovered, clean),
        "roundtrip_to_samples": relative_max(recovered, samples),
    }


def compare():
    for n in SIZES:
        x = np.linspace(-.3, 1.7, n)
        clean = (np.sin(3*x) + np.exp(.5*x))[:, None]
        rng = np.random.default_rng([SEED, n])
        noise = rng.standard_normal((n, TRIALS)) * np.max(np.abs(clean))
        lines = [Line(x), Line(x, **CONFIGS["cheb-12mode"])]
        for k in range(1, 5):
            exact_d = reference(x, k)[:, None]
            exact_i = reference(x, -k)[:, None]
            operators = [(line.derivative(k), line.primitive(k)) for line in lines]
            for sigma in SIGMAS:
                samples = clean if sigma == 0 else clean + sigma * noise
                fd, cheb = [evaluate(d, p, samples, clean, exact_d, exact_i) for d, p in operators]
                for metric in fd:
                    a, b = fd[metric], cheb[metric]
                    yield dict(n=n, sigma=sigma, order=k, metric=metric, trials=len(a),
                               fd_median=np.median(a), cheb_median=np.median(b),
                               fd_p90=np.quantile(a, .9), cheb_p90=np.quantile(b, .9),
                               paired_median_fd_over_cheb=np.median(a / b),
                               cheb_win_fraction=np.mean(b < a))


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 4, figsize=(12, 7.4), sharex=True, sharey=True,
                             layout="constrained")
    lookup = {(r["metric"], r["order"], r["n"], r["sigma"]): r for r in rows}
    for i, metric in enumerate(("derivative", "integral", "roundtrip")):
        for j, k in enumerate(range(1, 5)):
            ax = axes[i, j]
            values = [[lookup[metric, k, n, s]["paired_median_fd_over_cheb"]
                       for s in SIGMAS] for n in SIZES]
            im = ax.imshow(np.log10(values), cmap="RdBu", vmin=-1.5, vmax=1.5, aspect="auto")
            if i == 0:
                ax.set_title(f"Order {k}")
            if j == 0:
                ax.set_ylabel(metric.capitalize() + "\nGrid points")
            ax.set_yticks(range(len(SIZES)), labels=SIZES)
            ax.set_xticks(range(len(SIGMAS)), labels=["0", "1e-12", "1e-10", "1e-8", "1e-6", "1e-4", "1e-2"],
                          rotation=45, ha="right")
    fig.supxlabel("Relative input noise (standard deviation / peak signal)")
    bar = fig.colorbar(im, ax=axes, orientation="horizontal", shrink=.6, extend="both",
                       ticks=[-1, 0, 1])
    bar.set_ticklabels(["FD 10× lower", "Equal error", "Chebyshev 10× lower"])
    bar.set_label("Paired median error ratio on a logarithmic scale")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    rows = list(compare())
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "errors.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, OUTPUT / "comparison.png")


if __name__ == "__main__":
    main()
