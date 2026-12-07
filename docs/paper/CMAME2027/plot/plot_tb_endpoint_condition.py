"""Section 2 figures: TB diagnostics (Fig. 1) and verification of the stable construction (Fig. 2)."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, LogFormatterMathtext
import mpmath as mp
import numpy as np

from plot_same_space import plot_errors
from plot_style import apply_style, panel_label

apply_style()
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIGURES = ROOT / "figures"
UNIT_ROUNDOFF = np.finfo(float).eps / 2


def endpoint_matrix(m):
    rows = []
    for x in (1, 0):
        for r in range(4 + m):
            row = [mp.mpf(x) ** (k - r) / mp.factorial(k - r) if k >= r else 0
                   for k in range(8)]
            for j in range(1, m + 1):
                w = 4 * mp.pi * j / 3
                value = (mp.j * w) ** r * mp.exp(mp.j * w * x)
                row.extend([value.real, value.imag])
            rows.append(row)
    return mp.matrix(rows)


def condition(matrix):
    sigma = mp.svd(matrix, compute_uv=False)
    return float(sigma[0] / sigma[sigma.rows - 1])


def diagnostics(precision):
    result = []
    with mp.workdps(precision):
        for m in range(1, 9):
            matrix = endpoint_matrix(m)
            scaled = mp.diag([1 / mp.norm(matrix[i, :]) for i in range(matrix.rows)]) * matrix
            result.append((condition(matrix), condition(scaled)))
    return np.array(result)


def error_panels(axes, samples, methods):
    for ax, metric, letter in [(axes[0], "B_rel_F", "a"),
                               (axes[1], "D_rel_F", "b")]:
        plot_errors(ax, samples, metric, methods)
        ax.set(xlabel="Harmonic pairs $m$", ylabel="Relative Frobenius error",
               xticks=[1, 3, 5, 7, 8], ylim=(1e-16, 10))
        panel_label(ax, letter)
        ax.grid(axis="y")


def diagnosis(samples, cond):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.9), layout="constrained")
    values, gradients, derivatives, conversion = axes.flat
    error_panels((values, gradients), samples, ("raw", "calgo"))
    fig.legend(*values.get_legend_handles_labels(), loc="outside lower center", ncols=2)
    r = np.arange(12)
    for j, style in [(1, "o-"), (4, "s--"), (8, "^-.")]:
        derivatives.semilogy(r, (4 * np.pi * j / 3) ** r, style, ms=3.5, label=fr"$j={j}$")
    derivatives.set(xlabel="Endpoint derivative order $r$", ylabel=r"Derivative pair norm $\omega_j^r$",
                    xticks=[0, 2, 4, 6, 8, 10, 11])
    panel_label(derivatives, "c")
    for n, style, label in [(0, "o-", "Original"), (1, "s--", "Unit row norms")]:
        conversion.semilogy(range(1, 9), cond[:, n], style, ms=4, label=label)
    conversion.set(xlabel="Harmonic pairs $m$", ylabel=r"Endpoint system $\kappa_2$",
                   xticks=range(1, 9))
    panel_label(conversion, "d")
    for ax in (derivatives, conversion):
        ax.yaxis.set_major_locator(FixedLocator(10.0 ** np.arange(0, 35, 4)))
        ax.yaxis.set_major_formatter(LogFormatterMathtext())
        ax.grid(axis="y")
        ax.legend()
    fig.savefig(FIGURES / "tb-endpoint-conditioning.pdf")
    plt.close(fig)


def verification(samples):
    with (DATA / "tail-conditioning.csv").open() as stream:
        kappa = list(csv.DictReader(stream))
    pairs = [int(r["pairs"]) for r in kappa]
    bound = [UNIT_ROUNDOFF * float(r["kappa_W_normalized"]) for r in kappa]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.1), layout="constrained")
    error_panels(axes, samples, None)
    for ax in axes:
        ax.semilogy(pairs, bound, color="#805b9b", lw=1.0, alpha=0.65,
                    label=r"$u\,\kappa(W)$, normalized tails")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center",
               ncols=3, columnspacing=1.0, handlelength=2.0)
    fig.savefig(FIGURES / "bspf-verification.pdf")
    plt.close(fig)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    cond = diagnostics(80)
    with (DATA / "multifrequency-ablation.csv").open() as stream:
        samples = list(csv.DictReader(stream))
    diagnosis(samples, cond)
    verification(samples)


if __name__ == "__main__":
    main()
