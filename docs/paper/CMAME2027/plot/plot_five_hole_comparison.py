"""Section 3.3 figure: accuracy and online cost on the five-hole curved mesh (Fig. 8)."""
import csv
from pathlib import Path
from statistics import median, quantiles

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

from plot_style import apply_style, panel_label

apply_style()
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIGURES = ROOT / "figures"


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    samples = []
    for suffix in ("", "-reverse", "-shuffled-20261201"):
        with (DATA / f"five-hole-matched{suffix}.csv").open() as stream:
            run = list(csv.DictReader(stream))
        samples.extend(dict(row, run=suffix) for row in run)

    fig, (accuracy, cost) = plt.subplots(
        1, 2, sharey=True, figsize=(7.3, 3.85), layout="constrained"
    )
    orders = tuple(range(12, 25, 2))
    for method, style, color in (
        ("SEM", "s--", "#a45229"),
        ("TB", "^:", "#42784b"),
        ("BSPF", "o-", "#196697"),
    ):
        dofs, errors, times, ranges = [], [], [], []
        for n in orders:
            rows = [r for r in samples if r["method"] == method and int(r["n"]) == n]
            visits = [float(r["online_ms"]) for r in rows]
            dofs.append(int(rows[0]["dof"]))
            errors.append(median(float(r["l2"]) for r in rows))
            times.append(median(visits))
            q1, _, q3 = quantiles(visits, n=4, method="inclusive")
            ranges.append([times[-1] - q1, q3 - times[-1]])
        accuracy.semilogy(dofs, errors, style, color=color, mfc="none", label="OLR" if method == "BSPF" else method)
        cost.errorbar(times, errors, xerr=list(zip(*ranges)), fmt=style, color=color,
                      mfc="none", capsize=2, linewidth=1.3)

    with (DATA / "five-hole-stabilized.csv").open() as stream:
        extra = list(csv.DictReader(stream))
    for method, label, style, color in (
        ("TB-rownorm", "TB, row-normalized", "v:", "#c0504d"),
        ("TB-1pair", "TB, one harmonic pair", "P-.", "#805b9b"),
    ):
        rows = sorted((r for r in extra if r["method"] == method), key=lambda r: int(r["n"]))
        accuracy.semilogy([int(r["dof"]) for r in rows], [float(r["l2"]) for r in rows],
                          style, color=color, mfc="none", label=label)

    accuracy.set_xticks(dofs[::2], [f"{d / 1000:.1f}\n$n={n}$" for d, n in zip(dofs[::2], orders[::2])])
    accuracy.set_xticks(dofs[1::2], minor=True)
    for target in (1e-10, 1e-12):
        cost.axhline(target, color="0.55", linestyle=":", linewidth=0.8, zorder=0.5)
    accuracy.set_xlabel(r"Independent pressure DOFs ($10^3$)")
    for ax in (accuracy, cost):
        ax.grid(axis="y")
    accuracy.set_ylabel(r"Relative mean-free $L^2$ error")
    panel_label(accuracy, "a")
    cost.set_xscale("log")
    cost.set_xticks([100, 150, 200, 300, 450, 650], ["100", "150", "200", "300", "450", "650"])
    cost.xaxis.set_minor_formatter(NullFormatter())
    cost.set_xlabel("Online time per load (ms)")
    panel_label(cost, "b")
    fig.legend(*accuracy.get_legend_handles_labels(), loc="outside lower center", ncols=3)
    fig.savefig(FIGURES / "pressure_convergence.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
