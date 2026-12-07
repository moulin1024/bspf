"""Section 3.2 figure: stabilized TB constructions on the square (Fig. 6)."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_style import apply_style, panel_label

apply_style()
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIGURES = ROOT / "figures"
NMAX = 50
STYLES = [
    ("SEM", "stab", "SEM", "s--", "0.35"),
    ("BSPF", "stab", "BSPF", "o-", "#196697"),
    ("TB", "matched", "General TB", "^:", "#923422"),
    ("tb_rownorm", "stab", "TB, row-normalized endpoint system", "v:", "#c0504d"),
    ("one_pair", "stab", "TB restricted to one harmonic pair", "P-.", "#46824a"),
]


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    rows = {}
    for name, key in (("square-stabilized.csv", "stab"), ("square-matched.csv", "matched")):
        with (DATA / name).open() as stream:
            for r in csv.DictReader(stream):
                rows[(key, r["method"], int(r["n"]))] = float(r["error"])

    ns = np.arange(8, NMAX + 1, 2)
    sem = np.array([rows[("stab", "SEM", n)] for n in ns])
    fig, (err, gain) = plt.subplots(1, 2, figsize=(7.2, 4.05), layout="constrained")
    for method, key, label, style, color in STYLES:
        e = np.array([rows.get((key, method, n), np.nan) for n in ns])
        free = (ns - 2) ** 2
        err.semilogy(free, e, style, color=color, ms=4.0, lw=1.4, mfc="white", label=label)
        if method != "SEM":
            gain.semilogy(free, sem / e, style, color=color, ms=4.0, lw=1.4, mfc="white")
    err.set(xscale="log", xlabel=r"Free interior coefficients $(n-2)^2$",
            ylabel="Relative pressure $L^2$ error", ylim=(1e-13, 1e3), xlim=(180, 2500))
    panel_label(err, "a")
    gain.axhline(1, color="0.5", lw=0.8)
    gain.set(xscale="log", xlabel=r"Free interior coefficients $(n-2)^2$",
             ylabel="SEM error / method error", ylim=(1e-2, 3e2), xlim=(180, 2500))
    panel_label(gain, "b")
    for ax in (err, gain):
        ax.grid(axis="y")
        ax.set_xticks([200, 500, 1000, 2000])
        ax.xaxis.set_major_formatter(plt.matplotlib.ticker.ScalarFormatter())
        ax.xaxis.set_minor_formatter(plt.matplotlib.ticker.NullFormatter())
    fig.legend(*err.get_legend_handles_labels(), loc="outside lower center",
               ncols=2, columnspacing=1.5)
    fig.savefig(FIGURES / "square-stabilized.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
