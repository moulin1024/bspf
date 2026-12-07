"""Section 4.2 figure: reflecting Landau accuracy and cost (Fig. 11)."""
import csv
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_style import apply_style, panel_label

apply_style()
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIGURES = ROOT / "figures"


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    with (DATA / "landau-three-spaces-refined.csv").open() as stream:
        samples = list(csv.DictReader(stream))
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6), layout="constrained")
    for ax, metric, letter, timed in zip(
        axes.flat,
        ("field", "density", "phase", "phase"),
        ("a", "b", "c", "d"),
        (False, False, False, True),
    ):
        for method, name, style, color in (
            ("sem", "SEM", "s--", "#a45229"),
            ("tb-single-span", "TB, one harmonic pair", "P-.", "#805b9b"),
            ("bspf", "BSPF", "o-", "#196697"),
        ):
            rows = [r for r in samples if r["method"] == method]
            x = [
                median([float(r["seconds_1"]), float(r["seconds_2"])])
                if timed else int(r["dofs"])
                for r in rows
            ]
            ax.semilogy(x, [float(r[metric]) for r in rows], style,
                        color=color, mfc="none", label=name)
        panel_label(ax, letter)
        ax.axhline(1e-10, color="0.45", linestyle=(0, (2, 3)), linewidth=0.8, zorder=0)
        ax.locator_params(axis="x", nbins=5)
        ax.set_xlabel("Full trajectory time (s)" if timed else "Independent potential coefficients")
        ax.grid(axis="y")
    axes[0, 0].legend()
    fig.supylabel("Relative error")
    fig.savefig(FIGURES / "reflecting-landau.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
