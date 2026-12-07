"""Supplement S4 figure: frozen-vorticity face-flux replay (Fig. S3)."""
import csv
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, StrMethodFormatter

from plot_style import apply_style, panel_label

apply_style()
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIGURES = ROOT / "figures"


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    with (DATA / "shelf-three-methods.csv").open() as stream:
        samples = [r for r in csv.DictReader(stream) if r["phase"] == "online"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.5), sharex=True, layout="constrained")
    ticks = {
        1200: [0.08, 0.10, 0.14, 0.17],
        1800: [0.6, 1, 2, 3.5],
        2400: [0.4, 0.6, 1, 1.7],
        3000: [1, 2, 3, 4.5],
    }
    for ax, frame, letter in zip(axes.flat, (1200, 1800, 2400, 3000), "abcd"):
        for method, style, color in (
            ("SEM", "s--", "#a45229"),
            ("TB", "^:", "#42784b"),
            ("BSPF", "o-", "#196697"),
        ):
            times, errors = [], []
            for n in (10, 12, 14, 16):
                group = [
                    r for r in samples
                    if (r["method"], int(r["snapshot_s"]), int(r["n"])) == (method, frame, n)
                ]
                times.append(1000.0 * median(float(r["wall_s"]) for r in group))
                errors.append(100.0 * median(float(r["relative_flux_error"]) for r in group))
            ax.plot(times, errors, style, color=color, mfc="none", label="OLR" if method == "BSPF" else method)
        panel_label(ax, letter)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(FixedLocator(ticks[frame]))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.grid(which="both")
    fig.supxlabel("Online time per snapshot (ms)")
    fig.supylabel("Relative face-flux error (%)")
    axes[0, 1].legend()
    fig.savefig(FIGURES / "shelf-fitted-replay.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
