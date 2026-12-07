"""Section 4.1 figure: curved acoustic basin (Fig. 9)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_style import apply_style, panel_label

apply_style()
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIGURES = ROOT / "figures"

STYLE = {
    "SEM": ("SEM", "s--", "#a45229"),
    "TB-1pair": ("TB, one harmonic pair", "P-.", "#805b9b"),
    "BSPF": ("BSPF", "o-", "#196697"),
}
NMAX = 32


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    errors = pd.read_csv(DATA / "basin-refinement.csv")
    timing = pd.read_csv(DATA / "basin-refinement-timing.csv")
    fields = np.load(DATA / "basin-fields.npz")

    central = errors[errors.x_fraction.isin([0.38, 0.69]) & (errors.n <= NMAX)]
    geo = (central.groupby(["method", "n", "free_dof"]).error
           .apply(lambda s: np.exp(np.log(s).mean())).reset_index())
    series = timing[timing.n <= NMAX].groupby(["method", "n"]).median_ms
    tmed, tlo, thi = series.median(), series.min(), series.max()

    fig = plt.figure(figsize=(7.2, 6.0))
    grid = fig.add_gridspec(2, 3, width_ratios=(1, 1, 0.045), height_ratios=(1, 1.15),
                            hspace=0.50, wspace=0.30)
    ax_a, ax_b = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    cax = fig.add_subplot(grid[0, 2])
    ax_c, ax_d = fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1:])

    x_km = fields["x"] / 1e3
    for ax, mag, letter in zip((ax_a, ax_b), fields["magnitude"], ("a", "b")):
        depth_km = np.outer(fields["depth"], fields["eta"]) / 1e3
        im = ax.pcolormesh(np.repeat(x_km[:, None], len(fields["eta"]), 1), depth_km, mag,
                           cmap="viridis", vmin=0, vmax=1, shading="gouraud", rasterized=True)
        ax.plot(x_km, fields["depth"] / 1e3, "k", lw=0.8)
        ax.plot(*(fields["source"] / 1e3), "+", color="w", ms=8, mew=1.2)
        ax.set_ylim(0.92, 0); ax.set_xlim(0, 4)
        ax.set_xlabel("Horizontal distance (km)")
        panel_label(ax, letter)
    ax_a.set_ylabel("Depth (km)"); ax_b.set_yticklabels([])
    fig.colorbar(im, cax=cax, label=r"$|p|/\max|p|$", ticks=(0, 0.5, 1))

    for method, (label, marker, colour) in STYLE.items():
        g = geo[geo.method == method].sort_values("n")
        ax_c.plot(g.free_dof, g.error, marker, color=colour, mfc="none", ms=4.5, label=label)
        t = np.array([tmed[method, n] for n in g.n])
        lo = t - np.array([tlo[method, n] for n in g.n])
        hi = np.array([thi[method, n] for n in g.n]) - t
        ax_d.errorbar(t, g.error, xerr=(lo, hi), fmt=marker, color=colour,
                      mfc="none", ms=4.5, capsize=2, label=label)

    for ax in (ax_c, ax_d):
        ax.set_yscale("log"); ax.axhline(1e-10, color=".4", ls=":", lw=0.8)
        ax.grid(which="major")
    ax_c.set_ylabel(r"Relative $L^2$ pressure error")
    dof = geo.groupby("n").free_dof.first()
    ticks = [n for n in dof.index if n % 4 == 0]
    ax_c.set_xticks([dof[n] for n in ticks])
    ax_c.set_xticklabels([f"{dof[n]}\n$n={n}$" for n in ticks], fontsize=10.0)
    ax_c.set_xlabel("Free pressure coefficients")
    panel_label(ax_c, "c")
    ax_d.set_xscale("log")
    ax_d.set_xlabel("Online time per source (ms)")
    panel_label(ax_d, "d")
    ax_d.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax_d.set_xticks([0.12, 0.2, 0.3, 0.5, 0.7, 1.0])
    ax_d.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax_d.set_xlim(0.10, 1.15)
    handles, labels = ax_c.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(left=0.12, right=0.89, top=0.94, bottom=0.19)
    fig.savefig(FIGURES / "curved-basin-acoustics.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
