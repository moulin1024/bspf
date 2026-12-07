"""Section 3.2 figure: nonhomogeneous Dirichlet Poisson problem on the unit square (Fig. 5)."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np
from numpy.polynomial.legendre import legder, legroots

from plot_style import apply_style, panel_label

apply_style()
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIGURES = ROOT / "figures"

STYLES = {
    "BSPF": ("#196697", "o", "-"),
    "SEM": ("#ab581e", "s", ":"),
    "TB": ("#884287", "D", "--"),
}


def gll_nodes(n: int) -> np.ndarray:
    c = np.zeros(n)
    c[-1] = 1.0
    interior = legroots(legder(c))
    return 0.5 * (np.concatenate(([-1.0], interior, [1.0])) + 1.0)


def exact_square_pressure(z: np.ndarray) -> np.ndarray:
    x, y = np.meshgrid(z, z, indexing="ij")
    p = np.zeros_like(x)
    for a, b, c, d in (
        (1.0, 7.0, -5.0, 0.4),
        (0.43, 18.0, 14.0, -0.7),
        (0.16, -31.0, 24.0, 0.9),
        (0.09, 46.0, -19.0, 0.2),
    ):
        p += a * np.sin(b * x + c * y + d)
    X, Y = x - 0.77, y - 0.78
    p += 0.65 * np.exp(-70.0 * X**2 - 110.0 * Y**2) * np.cos(16.0 * X + 9.0 * Y)
    return p


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    with (DATA / "square-matched.csv").open() as stream:
        pressure = list(csv.DictReader(stream))

    fig, (field, error) = plt.subplots(
        1, 2, figsize=(7.1, 3.5), width_ratios=[0.94, 1.14], layout="constrained"
    )
    z = np.linspace(0, 1, 321)
    wave = exact_square_pressure(z)
    limit = float(np.abs(wave).max())
    mesh = field.pcolormesh(
        z, z, wave.T, cmap="RdBu_r", vmin=-limit, vmax=limit, rasterized=True
    )
    fig.colorbar(mesh, ax=field, location="bottom", shrink=0.78, pad=0.03, label="$p(x,y)$")
    x, y = np.meshgrid(gll_nodes(14), gll_nodes(14))
    boundary = (x == 0) | (x == 1) | (y == 0) | (y == 1)
    field.scatter(x[~boundary], y[~boundary], s=1.7, c="white", edgecolors=".2", linewidths=0.22)
    field.scatter(x[boundary], y[boundary], s=5, c="black", clip_on=False, zorder=3)
    field.set(
        aspect="equal", xlabel="$x$", ylabel="$y$",
        xticks=[0, 0.5, 1], yticks=[0, 0.5, 1], xlim=(0, 1), ylim=(0, 1),
    )

    for method in ("BSPF", "SEM", "TB"):
        color, marker, style = STYLES[method]
        rows = [row for row in pressure if row["method"] == method]
        error.plot(
            [int(row["free_dof"]) for row in rows],
            [float(row["error"]) for row in rows],
            linestyle=style, marker=marker, color=color,
            markersize=4.0, linewidth=1.3,
            markerfacecolor=color if method == "BSPF" else "white",
            label="OLR" if method == "BSPF" else method,
        )
    sensitive = [r for r in pressure if r.get("status") == "quadrature sensitive"]
    error.scatter(
        [int(r["free_dof"]) for r in sensitive],
        [float(r["error"]) for r in sensitive],
        marker="x", s=20, color=STYLES["TB"][0], linewidth=0.9, zorder=4,
    )
    error.axhline(1e-12, c=".55", lw=0.8, ls=":")
    error.set_yscale("log")
    error.set_yticks(10.0 ** np.arange(-12, 1, 3))
    error.set_ylabel("Relative pressure $L^2$ error")
    ticks = [36, 196, 900, 3136]
    error.set_xscale("log")
    error.set_xticks(ticks, [f"{v:,}" for v in ticks])
    error.xaxis.set_minor_locator(NullLocator())
    error.set_xlabel("Independent pressure DOFs")
    error.grid(axis="y")
    for ax, letter in zip((field, error), "ab"):
        panel_label(ax, letter)
    error.legend(loc="lower left", frameon=True, framealpha=0.95, edgecolor="none")
    fig.savefig(FIGURES / "square-dirichlet-combined.pdf", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
