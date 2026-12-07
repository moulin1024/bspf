"""Section 3.3 figure: five-hole multiply connected curved domain with a corner (Fig. 7)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.collections import LineCollection
import numpy as np

from plot_style import apply_style, panel_label

apply_style()
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIGURES = ROOT / "figures"


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    with np.load(DATA / "five-hole-preview.npz") as d:
        xy, p, e, edges, walls = d["xy"], d["p"], d["e"], d["edges"], d["walls"]

    ids = np.arange(p.size).reshape(p.shape)
    a, b, c, d_idx = ids[:, :-1, :-1], ids[:, 1:, :-1], ids[:, 1:, 1:], ids[:, :-1, 1:]
    triangles = np.concatenate(
        [np.stack(t, axis=-1).reshape(-1, 3) for t in ((a, b, c), (a, c, d_idx))]
    )
    tri = mtri.Triangulation(*xy.reshape(-1, 2).T, triangles)

    fig, axes = plt.subplots(
        1, 3, figsize=(7.3, 3.1), layout="constrained", sharex=True, sharey=True
    )
    axes[0].add_collection(LineCollection(edges, colors="#648693", linewidths=0.35))
    for ax, values in zip(axes[1:], (p, e)):
        limit = float(np.abs(values).max())
        im = ax.tripcolor(
            tri, values.ravel(), shading="gouraud", cmap="RdBu_r",
            vmin=-limit, vmax=limit, rasterized=True,
        )
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.88, pad=0.05)
        cb.formatter.set_useMathText(True)
        cb.update_ticks()
        cb.ax.tick_params(labelsize=10.5)
    for ax, letter in zip(axes, "abc"):
        ax.add_collection(LineCollection(walls, colors="#203849", linewidths=0.75))
        ax.set(aspect="equal", xlim=(-0.06, 2.06), ylim=(-1.07, 1.07), xlabel="$x$")
        panel_label(ax, letter)
    axes[0].set_ylabel("$y$")
    fig.savefig(FIGURES / "five-hole-preview.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
