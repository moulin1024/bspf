"""Section 4.2 figure: velocity-space distribution slice at t=26 (Fig. 12)."""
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


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    with np.load(DATA / "landau-velocity-slice.npz") as d:
        nodes = d["nodes"]
        panels = [d["g_ref"], d["err_sem"], d["err_bspf"]]

    error_limit = max(float(np.abs(panel).max()) for panel in panels[1:])
    fig = plt.figure(figsize=(7.3, 3.2), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=(1, 0.075))
    images = []
    for index, (letter, values) in enumerate(zip(("a", "b", "c"), panels)):
        ax = fig.add_subplot(grid[0, index])
        limit = error_limit if index else float(np.abs(values).max())
        images.append(
            ax.pcolormesh(
                nodes, nodes, values.T, shading="nearest", rasterized=True,
                cmap="RdBu_r", vmin=-limit, vmax=limit,
            )
        )
        ax.set(
            xlabel="$v_x$", aspect="equal", xlim=(-4, 4), ylim=(-4, 4),
            xticks=(-4, -2, 0, 2, 4), yticks=(-4, -2, 0, 2, 4),
        )
        panel_label(ax, letter)
        if index == 0:
            ax.set_ylabel("$v_y$")
        else:
            ax.set_yticklabels([])
    for idx, span in ((0, grid[1, 0]), (1, grid[1, 1:])):
        bar = fig.colorbar(images[idx], cax=fig.add_subplot(span), orientation="horizontal")
        bar.formatter.set_powerlimits((0, 0))
        bar.formatter.set_useMathText(True)
        bar.set_label("$g_r$" if idx == 0 else "$g-g_r$")
        bar.update_ticks()
    fig.savefig(FIGURES / "landau-velocity-slice.pdf", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
