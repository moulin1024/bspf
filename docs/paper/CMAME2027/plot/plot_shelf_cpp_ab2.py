"""Section 4.3 figures: internal solitary wave buoyancy anomaly (Fig. 13) and MITgcm comparison (Fig. 14)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from plot_style import apply_style, panel_label

apply_style()
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIGURES = ROOT / "figures"


def plot_wave_field():
    with np.load(DATA / "shelf-wave-fields.npz") as d:
        x, z, b0 = d["x"], d["z"], d["b0"]
        X = np.broadcast_to(x[:, None], z.shape)
        fig, axes = plt.subplots(
            2, 2, figsize=(7.2, 4.55), sharex=True, sharey=True, layout="constrained"
        )
        fig.get_layout_engine().set(wspace=0.07)
        for ax, t, letter in zip(axes.flat, (1200, 1800, 2400, 3000), "abcd"):
            B = d[f"B_{t}"]
            anom = (B - b0) * 1000.0
            field = ax.pcolormesh(
                X, z, anom, cmap="RdBu_r", vmin=-8.0, vmax=8.0,
                shading="gouraud", rasterized=True,
            )
            ax.fill_between(x, -100.0, z[:, 0], color="0.80", linewidth=0)
            ax.contour(X, z, B, levels=[0.0], colors=["black"], linewidths=0.75)
            ax.set(xlim=(0, 1800), xticks=(0, 600, 1200, 1800),
                   ylim=(-100, 0), yticks=(-100, -50, 0))
            panel_label(ax, letter)

    for ax in axes[1, :]:
        ax.set_xlabel(r"Horizontal distance, $x$ (m)")
    fig.supylabel(r"Elevation, $z$ (m)")
    bar = fig.colorbar(
        field, ax=axes, location="bottom", shrink=0.58, aspect=36,
        pad=0.05, extend="both", ticks=(-8, -4, 0, 4, 8),
    )
    bar.set_label(r"Buoyancy anomaly, $b-b_0$ ($10^{-3}\,\mathrm{m\,s^{-2}}$)")
    fig.savefig(FIGURES / "shelf-wave-field-cpp-ab2-bspf385.pdf", dpi=300)
    plt.close(fig)


def plot_mitgcm_rollover():
    bspf_color = "#175c7a"
    grids = (
        ("mitgcm_384x64", r"MITgcm $384\times 64$", "#b85b15"),
        ("mitgcm_768x128", r"MITgcm $768\times 128$", "#1e7a4d"),
        ("mitgcm_1536x256", r"MITgcm $1536\times 256$", "#783d8a"),
    )
    with np.load(DATA / "shelf-mitgcm-rollover-1800s.npz") as d:
        bspf_seg = d["bspf_385x65"]
        fig, axes = plt.subplots(
            1, 3, figsize=(7.3, 3.05), sharex=True, sharey=True, layout="constrained"
        )
        for ax, (key, mlabel, mcolor), letter in zip(axes, grids, "abc"):
            ax.plot(bspf_seg[:, 0], bspf_seg[:, 1], "-", color=bspf_color, lw=1.15)
            mseg = d[key]
            ax.plot(mseg[:, 0], mseg[:, 1], "--", color=mcolor, lw=1.15)
            ax.set(xlim=(800, 1000), ylim=(-52, -14),
                   xticks=(800, 900, 1000), yticks=(-50, -40, -30, -20))
            ax.set_xticks((850, 950), minor=True)
            ax.set_yticks((-45, -35, -25, -15), minor=True)
            ax.grid(which="major", alpha=0.25)
            ax.grid(which="minor", alpha=0.12)
            panel_label(ax, letter)
            handles = [
                Line2D([], [], color=bspf_color, ls="-", lw=1.25, label=r"BSPF $385\times 65$"),
                Line2D([], [], color=mcolor, ls="--", lw=1.25, label=mlabel),
            ]
            ax.legend(handles=handles, loc="lower right", handlelength=1.6, fontsize=9.8)

    axes[0].set_ylabel(r"Elevation, $z$ (m)")
    fig.supxlabel(r"Horizontal distance, $x$ (m)")
    fig.savefig(FIGURES / "shelf-interface-cpp-ab2-mitgcm-rollover.pdf", dpi=300)
    plt.close(fig)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    plot_wave_field()
    plot_mitgcm_rollover()


if __name__ == "__main__":
    main()
