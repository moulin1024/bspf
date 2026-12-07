"""Supplement S3 figure: curved-basin central vs near-wall sources (Fig. S1)."""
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
NMAX = {False: 32, True: 99}


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(DATA / "basin-refinement.csv")
    d["wall"] = d.x_fraction.isin([0.11, 0.92])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.45), sharey=True,
                             gridspec_kw={"width_ratios": (2, 3)}, layout="constrained")
    for ax, wall, letter in zip(axes, (False, True), ("a", "b")):
        for m, (label, mk, c) in STYLE.items():
            if not (d.method == m).any():
                continue
            g = d[(d.method == m) & (d.wall == wall) & (d.n <= NMAX[wall])].groupby(["n", "free_dof"]).error
            gm = g.apply(lambda s: np.exp(np.log(s).mean())).reset_index()
            lo, hi = g.min().values, g.max().values
            ax.plot(gm.free_dof, gm.error, mk, color=c, mfc="none", label=label, ms=4.5)
            if m in ("SEM", "BSPF"):
                ax.fill_between(gm.free_dof, lo, hi, color=c, alpha=0.12, lw=0)
        ax.axhline(1e-10, color="0.4", ls=":", lw=0.8)
        ax.set_yscale("log"); ax.set_ylim(3e-12, 1e-2)
        panel_label(ax, letter)
        ax.set_xlabel("Free pressure coefficients"); ax.grid(which="major")
        n = sorted(d.n[d.n <= NMAX[wall]].unique()); dof = d.groupby("n").free_dof.first()
        n = [k for k in n if k % 4 == 0]
        ax.set_xticks([dof[k] for k in n])
        ax.set_xticklabels([f"{dof[k]}\n$n={k}$" for k in n], fontsize=10.0)
    axes[0].set_ylabel("Relative complex $L^2$ error")
    axes[1].legend(loc="lower left")
    fig.savefig(FIGURES / "basin-refinement.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
