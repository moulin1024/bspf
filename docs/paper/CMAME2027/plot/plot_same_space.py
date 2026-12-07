"""Section 3.1 figure: same-space ablation on the annular sector (Fig. 4)."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from annular_mms import pressure  # noqa: E402
from plot_style import apply_style, panel_label  # noqa: E402

apply_style()


def plot_errors(ax, samples, metric, methods=None):
    for basis, name, style, color in [
        ("raw", "Direct conversion", "s--", "0.5"),
        ("calgo", "General TB", "^:", "#923422"),
        ("tail_only", "Analytic tails", "d-.", "#805b9b"),
        ("projected_qr", "Projected tails + parity QR", "v--", "#a66800"),
        ("joint_qr", "Analytic tails + joint QR", "x:", "#46824a"),
        ("parity_qr", "Analytic tails + parity QR", "o-", "#196697"),
    ]:
        if methods is not None and basis not in methods:
            continue
        rows = sorted((r for r in samples if r["method"] == basis),
                      key=lambda r: int(r["n"]))
        ax.semilogy([int(r["pairs"]) for r in rows], [float(r[metric]) for r in rows],
                    style, label=name, color=color, lw=1.5, ms=4.5, mfc="white")


def main():
    data = ROOT / "data"
    figures = ROOT / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    with (data / "multifrequency-ablation.csv").open() as stream:
        samples = list(csv.DictReader(stream))

    fig, (field, solution) = plt.subplots(1, 2, figsize=(7.2, 3.95), layout="constrained")
    s, t = np.meshgrid(np.linspace(0, 1, 180), np.linspace(0, 1, 180))
    x, y = (1 + s) * np.cos(t), (1 + s) * np.sin(t)
    filled = field.contourf(x, y, pressure(s, t), levels=np.linspace(-1, 1, 41), cmap="RdBu_r")
    for xx, yy in ((x[0], y[0]), (x[-1], y[-1]), (x[:, 0], y[:, 0]), (x[:, -1], y[:, -1])):
        field.plot(xx, yy, color="0.2", lw=0.8)
    field.set(aspect="equal", xlabel="$x$", ylabel="$y$")
    panel_label(field, "a")
    bar = fig.colorbar(filled, ax=field, shrink=0.83, ticks=[-1, -0.5, 0, 0.5, 1])
    bar.set_label(r"$p_{\mathrm{ex}}$")
    plot_errors(solution, samples, "pressure_rel_L2")
    solution.set(xlabel="Harmonic pairs $m$", ylabel="Relative pressure error",
                 xticks=[1, 3, 5, 7, 8])
    panel_label(solution, "b")
    solution.grid(axis="y")
    fig.legend(*solution.get_legend_handles_labels(), loc="outside lower center",
               ncols=2, columnspacing=1.5)
    fig.savefig(figures / "same-space.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
