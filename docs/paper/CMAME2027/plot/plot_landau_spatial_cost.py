"""Supplement S4 figure: Landau full-trajectory spatial cost control (Fig. S2)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_style import apply_style

apply_style()
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIGURES = ROOT / "figures"


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    results = json.loads((DATA / "landau-spatial-cost.json").read_text())["methods"]
    fig, axis = plt.subplots(figsize=(5.1, 3.5), layout="constrained")
    for method, colour, style, label in [
        ("sem", "#a45229", "s--", "SEM"),
        ("bspf", "#196697", "o-", "BSPF"),
    ]:
        rows = [r for r in results if r["method"] == method]
        axis.semilogy([r["median_seconds"] for r in rows], [r["phase_error"] for r in rows],
                      style, color=colour, mfc="none", label=label)
    axis.set_xlabel("Full trajectory wall time (s)")
    axis.set_ylabel("Relative distribution error ($t=26$)")
    axis.legend()
    axis.grid(axis="y")
    fig.savefig(FIGURES / "landau-spatial-cost.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
