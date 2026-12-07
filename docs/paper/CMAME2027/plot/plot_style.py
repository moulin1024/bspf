"""Shared JCP-style matplotlib formatting for all manuscript and supplement figures.

Policy:
- Unified serif font (STIXGeneral + STIX mathtext) with TrueType PDF embedding.
- No descriptive subplot titles or figure suptitles.
- Multi-panel figures use bold, left-aligned panel tags: (a), (b), (c), ...
- Single-panel figures omit panel tags.
"""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt

STYLE_RC = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "STIX Two Text", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 12.0,
    "axes.labelsize": 12.5,
    "axes.titlesize": 13.5,
    "axes.titleweight": "bold",
    "axes.titlepad": 5.0,
    "axes.linewidth": 0.85,
    "xtick.labelsize": 11.0,
    "ytick.labelsize": 11.0,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.minor.width": 0.55,
    "ytick.minor.width": 0.55,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.fontsize": 10.5,
    "legend.frameon": False,
    "figure.labelsize": 12.5,
    "lines.linewidth": 1.5,
    "lines.markersize": 5.0,
    "grid.linewidth": 0.6,
    "grid.alpha": 0.25,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "savefig.pad_inches": 0.04,
}


def apply_style() -> None:
    """Apply the unified manuscript matplotlib rcParams."""
    matplotlib.rcParams.update(STYLE_RC)


def panel_label(ax: plt.Axes, letter: str, pad: float = 5.0) -> None:
    """Set a bold, left-aligned subplot label '(a)', '(b)', etc., with no title text."""
    ax.set_title(
        f"({letter})",
        loc="left",
        fontweight="bold",
        fontsize=STYLE_RC["axes.titlesize"],
        pad=pad,
    )
