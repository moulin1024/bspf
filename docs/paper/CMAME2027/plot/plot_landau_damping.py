"""Section 4.2 figure: Landau damping standing electric-field mode (Fig. 10)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import root
from scipy.signal import find_peaks
from scipy.special import wofz

from plot_style import apply_style

apply_style()
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIGURES = ROOT / "figures"


def dispersion_root(k: float = 0.5) -> tuple[float, float]:
    def residual(z):
        w = z[0] + 1j * z[1]
        zeta = w / (np.sqrt(2.0) * k)
        val = 1.0 + (1.0 + 1j * np.sqrt(np.pi) * zeta * wofz(zeta)) / (k * k)
        return [val.real, val.imag]

    sol = root(residual, [1.41566, -0.15336], tol=1e-14)
    assert sol.success
    return float(sol.x[0]), float(sol.x[1])


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    arr = np.loadtxt(DATA / "landau-standing-mode.csv", delimiter=",", skiprows=1)
    time, e_sem, e_bspf = arr[:, 0], arr[:, 1], arr[:, 2]

    _, gamma = dispersion_root()
    amplitude = np.abs(e_bspf / e_bspf[0])
    peaks = find_peaks(amplitude)[0]
    peaks = peaks[(time[peaks] >= 6) & (time[peaks] <= 26)]
    intercept = float(np.mean(np.log(amplitude[peaks]) - gamma * time[peaks]))
    mask = (time >= 6) & (time <= 26)

    fig, ax = plt.subplots(figsize=(6.4, 3.4), layout="constrained")
    ax.semilogy(time, amplitude, color="#196697", lw=1.25, label="BSPF")
    ax.semilogy(
        time[::5], np.abs(e_sem[::5] / e_sem[0]),
        "s", ms=3.5, mfc="none", mew=0.8, color="#ab581e", label="SEM",
    )
    ax.semilogy(
        time[mask], np.exp(intercept + gamma * time[mask]),
        "--", lw=1.25, color="#242424", label=rf"Linear slope $\gamma={gamma:.5f}$",
    )
    ax.set(xlabel=r"Time, $\omega_p t$", ylabel=r"$|E_{33}(t)|/|E_{33}(0)|$", xlim=(0, 26))
    ax.legend()
    ax.grid(axis="y")
    fig.savefig(FIGURES / "landau-damping.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
