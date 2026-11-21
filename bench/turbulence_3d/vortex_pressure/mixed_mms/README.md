# Mixed manufactured pressure on a curved box

With physical position X, set W(X) = sin(2π(3X₁ − 2X₂ + 4X₃) + 0.37).
The local field H is the seed-400 mixture of 400 signed isotropic Gaussians
with 80 components at each width 1/64, 1/32, 1/16, 1/8 and 1/4.
The exact pressure is W + αH − C. The two components have equal centered
physical RMS, and C is the physical volume mean of W + αH.
The coefficient archive contains all centers, widths, amplitudes, the
wavevector, phase, amplitude multiplier, mean, and Q2 geometry amplitudes.

For each Gaussian value h with center c and width σ, its contribution
to −ΔH is h(3/σ² − |X−c|²/σ⁴). The wave contributes |k|² W.
The outward flux on each curved face is n·∇(W + αH).
The Galerkin drivers integrate the scalar volume and boundary loads
separately and remove the discrete constant compatibility defect.
FC-Gram uses the strong volume equation and mapped normal-derivative
rows. Each solver's compatibility correction is recorded in results.json.
The pressure error is relative physical L² against the manufactured
formula evaluated directly on common, independent quadrature grids.
Numerical and exact pressures use the same physical volume-mean-zero gauge.

From the repository root on Leonardo, run the pressure sweep's Slurm
script with PRESSURE_MMS=1, first with argument calibrate and then once
per method (BSPF, Chebyshev, MFEM, nekRS, FC-Gram). Use audit.slurm
with this output directory and the five job directories. Run plot_sweep.py
on the output directory to produce the figure and CSV.

The global Galerkin methods share the same overintegrated Gauss load rule.
The degree-eight MFEM load uses 11 Gauss points per element axis and the
degree-eight nekRS load uses the native GLL rule. FC-Gram samples on its
uniform collocation grid. Consequently the errors compare complete
discretizations, including how each represents the narrow Gaussian loads.
