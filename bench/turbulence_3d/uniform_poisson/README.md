# Uniform-sample curved pressure–Poisson pilot

Both exact pressures, the curved Q2 box, the scalar volume load, the six
Neumann fluxes, and the physical zero-mean gauge come from vortex_pressure.
The unknowns are pressure samples at x_i=i/(N−1) on each reference axis.
A helper links the original C++ bspf::Line and evaluates its native cardinal
functions and first derivatives. These enter the existing FP64 CUDA weak
form. The first two options are the library default and the degree-nine,
order-six Chebyshev endpoint estimator from examples/pde/wave_2d.py.
The third retains that order-six endpoint estimator and uses max(9, (N−1)/8)
uniform spline spans instead of nine fixed spans. Each span contains eight
solution intervals on sufficiently fine grids. Both Chebyshev configurations are also run with constraint_order=8, matching
the value and derivatives one through seven. The spline degree, sample
window, Chebyshev modes, regularization and quadrature are identical in
each order-six/order-eight pair. All five configurations
use ungraded knots and estimate endpoint derivatives from samples.

For the Neumann nullspace we reconstruct a line as its arithmetic sample
mean plus the original reconstruction of the mean-free samples; this
preserves constants exactly even with regularization. JSON diagnostics
include the native constant defects before this correction. Assembly uses
Gauss panels aligned with the simple spline knots and the reported gauge
subtracts the numerical physical mean. Two separate error rules (18 and 24 Gauss points on each of 16 panels)
evaluate the analytic pressure directly. At 65 and 257 the solves are
repeated with four additional Gauss points per assembly panel.

On Leonardo, build from the repository root with GCC 12.2, FFTW 3.3.10
and Eigen headers:

```sh
module load gcc/12.2.0 fftw/3.3.10--gcc--12.2.0-spack0.22
eigen_dir=$(ls -d /leonardo/prod/spack/7.3/install/linux-icelake/eigen-*/include/eigen3 | head -1)
fftw_dir=$(dirname "$(dirname "$(command -v fftw-wisdom)")")
mkdir -p .toolchains/leonardo/build/uniform-poisson
g++ -std=c++20 -O2 -Iinclude -I"$eigen_dir" -I"$fftw_dir/include" \
  bench/turbulence_3d/uniform_poisson/axis.cpp src/{fft,bspline,endpoints,line,op}.cpp \
  -L"$fftw_dir/lib" -Wl,-rpath,"$fftw_dir/lib" -lfftw3 \
  -o .toolchains/leonardo/build/uniform-poisson/axis
sbatch bench/turbulence_3d/uniform_poisson/run.slurm
```

After all five jobs finish, run report.py to create comparison.csv and convergence.pdf.
The dashed curves use existing benchmark results at the same seven resolutions.

If the native evaluation matrix at the uniform sample coordinates differs
from the identity by more than 5e-7 in any entry after constant correction,
the case records its cardinality defect and the error column is left blank.

## Gaussian error diagnosis

In the same GPU environment, run `projection.py refined` and
`projection.py refined8` to estimate the physical L²-best error at N=177
and 257 independently of the Poisson solve. The diagnostic uses the
consistent curved mass matrix, four extra assembly Gauss points per
panel, and the two independent pressure audit rules. For the narrower
endpoint-window control, run `pilot.py N refined12pt --extra 4` at
each of those resolutions. This uses the refined order-six configuration
with 12 endpoint samples and the same 12 Chebyshev modes.

For the selected order-six, 12-point endpoint window, submit
`sbatch bench/turbulence_3d/uniform_poisson/window12.slurm` from the repository
root. It uses 31 uniform resolutions (17 through 257 by eight) and four extra
assembly Gauss points per spline panel throughout. Run `plot_window12.py`
to render both pressure-error curves and export their data in `results/refined12pt/`.

## Order-eight endpoint regularization study

In the same GPU environment, run `sbatch bench/turbulence_3d/uniform_poisson/order8.slurm`
to compare endpoint widths, mode counts, Chebyshev penalties and spline penalties
at 65, 129, 177 and 257 uniform nodes per axis. Rebuild the C++ axis helper
with the command above first. The four arguments to `pilot.py --fit` are
the sample count, Chebyshev mode count, endpoint penalty α and spline
coefficient penalty λ. All these runs retain eight endpoint constraints and
degree-nine splines. Optional `--end-subspans 4` splits each of the two
outermost spline spans on each side into four equal pieces, adding 12 spline
knots per axis. The uniform solution nodes and number of pressure unknowns stay
the same. Assembly integrates each small span separately.

For example, reproduce the 12-sample, 12-mode zero-spline-penalty case with

```sh
d=bench/turbulence_3d/uniform_poisson
"$BSPF_TOOLCHAIN_ROOT/python/bin/python" "$d/pilot.py" 257 refined8 \
  --extra 4 --fit 12 12 1e-12 0 --end-subspans 4 --fine-audit
```

The fine audit evaluates the same numerical pressure on two independent
composite Gauss grids of 768 and 1024 points per axis. For small meshes a
zero spline penalty requires at least as many samples as spline coefficients.
The localized configuration above was tested from 65 points per axis.
`order8_check.slurm` runs the fine audits and cross-resolution comparisons;
`plot_order8.py` summarizes the available solves in `results/order8_study`.

The CSV includes the dimensionless endpoint gain ‖h⁷D₇‖₂, computed from
the Chebyshev QR fit on the local sample coordinates. It quantifies the
sensitivity of the supplied seventh derivative to endpoint sample noise.
In the convergence figure, markers use the 1024-point error audit wherever
available and the 384-point audit at other resolutions. Increasing the fit
to 14 modes on 14 points with four boundary subdivisions and λ=0 failed the
existing PCG residual check on the 65-point Gaussian case.

## Uniform integration of the curved pressure weak form

`integrate_uniform.py N FIT FACTOR [ORDER]` uses the same rule in the volume,
on each Neumann face, and in the compatibility projection. `FIT` is
`compact` (order eight with eight samples and eight modes) or `local`
(12 samples, 12 modes, four end subdivisions, zero spline penalty).
With `FACTOR=0`, the benchmark integrates the nodal integrand with the
native line quadrature weights, including the constant correction used by
the pressure reconstruction. A positive factor uses the Euler–Maclaurin
endpoint weights from the existing uniform FFT prototype with
`FACTOR*(N-1)+1` equally spaced integration points. The corrected rule
defaults to order ten. Point values and their derivatives use the same
cardinal matrices as the Gauss comparison. Each solve is audited on two
independent uniform grids against the exact pressure with a physical
zero-mean gauge. The saved diagnostics also give the smallest eigenvalues
of the one-dimensional mass and stiffness matrices.

Rebuild the axis helper before submitting `integrate_uniform.slurm` and
`integrate_large.slurm`. Large grids apply the tensor products in slabs,
using the analytic Jacobian of the same curved box; each fit also repeats
one small dense-assembly case in slabs. Run `report_uniform_integration.py`
after both arrays finish. A negative mass eigenvalue or a materially negative
stiffness eigenvalue is recorded as an indefinite rule. A failed true
residual check is recorded separately from pressure accuracy.

## Product integration from the original uniform nodes

`poisson_moments.py N METRIC_DEGREE LOAD_DEGREE` is the coefficient-space
curved Neumann experiment. Every sample of the geometry, forcing and face
flux is on the original tensor grid. The pressure basis is the localized
order-eight fit with 12 endpoint samples. First export the native coefficient
map by rebuilding the C++ axis helper. Use the GPU and Python environment
above and submit `spline_load.slurm` for the four odd load degrees from 9 to 15.
For example, run `poisson_moments.py 257 20 9` for the degree-9 source
experiment. Degree zero selects the native BSPF reconstruction for the load.

On each knot span the spline has finite Legendre coefficients. Fourier modes
of the remainder use their analytic spherical-Bessel Legendre coefficients.
Products are integrated by Legendre orthogonality. Coordinate multiplication
provides the moments of the polynomial metric factors. The curved metric is
least-squares fitted on the original uniform nodes and factored into tensor
trains. The mass, stiffness, volume load, face loads and pressure gauge all
use moment contractions. The mapped source and normal flux use independent
interpolating B-splines. Their cross-mass matrix against the pressure basis
uses the union of knot spans; knot subdivision requires no extra samples.

The primary error is relative RMS against the exact pressure sampled on the
original nodes, after aligning volume means. The additional volume norm compares
the numerical and sampled-exact BSPF reconstructions. Neither error metric
samples the continuous manufactured field between solution nodes. The
linear physical-pressure control, equation residual and recovered volume are
included in each results file. Optional fourth argument 1 accumulates the
weighted stiffness moments directly in mass-orthonormal coordinates.

Run `report_span.py` to plot the four-degree sweep and collect the measured errors.

## Fixed degree-nine GPU comparison

`poisson_moments.py N` selects eight matched endpoint values/derivatives
(value through derivative seven), a 12-sample Chebyshev jet, degree-nine
pressure and load splines, degree-24 metric representation, and direct
modal assembly. Knot-span polynomial coefficients are expanded about the
interior midpoint to resolve the correct piece even when knot sequences
differ by one floating-point unit. `check_span_load.py` verifies both
marginals of the load cross-mass matrix against independent integrals.

From the project root submit `five_gpu.slurm` in this directory. It
benchmarks both curved Neumann MMS fields on 29 shared grids, N=33..257
in increments of eight. The fixed unregularized fit has 30 spline
coefficients at the coarse end. MFEM uses (N−1)/8 elements
per axis with degree eight; FC-Gram uses d=8 and 25 continuation points
per side. Chebyshev–Galerkin uses one global tensor expansion.

For every method reconstruct the pressure on the same N³ **uniform
reference-coordinate** nodes. Align both pressure means by the same
Jacobian-weighted tensor trapezoidal rule there, and compute the relative
unweighted nodal RMS against the analytic MMS. This avoids scoring different
node distributions. Each case uses one Leonardo A100 in FP64 and records
three synchronized, warmed linear-solve wall times, starting each iteration
from the zero initial pressure. The operator, preconditioner and load
are ready when timing starts. The timer excludes build, input, audit, and
setup. Native MFEM includes its residual refinement in the solve time.
Each implementation retains its configured stopping criterion and checks
its final equation residual. BSPF load and stiffness moments use only the
original solution nodes for problem data.

Run `report_five_gpu.py` to produce convergence and accuracy–wall-time
plots and CSVs under `results/five_gpu_degree9/`. The accuracy–time plot
shows every measured grid; lines connect the nondominated cases. Threshold
times are the fastest measured cases below each tolerance with no interpolation.

A separate setup-inclusive accuracy–time plot charges a single pressure for
operator construction, mapped data/load preparation, linear solve and the
return of a host pressure. Measure the observed driver wall interval and
remove the three extra timed repetitions. Native adapters include their
required file I/O, process launches and export steps. Runtime compiler caches
may already be populated, so this is an implementation-level measurement,
not an empty-cache build benchmark. BSPF charges its full reusable setup to
each field; the common accuracy audit is outside both clocks.

## Accelerated degree-nine pressure solve on GPU

The default degree-nine, direct-modal configuration of `poisson_moments.py`
uses mixed-precision defect correction. A CUDA graph applies seven
preconditioned CG steps to a rank-two approximation of the mapped metric.
Each correction starts from zero. The graph uses single-precision buffers
and TF32-enabled cuBLAS contractions. Work arrays are padded to a multiple
of four. The physical grid and the spline load still contain exactly N
samples per axis.

The outer iteration accumulates pressure in FP64. It uses reduced metric
ranks for smaller corrections and recomputes the defect with the complete
metric on the third correction. The estimated modal stopping threshold is
2e-12. Every returned pressure is checked against the complete nodal FP64
equation with a relative residual limit of 8e-10. The solver can retry with
the original FP64 PCG, and records that fallback. The Python option
`strict=True` tightens the modal threshold to 2e-14.
`accelerated=False` selects the original FP64 implementation.

GPU setup applies all one-dimensional metric moment maps in batches.
The constant modal test function supplies the volume weights. Run
`check_gpu_moments.py 81 225` in the benchmark GPU environment to compare
the GPU assembly with the independent CPU span recurrence.

From the project root submit
`sbatch bench/turbulence_3d/uniform_poisson/fast_sweep.slurm`.
Each resolution runs original BSPF, optimized BSPF and global
Chebyshev–Galerkin on the same A100, rotating their order by resolution.
After completion run `report_fast.py` in the project Python environment.
The convergence plot, warm and setup-inclusive accuracy–time plots, raw
timing table and time-to-accuracy table are under
`results/optimized_degree9/paired/`. The first-pressure clock includes
geometry, setup, load, a solve and pressure return. The warm clock starts
with the operator and load ready. Both use the uniform-node pressure
audit and physical zero-mean alignment described above.

The paired A100 sweep covered 29 grids from 33³ through 257³. Optimized
BSPF had the lower median warm solve time on all 58 matched grid/field
pairs. At relative RMS below 1e-8, the fastest warm wave solves were
0.0335 s for BSPF and 0.0660 s for Chebyshev. On the Gaussian mixture
they were 1.033 s at 225³ for BSPF and 0.547 s at 177³ for Chebyshev.
Original BSPF took 9.213 s at 225³. All accelerated cases passed the
full nodal residual check without an FP64 retry.

## Paired optimized Chebyshev–Galerkin comparison

Submit `sbatch bench/turbulence_3d/uniform_poisson/fast_sweep.slurm --both-optimized`
and run `report_fast.py --both-optimized` after the array finishes. Outputs are
under `results/optimized_degree9/paired_chebyshev/`. Each grid pairs original
Chebyshev, optimized Chebyshev, and optimized BSPF on one A100. The optimized
Chebyshev solver retains its original Gauss rule, Neumann load, pressure
basis, and physical gauge. Its reduced metric operators use Gauss-weighted
modal moments. The FP32/TF32 rank-two correction graph and FP64 defect
schedule are shared with BSPF. The full refresh uses the original quadrature
metric, and acceptance uses the FP64 equation in nodal coordinates.
The original Galerkin driver also supports `accelerated=True` for either
single MMS. The paired driver charges full reusable setup to each field.

## Isolating volume and face errors at 177³

Submit `sbatch bench/turbulence_3d/uniform_poisson/load_substitution.slurm`
from the repository root. The job builds the Gaussian-test BSPF operator once
and substitutes volume and Neumann load vectors independently, before the
common compatibility projection. Only the diagnostic reference loads evaluate
the MMS at Gauss points. The two rules use 16 and 22 points on every refined
pressure knot span per axis. Volume integration streams four planes at a time.
Each case uses the production pressure gauge, FP64 nodal residual and common
uniform-node RMS audit. The driver also compares the two reference-order
pressure vectors. Records are in `results/load_substitution/`.

## Three-axis Fourier Toeplitz prototype

Submit `sbatch bench/turbulence_3d/uniform_poisson/fourier_probe.slurm` for
the 33³ and 177³ A100 comparisons. The complete metric refresh uses Toeplitz
convolution along all three axes and includes every tensor-train channel.
The seven-step inner correction graph and reduced-rank defect updates remain
those of the production solver, so the paired timings isolate the change to
the full refresh. Acceptance uses the independent original packed operator.

For each one-dimensional weighted Gram factor, the Fourier block has entries
indexed by the difference of signed mode numbers. Its first column follows
from the Legendre integral of an exponential via spherical Bessel functions.
The FFT embedding has at least 2N−1 entries. Padding adds coefficient
workspace only. Derivatives multiply trial and test modes by their signed
frequency factors. The remainder contains the spline–spline and both
spline–Fourier terms. If Q spans the row space of the modal spline fit,
this remainder C has the factorization
`Q (Qᵀ C) + [(I−Q Qᵀ) C Q] Qᵀ`. Setup extracts these factors from the
existing dense Gram tables and records their reconstruction defects.
This prototype tests application cost and still requires the dense setup.

The records in `results/fourier_metric/` contain synchronized warm solve times
for both implementations, plus three complete operator-application timings
per method, an independent random modal probe, and the pressure comparison.

## Uniform-node reconstruction of the volume forcing

The optional `volume_reconstruction=(label, build_matrix)` argument of
`poisson_moments.run` selects a one-dimensional cross-mass matrix for the
mapped volume sample array `det(J) * rhs`. Each entry integrates a pressure
test function times a forcing reconstruction function. Three tensor
contractions then assemble the volume load. The scalar forcing is evaluated
only at the original uniform grid nodes. All candidate methods use degree-nine
face reconstruction, the same stiffness, compatibility projection, and pressure gauge.

From the repository root, submit `bench/turbulence_3d/uniform_poisson/uniform_volume.slurm`
with `sbatch`. The default array compares the existing spline with two
local least-squares polynomial fits on grids of 97, 177, and 257 nodes per
axis. Repeat the submission with each batch-script argument below for the
remaining families.

| Argument | Volume reconstruction |
|---|---|
| `--order` | Ordinary interpolating splines of degree 5, 7, or 11 |
| `--cells` | Degree-19 local cardinal polynomials with boundary degrees 5, 7, or 9 |
| `--spline` | Degree-11 splines with endpoint derivatives from 7, 9, or 11 uniform samples |
| `--fourier` | Local Fourier fits on 40-sample windows with three frequency cutoffs |
| `--kernel` | Gaussian cardinal interpolation on 24-sample windows with a degree-six polynomial trend and three kernel widths |

Run `report_uniform_volume.py` after the arrays finish. The summary CSV lists
each candidate and field separately. The plot includes the previously measured
optimized Chebyshev solver and the independent Gaussian-volume quadrature
diagnostic at 177³. Warm solve timings exclude setup and load assembly.

## Explicit acoustic timestep of the uniform solver

Submit `uniform_acoustics.slurm` from the repository root using its repository-relative
path, then submit the same script with `--verify` after the first array finishes.
The full-grid FP64 Lanczos measurement uses the degree-nine pressure space,
degree-24 curved metric expansion, and consistent physical mass assembled from
the native span moments. Sound speed is one. Each solve checks the generalized
eigenpair residual. The verification array uses independent random starts.
At 33³ an actual leapfrog evolution of the limiting mode tests steps 1% above
and below the estimated stability boundary. `report_uniform_acoustics.py`
joins these measurements with the archived Chebyshev spectra on the same
curved domain and generates the stability plot and comparison CSV.
