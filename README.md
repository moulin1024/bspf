# bspf

C++20 BSPF (B-spline plus Fourier) calculus on uniform 1-4D rectangular grids,
with mapped and conforming multipatch grids in 2D: differentiation,
interpolation, integration and primitives on tensor grids, and physical
derivatives on mapped grids. Dependencies are
Eigen and FFTW, plus an optional thin nanobind module. GPL-3.0-or-later.

The C++ library and namespace are `bspf`; the Python bindings are imported as
`bspf_cpp`. Operators preserve the spline/Fourier split during evaluation.
The native Laplacian accumulates directly into one output, and each application
reuses its private buffers across blocks and slabs.

See [DESIGN.md](DESIGN.md) for construction, accuracy, and measured performance.

## Build

```sh
brew install eigen fftw            # or your package manager
python -m pip install nanobind     # only for the Python module
cmake -S . -B build -DPython_EXECUTABLE=$(which python)
cmake --build build -j
ctest --test-dir build             # C++ checks
```

The module is written to `python/bspf_cpp/_core*.so`, so `PYTHONPATH=python`
makes `import bspf_cpp` work. Options: `-DBSPF_PYTHON=OFF`, `-DBSPF_TESTS=OFF`,
`-DBSPF_NATIVE=OFF` (disable `-march/-mcpu=native`).

## C++

```cpp
#include "bspf/grid.hpp"

bspf::Line line(x);
bspf::Op d1 = line.derivative(1);          // compile once
bspf::Matrix df = d1(f);                   // f: (N, m) column-major
bspf::Matrix v = line.evaluate(points)(f); // (P, m)
double area = line.quadrature(a, b)(f)(0, 0);

bspf::Grid grid({bspf::Line(x), bspf::Line(y), bspf::Line(z)});
bspf::Field u = ...;                       // C-ordered (nx, ny, nz, *batch)
bspf::Field uxy = grid.partial(u.view(), {1, 1, 0});
bspf::Field total = grid.integrate(u.view());
bspf::Field lap = grid.laplacian(u.view());
```

### Native CPU derivatives

Use one order per spatial axis on a uniform tensor grid. A zero skips that axis.
Each active axis applies the requested spline derivative and Fourier multiplier
directly. The grid caches the compiled operators. Trailing dimensions represent
independent components and are retained in the output.

```cpp
bspf::Grid grid4({bspf::Line(x), bspf::Line(y), bspf::Line(z), bspf::Line(w)});
// u has shape (nx, ny, nz, nw) or (nx, ny, nz, nw, components).
auto d4w = bspf::differentiate(grid4, u.view(), {0, 0, 0, 4});
std::vector<double> output(u.data.size());
bspf::differentiate_into(grid4, u.view(), {2, 1, 0, 1}, output);
```

`differentiate_into` also accepts the input's own buffer for in-place use.
Mixed derivatives keep their intermediate values in the output buffer.
Eigen handles the dense products and FFTW runs the batched real transforms.

```sh
cmake -S . -B build-cpu -DBSPF_PYTHON=OFF
cmake --build build-cpu --parallel
ctest --test-dir build-cpu --output-on-failure
./build-cpu/bench_bspf --4d
```

### Native CPU primitives

`bspf::integrate` returns the sampled primitive on the original tensor grid.
An axis order of zero skips that axis. For order `k` from 1 through 4, the
primitive and its first `k-1` derivatives vanish at the axis's left endpoint.
`integrate_into` accepts a reusable output buffer or the input buffer itself.
The box integral `grid.integrate(u.view())` returns a definite integral per component.

```cpp
std::vector<int> orders{2, 0, 1, 1};
auto primitive = bspf::integrate(grid4, u.view(), orders);
auto recovered = bspf::differentiate(grid4, primitive.view(), orders);
bspf::integrate_into(grid4, u.view(), orders, output);
```

The Python equivalents are `grid.primitive(u, orders)` and
`grid.partial(primitive, orders)`. Differentiating a sampled primitive fits a
new BSPF representation. Recovery accuracy depends on the mesh, endpoint
estimator, and derivative order. The default line uses degree 7, four endpoint constraints per end (values and
the first three derivatives), and up to nine samples per finite-difference
window. The uniform fit uses at most 32 basis functions at this degree. It
keeps about two samples per coefficient on smaller grids, subject to the
minimum basis size for the degree and constraints. Explicit line options
override these defaults. To reproduce the earlier uniform line, set degree 5,
`constraint_order=4`, `boundary_points=5`, and `n_basis=min(24, n)`.

For `sin(3*x) + exp(x/2)` on [-0.3, 1.7], the previous 65-point defaults
gave a relative maximum error of 3.99e-9 in the fourth primitive. Taking the
fourth derivative of the analytic primitive gave 5.69e-2, with the largest
error at the left endpoint. Supplying the analytic endpoint values and first
three derivatives to the same differentiator reduced that error to 2.21e-3.
Run `./build-cpu/test_integrate` to reproduce this diagnostic and the
default-grid refinement test. The table gives
`max(abs(D^k I^k f - f)) / max(abs(f))`, including both endpoints.

| Samples | k = 1 | k = 2 | k = 3 | k = 4 |
|---:|---:|---:|---:|---:|
| 33 | 6.91e-8 | 2.05e-6 | 3.44e-5 | 3.95e-4 |
| 65 | 2.84e-10 | 1.40e-8 | 5.64e-7 | 1.12e-5 |
| 129 | 5.72e-13 | 2.11e-10 | 6.73e-9 | 4.80e-7 |
| 257 | 1.51e-12 | 1.16e-9 | 2.36e-7 | 5.07e-6 |

The fourth primitive itself reaches about 1e-15 relative error at 129 and
257 samples. At 257 samples the fourth-order recovery error rises to 5.07e-6.
An alternating one-ulp perturbation of the sampled analytic primitive at
that resolution gives a fourth derivative of relative magnitude 1.41e-5.

### Choosing an endpoint estimator

Keep the default **9-point one-sided finite difference** for general use,
especially for third- and fourth-order integral–derivative round trips on
noisy data. The **16-point, 12-mode
Chebyshev fit** is useful for direct derivatives of smooth, well-resolved
fields, including fields with sample noise. For primitives alone the two gave
similar errors once input noise dominated. Both methods use the same uniform
grid, degree-7 spline and Fourier operators.

```cpp
#include "bspf/grid.hpp"

bspf::Vector x = bspf::Vector::LinSpaced(65, -0.3, 1.7);
bspf::Line fd(x);                         // default, up to 9 samples per end
bspf::LineOptions options;
options.endpoint_method = bspf::EndpointMethod::Chebyshev;
options.constraint_order = 4;             // value and first three derivatives
options.boundary_points = 16;             // needs at least 16 samples on this axis
options.chebyshev_modes = 12;
bspf::Line cheb(x, options);
```

In Python the equivalent is `bc.Line(x, endpoint_method="chebyshev",
constraint_order=4, boundary_points=16, chebyshev_modes=12)`. Set all four
options to reproduce this comparison.

**Accuracy.** The benchmark uses `sin(3*x) + exp(x/2)` on `[-0.3, 1.7]`,
33, 65, 129 and 257 uniform samples, and orders 1–4. The table shows fourth-order
relative maximum errors over the whole grid, including both endpoints. Each
entry gives **finite difference / Chebyshev**. For nonzero noise the entries
are medians over 256 paired Gaussian noise realizations, with standard
deviation σ times the peak clean signal. The derivative and left-anchored
primitive are compared with their analytic references, and the round trip
with the original clean field.

| Samples | Relative noise σ | Direct derivative | Primitive | Round trip |
|---:|---:|---:|---:|---:|
| 65 | 0 | 2.60e-5 / 8.77e-7 | 1.81e-13 / 1.03e-14 | 1.12e-5 / 3.80e-7 |
| 65 | 1e-8 | 2.43e-1 / 1.46e-1 | 2.72e-9 / 2.48e-9 | 1.12e-5 / 5.60e-7 |
| 129 | 1e-6 | 284 / 179 | 2.22e-7 / 1.98e-7 | 1.65e-5 / 3.57e-5 |

At 129 samples and σ = 1e-6, Chebyshev reduced the median direct derivative
error at every order. The fourth derivative was still dominated by noise
with either method. Finite differences gave smaller third- and fourth-order
round-trip errors at that setting. For the full sweep (clean data and six
noise levels from 1e-12 to 1e-2), run
`PYTHONPATH=python python bench/compare_noisy_endpoints.py`.

**CPU cost.** Each `Line` precomputes its endpoint weights. With four
constraints per end, an application copies the endpoint values and evaluates
six dot products per line, each on 9 or 16 centered samples. Counting each
multiply, add and subtract once gives 120 versus 218 floating-point operations
for both ends combined. Chebyshev thus adds 98 operations per line on each
active axis for any order from 1 to 4. A round trip pays this cost twice.

| Additional Chebyshev time with a reused operator | One line | Batch of 256 lines |
|---|---:|---:|
| Direct derivative | +2.2% | +1.0% |
| Primitive | +2.4% | +1.1% |

These are local single-threaded Release timings of the full operator with
preallocated output, reported as the median paired overhead across the four
grid sizes and four orders above. One-time `Line` construction at 65 samples
took 80.6 µs for finite differences and 87.1 µs for Chebyshev.

## Python

```python
import numpy as np
import bspf_cpp as bc

line = bc.Line(x)                           # default finite-difference endpoints
d1 = line.derivative(1)                     # Op; d1.matrix is the dense (N, N) operator
df = d1(f, axis=1)                          # any axis of a float64 array
df = d1(f, axis=0, jets=g)                  # given endpoint jets, 2q along that axis
values = line.evaluate(t, derivative=0)(f)
integral = line.quadrature(a, b)(f)[0]

grid = bc.Grid.uniform((x, y))
grid.partial(u, (1, 0)); grid.laplacian(u); grid.gradient(u)
grid.interpolate(u, (xs, ys)); grid.integrate(u, bounds=[(0, 0.5), (0, 1)])
```

For time-dependent problems with Dirichlet walls, `grid.weak_laplacian(u,
wall_values)` is the energy-stable (Galerkin) Laplacian on the same BSPF trial
space: its spectrum is real for any endpoint jets, so wave schemes stay stable.
`wall_values` are the result's values on the walls (for example the boundary
data's time derivative); see DESIGN.md.

Jets are ordered left `f, f', ..., f^(q-1)`, then right. Evaluation points and
integration bounds outside the grid raise `ValueError` when the op is built.

For nonlinear Galerkin PDEs, the structured quadrature and mass kernels are
also available directly:

```python
gal = bc.GalerkinLine(line, quadrature_order=8)  # default: 16
points, weights = gal.quadrature_points, gal.quadrature_weights
uq = gal.evaluate(u)                        # u: (N, batch)
uxq = gal.evaluate(u, derivative=1)
load = gal.project(flux, derivative=1)       # Phi_x.T @ (weights * flux)
du = gal.solve_mass(load)                   # full mass, (N, batch)
du_inner = gal.solve_mass(load[1:-1], interior=True)
```

Quadrature rows are compact and not necessarily sorted. Evaluation uses shifted
FFTs plus spline corrections; projection is its weighted adjoint. The full
mass inverse uses the existing low-rank interior inverse and a 2x2 wall Schur
solve. The products and inverses use the selected quadrature order; check
quadrature convergence for nonlinear fluxes. The compressible
[`shock_tube_1d.py`](examples/pde/shock_tube_1d.py) example uses these kernels
by default and retains `--backend dense` for validation.

## Mapped and multipatch differentiation

`MappedGrid2D(bottom, right, top, left, shape, **options)` builds a transfinite
map from four `SplineCurve` boundaries. Fields have shape `(n_xi, n_eta, *batch)`.
`partial(f, (ox, oy))`, `gradient(f)` and `laplacian(f)` return physical
derivatives. First and second derivatives use analytic map metrics and direct
reference derivatives. The grid exposes `x`, `y`, `jacobian`, and first map
derivatives. Optional `dist_xi`, `dist_eta` (or per-edge `dist_*`) Bernstein
distributions control node placement; `correction=(cx, cy)` adds an interior
Bernstein correction that vanishes on every edge.

`MultiPatch2D(patches, interfaces, overlap=8, stencil=12)` joins complete faces.
Each interface is `((patch, axis, side), (patch, axis, side), reverse)`;
`periodic=` accepts the same tuples with an additional `(dx, dy)` translation.
Fields and results are lists, one array per patch. Interface-crossing lines
use neighbour samples interpolated onto ghost points. `overlap=0` selects
one-sided patch derivatives. Shared results are averaged by default;
`partial(fields, orders, average_shared=False)` preserves the separate traces
for inspection with `shared_jump`. Ghosts remain within the assembled patches;
physical boundary lines remain one-sided. See the runnable
[mapped](examples/basic/diff_mapped_2d.py) and
[multipatch](examples/basic/diff_multipatch_2d.py) examples.

For high-order endpoint fits, `constraint_order`, `chebyshev_modes` and
`boundary_points` are independent controls. Increasing the mode count without
enough endpoint samples can amplify rounding error. A tested configuration
for smooth mapped first derivatives is:

```python
options = dict(degree=9, n_basis=18, lam=1e-6, constraint_order=9,
               endpoint_method="chebyshev", chebyshev_modes=16,
               boundary_points=24, chebyshev_alpha=1e-12)
line = bc.Line(np.linspace(0, 1, 129), **options)
```

Use a refinement study for each field and map; these settings are not an
accuracy guarantee or a change to the library defaults. The local
rectangle/cylinder studies used 16, 24 and 32 endpoint samples at line sizes
65, 129 and 257, respectively. Their analytic AAA/lightning geometry and
patch-wise BSPF/Fourier operators are a separate research implementation,
not the ghost-overlap `MultiPatch2D` algorithm.

## Examples

[`examples/`](examples/README.md) has runnable scripts on pybspf's benchmark
fields: 1D differentiation, integration and interpolation, 2D partials and 3D
vector calculus, plus time-dependent heat and wave equations with
non-periodic Dirichlet walls (`examples/pde`). Start with `PYTHONPATH=python python examples/basic/diff_1d.py`.

## Tests and benchmarks

The release consists of `include/`, `src/`, `python/`, `tests/`, `examples/`
and the small `bench/` microbenchmarks. Local research under `experimental/`,
case data under `benchmarks/` and `vki_ls89/`, and `writing-block.md` are
Git-ignored and are not dependencies of the library, examples or tests.
AAA/lightning meshing, triangular residual prototypes and Nektar comparisons
remain local experiments; their results are not release performance guarantees.

The tests include parity with pybspf and 40-digit accuracy checks, plus
large batches, explicit jets, read-only inputs, concurrent calls, the
energy-stable Galerkin Laplacian (exact products, real spectrum, wave energy)
and execution of every example. Mapped and multipatch tests cover geometry,
physical derivatives, interface orientation, overlap and periodic topology.


```sh
python -m pip install numpy pytest mpmath matplotlib
# Full parity suite also needs JAX and the separate pybspf reference package.
PYTHONPATH=python:/path/to/pybspf/src python -m pytest tests/python
./build/bench_bspf                                    # ns per sample, both layouts
PYTHONPATH=python:/path/to/pybspf/src python bench/bench_vs_pybspf.py
PYTHONPATH=python python bench/bench_3d.py bench/results/3d.json
```

Without the optional JAX/pybspf reference, run the standalone suite with:

```sh
PYTHONPATH=python python -m pytest tests/python --ignore=tests/python/test_parity.py --ignore=tests/python/test_accuracy.py
```

For a viscous time-stepping stiffness diagnostic:

```sh
PYTHONPATH=python python bench/bench_viscous_stiffness.py --nu 0.01 --json viscous_stiffness.json --plot viscous_stiffness.png
```

This measures homogeneous-Dirichlet diffusion spectra on [0,1] for BSPF
Galerkin, FFT Chebyshev collocation, and Chebyshev Galerkin. The latter uses
exact polynomial mass/stiffness integration, so the comparison checks both
collocation and weak Chebyshev formulations. Dense matrices are used only for
the eigenvalue diagnostic. BSPF uses the tested Galerkin configuration with
degree 9, 18 spline basis functions, constraint order 4, 16 endpoint samples,
12 Chebyshev endpoint modes and lam=1e-6; full settings are saved in JSON.

At 257 nodes, nu=0.01, the RK4 negative-real-axis eigenvalue limits are
3.893e-4 (BSPF), 3.423e-7 (Chebyshev collocation), and 6.252e-7 (Chebyshev
Galerkin). This demonstrates reduced diffusion stiffness at equal node counts,
not equal-error efficiency, a measured time-stepping speedup, or a validated
compressible shock-tube solver. The diagnostic checks stable spectra and the
first Dirichlet eigenvalue, and reports a sine-mode differentiation error.
Full viscous-flow comparisons must additionally resolve the same physical
layers, check nonlinear stability/conservation/positivity, and include implicit
or IMEX Chebyshev time stepping when making broader efficiency claims.
