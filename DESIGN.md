# bspf: Design & Architecture

A modular C++20 implementation of B-spline + Fourier (BSPF) calculus on uniform
1–4D grids (`bspf::uniform`) and harmonically enriched modal spectral elements
on curved 2D domains (`bspf::sem`), built on a shared zero-FFTW foundation
(`bspf::core`). License: GPL-3.0-or-later.

---

## 1. Layered Architecture

The codebase under `cpp/` is split into three libraries with strict dependency
boundaries:

1. **`bspf::core`** (Eigen3 + `std::thread`, optional CBLAS):
   - Common dense/complex matrix and C-ordered N-D `Field`/`FieldView` types (`core/types.hpp`).
   - Clamped B-spline basis evaluation and derivatives (`core/bspline.hpp`).
   - Gauss–Legendre and Gauss–Lobatto–Legendre quadrature (`core/quadrature.hpp`).
   - Cubic/spline curves and Coons transfinite mappings in 2D (`core/geometry.hpp`).
   - Internal work-stealing/batched thread pool (`src/core/parallel.hpp`).
   - `TensorDiagonalizer` (`core/tensor_solver.hpp`): 1–4D Lynch–Rice–Thomas
     separable fast diagonalization for `(alpha * I - sum_a beta_a * D2_a) u = rhs`
     with real or complex coefficients, shared by both `bspf::uniform` and `bspf::sem`.
2. **`bspf::uniform`** (`bspf::core` + FFTW3, optional `libfftw3f`):
   - Uniform-grid 1D `Line` and compiled linear `Op` (`uniform/line.hpp`, `uniform/op.hpp`).
   - 1–4D tensor `Grid` with cached operators, in-place `differentiate_into` /
     `integrate_into`, and native accumulating `laplacian` (`uniform/grid.hpp`).
   - Energy-stable `GalerkinLine` and `Grid::weak_laplacian` (`uniform/galerkin_line.hpp`).
   - Direct `DirichletHelmholtzSolver` backed by `core::TensorDiagonalizer` (`uniform/solver.hpp`).
   - Deformed single-patch `MappedGrid2D` and ghost-coupled `MultiPatch2D`
     (`uniform/mapped.hpp`, `uniform/multipatch.hpp`).
3. **`bspf::sem`** (`bspf::core` only — no FFTW or Boost):
   - 1D `ModalAxis` on `[0, 1]` enriching `P_7` with `(n - 8) / 2` harmonic
     pairs of period `T` (default `1.5`), using orthogonalized Legendre
     remainders (GLL nodes via spherical Bessel) or greedy symmetric Chebyshev
     nodes (via cylindrical Bessel) (`sem/axis.hpp`).
   - `CurvedPatch`: curved quadrilateral element with physical evaluation,
     gradients, quadrature, outward unit normals, and reusable
     `SumFactorizedStiffness` (`sem/patch.hpp`).
   - `BoxHelmholtzSolver`: separable 1–3D rectangular Poisson/Helmholtz solver
     with per-face Dirichlet/Neumann BCs and real/complex wavenumbers (`sem/solver.hpp`).
   - `CurvedPoissonSolver`: single-patch curved Dirichlet Poisson solver
     combining `TensorDiagonalizer`, FP32 Chebyshev-6 smoothing, and FP64 PCG
     with residual refresh & defect correction (`sem/curved_poisson.hpp`).
   - `ConformingMesh`: conforming multi-element curved 2D mesh supporting
     parallel sum-factorized matrix-free `(alpha M + beta K)` application and
     Low-Order Refined (LOR) Q1-on-GLL sparse `CSRMatrix` assembly (`sem/mesh.hpp`).
   - `MultiElementSolver`: parallel element-wise static condensation (Schur
     complement onto the skeleton trace + sparse direct LU) for
     `-Delta p - k^2 p = f` with arbitrary Dirichlet, Neumann, or pure-Neumann
     BCs (`sem/multi_element.hpp`).

---

## 2. Uniform-Grid BSPF (`bspf::uniform`)

### 2.1 The 1D Spline/Fourier Split

On a uniform grid `x_0 < ... < x_{N-1}`, a non-periodic field is split as
`f = B c + r`:

* `B` holds clamped B-splines of degree `d` (default `d = 7`, open knots with
  optional tanh clustering or user knots).
* `c` solves `min ||W^{1/2}(B c - f)||^2 + lam ||c||^2` subject to `C c = g`,
  where `C` evaluates derivatives `0..q-1` at both ends and `g` are endpoint
  jets, estimated by a linear map `J` of the boundary samples (9-point
  one-sided finite differences by default, or a regularized local Chebyshev fit)
  unless supplied explicitly. The KKT system is equilibrated prior to LU
  factorization.
* `r` is treated as periodic with period `N dx`, with frequencies in standard
  FFT order (even-`N` Nyquist negative), keeping the real part of the sum.

For purely periodic grids (`Line::periodic`), the spline fit is skipped and the
operator reduces to a direct periodic Fourier map.

### 2.2 Compile Once, Apply Preserving the Split

Every uniform BSPF operation is an affine linear map in the samples and given
jets. `Line` compiles each query into an immutable `Op`:

* `derivative(k, correction)`
* `evaluate(points, k, correction)`
* `quadrature()` / `quadrature(a, b)`
* `primitive(order)`
* `jets()`

Applying an `Op` preserves the spline/Fourier split:

```text
c = K (2 B^T W f) + G g      (fit; g = J f unless given)
r = f - B c                  (smooth periodic remainder)
R = rfft(r)                  (optional float32 mixed-precision FFT via fftwf)
y = S c + irfft(m R) + L Re(E R)
```

* `S`: the op's spline rows.
* `m`: half-spectrum multiplier, `(i omega)^k / N` for derivatives and
  `1 / (i omega)^k` for primitives.
* `E`: fixed half-spectrum rows for off-grid point evaluation, definite
  integrals, or primitive integration constants.
* `L`: lifts rows of `E` onto the grid (identity for points and integrals).

Because `omega^k` multiplies only the smooth remainder `r`, the split path
avoids the catastrophic cancellation of a fused dense matrix `A = S F + M (I - B F)`
at high derivative orders. `Op::matrix()` materializes `A` on demand when an
explicit matrix is required.

### 2.3 Memory Traffic, Workspaces, and Concurrency

* `B`, `B^(k)`, and `2 B^T W` are banded (`degree + 1` nonzeros per row) and
  applied via banded gathers.
* Lines are processed in cache-local blocks (~8K samples) in sample-major
  row-major workspaces. Once the fit consumes a gathered block, the same buffer
  holds `r` and then the inverse FFT output, leaving caller inputs read-only.
* Call-local workspaces are reused across blocks, spectral groups, and axis
  slabs. `Op` stores no mutable scratch, so concurrent calls sharing an `Op` are
  thread-safe.
* FFTW plans are stored in a bounded process-wide cache keyed by batch size and
  layout; planning takes a mutex while execution on caller buffers is lock-free.
* `apply_along_pair` fuses two derivative orders along the same axis (sharing
  the fit and forward FFT).
* `Grid::laplacian` / `laplacian_into` writes the first second partial into the
  output and accumulates remaining axes directly from kernel blocks, avoiding
  full-field temporaries.

### 2.4 Energy-Stable Galerkin Laplacian

Collocation `derivative(2)` with Dirichlet clamping can produce complex
eigenvalues for high-order endpoint jets (fine for diffusion, unstable for
waves). `GalerkinLine` and `Grid::weak_laplacian` use the Galerkin weak form on
the same BSPF cardinal basis: `M = int phi_i phi_j`, `K = int phi_i' phi_j'`,
so `W = -M_II^{-1} K_II` is similar to a symmetric negative-definite matrix with
a strictly real spectrum for any endpoint jets.

* Setup evaluates matrix-free quadrature products `Phi^T W Phi u` using banded
  spline blocks and shifted-FFT circulant maps.
* The interior mass matrix is represented in low-rank Woodbury form
  `dx (I + U S U^T)` via a randomized eigensolver; `W = (D_strong)_I + P Q^T`
  uses a low-rank correction found by randomized SVD.
* Dirichlet boundary values enter through `E u = u_I + M_II^{-1} M_IB u_B`.
* `DirichletHelmholtzSolver` diagonalizes the 1D weak operators and solves
  1–4D Dirichlet Poisson/Helmholtz problems via `core::TensorDiagonalizer`.

---

## 3. Harmonically Enriched Spectral Elements (`bspf::sem`)

`bspf::sem` constructs stable nodal bases for the harmonically enriched space

```text
X_T = P_7 + span{ cos(2*pi*j*xi / T), sin(2*pi*j*xi / T) : j = 1, ..., m }
```

on `[0, 1]` with `n = 8 + 2m` nodes and period `T > 1` (default `T = 1.5`).
The theoretical nodal lifting theorem (Theorem 1) is machine-checked in Lean 4
under [`docs/lean/`](docs/lean/).

* **Orthogonalized Legendre Remainders (OLR / GLL nodes)**: expands harmonics
  analytically in Legendre polynomials via spherical Bessel functions (no Boost
  dependency), subtracts the `P_7` projection, and constructs well-conditioned
  nodal cardinal functions on GLL nodes so conforming multi-element meshes share
  edge and vertex DOFs directly.
* **Symmetric Chebyshev nodes**: for high-order single-patch solves
  (`CurvedPoissonSolver`), uses greedy parity-optimal symmetric nodes in a
  Chebyshev basis via cylindrical Bessel functions.
* **Curved & Multi-Element Solvers**:
  - `CurvedPatch` precomputes metric tensors `G_ss, G_st, G_tt` at quadrature
    points and applies element stiffness/mass sum-factorized in `O(n^3)` time.
  - `ConformingMesh` supports parallel matrix-free global operator evaluation
    and assembles a spectrally equivalent Low-Order Refined (LOR) Q1-on-GLL
    sparse `CSRMatrix` (~9 nonzeros/row) directly consumable by external AMG or
    sparse direct solvers.
  - `MultiElementSolver` eliminates element interiors in parallel via static
    condensation and solves the reduced skeleton trace system with sparse LU.

---

## 4. Layout & Validation

```text
cpp/
  include/bspf/{core,uniform,sem}/   Public C++20 headers
  src/{core,uniform,sem}/            Implementations
  tests/
    core/                            test_core_{bspline,quadrature,geometry,tensor_solver}
    uniform/                         test_uniform_{line,galerkin,grid,solver,mapped}
    sem/                             test_sem_{axis,patch,mesh,box_solver,curved_poisson,multi_element}
    integration/                     test_cross_backend
  bench/
    bench_bspf.cpp                   Uniform-grid derivative throughput benchmark
docs/
  lean/                              Lean 4 / Mathlib proof of Theorem 1
  paper/CMAME2027/                   Manuscript datasets, scripts, and figure scripts
```

All C++ unit tests are registered with CTest under labels `core`, `uniform`,
`sem`, and `integration`:

```sh
cmake -S . -B build
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```
