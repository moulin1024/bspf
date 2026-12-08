# bspf

C++20 B-spline + Fourier (BSPF) numerical calculus and harmonically enriched
spectral-element solvers. License: GPL-3.0-or-later.

The library is organized under [`cpp/`](cpp/) into three modular CMake targets
(plus the aggregate `bspf::bspf` target):

- **`bspf::core`** — Clamped B-splines, Gauss/GLL quadrature, 2D spline and
  Coons-patch geometry, internal thread pool, and the shared 1–4D separable
  `TensorDiagonalizer` (Lynch–Rice–Thomas). Requires only Eigen3 and `Threads`
  (zero FFTW, zero Boost).
- **`bspf::uniform`** — Uniform-grid 1–4D FFT-BSPF differentiation,
  interpolation, integration, primitives, energy-stable Galerkin Laplacians,
  direct `DirichletHelmholtzSolver`, and 2D mapped / multi-patch grids
  (`MappedGrid2D`, `MultiPatch2D`). Requires FFTW3 (optional `libfftw3f` for
  mixed-precision FFTs).
- **`bspf::sem`** — Modal-harmonic spectral-element BSPF (`ModalAxis` with GLL
  or symmetric nodes), curved quadrilateral patches (`CurvedPatch`), separable
  `BoxHelmholtzSolver`, single-patch `CurvedPoissonSolver`, conforming
  multi-element matrix-free operators & LOR Q1-on-GLL CSR assembly
  (`ConformingMesh`), and static-condensation `MultiElementSolver`. Requires
  only `bspf::core` (zero FFTW, zero Boost).

See [DESIGN.md](DESIGN.md) for the mathematical construction, memory layout,
and solver architecture.

## Build & Test

Dependencies: a C++20 compiler, CMake >= 3.20, Eigen3, and FFTW3 (only when
`BSPF_BUILD_UNIFORM=ON`). An optimized CBLAS (OpenBLAS or Apple Accelerate) is
used automatically if found.

```sh
cmake -S . -B build
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

### CMake Options

| Option | Default | Description |
|---|---:|---|
| `BSPF_TESTS` | `ON` | Build the modular C++ unit tests and `bench_bspf` |
| `BSPF_BUILD_UNIFORM` | `ON` | Build `bspf::uniform` (requires FFTW3) |
| `BSPF_BUILD_SEM` | `ON` | Build `bspf::sem` (no FFTW3 or Boost required) |
| `BSPF_BLAS` | `ON` | Link CBLAS `dgemm` (OpenBLAS / Accelerate) when available |
| `BSPF_NATIVE` | `ON` | Compile with `-march=native` / `-mcpu=native` |
| `BSPF_SANITIZERS` | `OFF` | Enable ASan + UBSan (disables native flag) |

Run a specific test subset by CTest label (`core`, `uniform`, `sem`,
`integration`):

```sh
ctest --test-dir build -L sem --output-on-failure
```

Run the uniform-grid throughput benchmark:

```sh
./build/cpp/bench_bspf
./build/cpp/bench_bspf --4d
```

## Quick Start

### Uniform-Grid Calculus (`bspf::uniform`)

```cpp
#include "bspf/uniform/grid.hpp"
#include "bspf/uniform/solver.hpp"

using namespace bspf::uniform;

Vector x = Vector::LinSpaced(65, -0.3, 1.7);
Line line(x);                              // default: degree 7, 9-pt FD endpoints
Op d1 = line.derivative(1);                // compile once, apply many times
Matrix df = d1(f);                         // f: (N, batch) column-major
Matrix vals = line.evaluate(points)(f);    // (P, batch)
double area = line.quadrature(a, b)(f)(0, 0);

// 1-4D tensor grids (C-ordered fields with optional trailing component axes)
Grid grid({Line(x), Line(y), Line(z)});
Field uxy = differentiate(grid, u.view(), {1, 1, 0});
Field prim = integrate(grid, u.view(), {1, 0, 1});
Field lap = grid.laplacian(u.view());

// Fast direct Dirichlet Poisson / Helmholtz solver
DirichletHelmholtzSolver solver(grid);
Field sol = solver.solve(rhs.view(), /*alpha=*/0.0, /*beta=*/1.0);
```

To use the regularized Chebyshev endpoint estimator instead of the default
9-point one-sided finite-difference stencil:

```cpp
LineOptions opts;
opts.endpoint_method = EndpointMethod::Chebyshev;
opts.constraint_order = 4;
opts.boundary_points = 16;
opts.chebyshev_modes = 12;
Line cheb_line(x, opts);
```

For periodic domains without spline endpoints, use `Line::periodic(x)`.

### Harmonically Enriched Spectral Elements (`bspf::sem`)

```cpp
#include "bspf/sem/mesh.hpp"
#include "bspf/sem/multi_element.hpp"
#include "bspf/sem/solver.hpp"

using namespace bspf::sem;

// Separable 1D-3D box Helmholtz solver with per-face Dirichlet/Neumann BCs
BoxHelmholtzSolver box({
    {ModalAxis(24), /*length=*/1.0, BoundaryCondition::Dirichlet, BoundaryCondition::Dirichlet},
    {ModalAxis(24), /*length=*/1.0, BoundaryCondition::Dirichlet, BoundaryCondition::Neumann},
});
Matrix u = box.solve_2d(f_quad, /*alpha=*/0.0, /*beta=*/1.0);

// Conforming multi-element curved 2D mesh: matrix-free operator + LOR CSR
ConformingMesh mesh(/*n=*/16, elements, dirichlet_nodes);
Vector y = mesh.apply_free(x_free, /*alpha=*/0.0, /*beta=*/1.0);
CSRMatrix lor = mesh.assemble_lor_csr(/*alpha=*/0.0, /*beta=*/1.0);

// Direct static-condensation multi-element Helmholtz solver (-Delta p - k^2 p = f)
MultiElementSolver me(/*n=*/16, elements, dirichlet_nodes, /*k=*/{4.0, 0.0});
MultiElementSolution sol = me.solve(loads, dirichlet_values);
```

## Repository Layout

```text
CMakeLists.txt              Top-level CMake entry point (adds cpp/)
cpp/
  CMakeLists.txt            Library targets, CTest unit tests, and bench_bspf
  include/bspf/
    core/                   Shared types, B-splines, quadrature, geometry, TensorDiagonalizer
    uniform/                Uniform-grid FFT-BSPF lines, grids, Galerkin, mapped/multipatch
    sem/                    ModalAxis, CurvedPatch, Box/Curved/MultiElement solvers, ConformingMesh
  src/{core,uniform,sem}/   Implementations
  tests/                    Modular unit tests (core, uniform, sem, integration)
  bench/                    Native C++ derivative throughput benchmark (bench_bspf)
docs/
  lean/                     Lean 4 formalization of the nodal lifting theorem (Theorem 1)
  paper/CMAME2027/          Reproducibility datasets, comparison scripts, and plotting scripts
DESIGN.md                   Architecture and algorithmic design notes
```

## Research Artifacts

- **Lean 4 formalization** ([docs/lean/README.md](docs/lean/README.md)):
  Machine-checked proof of Theorem 1 (nodal lifting theorem) in Lean 4 / Mathlib.
- **CMAME 2027 reproducibility package** ([docs/paper/CMAME2027/README.md](docs/paper/CMAME2027/README.md)):
  Benchmark datasets, standalone comparison scripts, and plotting scripts for
  all manuscript and supplementary figures.
