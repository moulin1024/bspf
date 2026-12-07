# Reproducibility Package — CMAME 2027 Manuscript

**Title:** *Stable nodal bases for harmonically enriched polynomial spaces via orthogonalized Legendre remainders*  
**Authors:** Mou Lin, Dongan Li, Shengli Chen  
**Repository:** https://github.com/moulin1024/bspf

This directory contains all benchmark datasets, ad-hoc comparison scripts (kept separate from the core `cpp/` BSPF library), and standalone plotting scripts required to reproduce every figure and table in the manuscript and supplementary material.

## Directory Layout

- `data/` — Benchmark CSVs, JSON summaries, and compact `.npz` field/contour snapshots for all figures and tables.
- `scripts/` — Ad-hoc comparison benchmarks and ablation scripts:
  - `basin_cpp_benchmark.cpp` — Standalone C++ single-thread Section 4.1 curved-basin Helmholtz benchmark comparing `bspf::sem::MultiElementSolver` (from `cpp/`) against equally optimized ad-hoc C++ `SEM` and single-pair `TB` (`TB-1pair`) static-condensation solvers.
  - `multifrequency_ablation.py`, `tail_conditioning.py`, `check_same_space.py`, `annular_mms.py`, `cardinal_check.py` — High-precision (`mpmath`) basis-conditioning and Section 2–3.1 ablation scripts.
  - `square_stabilized.py` — Section 3.2 stabilized TB comparison on the unit square.
  - `same_space_calgo.m` — Octave/MATLAB driver invoking Speleers' Algorithm 1020 (`CALGO1020_SRC`).
  - `benchmark_shelf_fitted.py` — Supplement S4 frozen-vorticity face-flux replay benchmark.
- `plot/` — Standalone Python plotting scripts sharing `plot_style.py` (`STIXGeneral` + STIX math, bold left-aligned `(a)`/`(b)` panel tags).

## Quick Reproduction of All Figures

Requires Python 3 with `numpy`, `scipy`, `pandas`, `matplotlib`, and `mpmath`:

```bash
cd docs/paper/CMAME2027/plot
python3 plot_all.py
```

All 16 data-driven figures are written to `docs/paper/CMAME2027/figures/` (Fig. 3 is a TikZ schematic in the LaTeX manuscript).

## Figure & Table Mapping

| Manuscript item | Plotting script | Data file(s) |
|---|---|---|
| Fig. 1 (`tb-endpoint-conditioning.pdf`) | `plot/plot_tb_endpoint_condition.py` | `data/multifrequency-ablation.csv` |
| Fig. 2 (`bspf-verification.pdf`) | `plot/plot_tb_endpoint_condition.py` | `data/multifrequency-ablation.csv`, `data/tail-conditioning.csv` |
| Table 1 (tail & nodal conditioning) | `scripts/tail_conditioning.py` | `data/tail-conditioning.csv` |
| Fig. 4 (`same-space.pdf`) | `plot/plot_same_space.py` | `data/multifrequency-ablation.csv` |
| Fig. 5 (`square-dirichlet-combined.pdf`) | `plot/plot_square_dirichlet.py` | `data/square-matched.csv` |
| Fig. 6 (`square-stabilized.pdf`) | `plot/plot_square_stabilized.py` | `data/square-matched.csv`, `data/square-stabilized.csv` |
| Fig. 7 (`five-hole-preview.png`) | `plot/plot_five_hole_preview.py` | `data/five-hole-preview.npz` |
| Fig. 8 (`pressure_convergence.pdf`) & Table S1 | `plot/plot_five_hole_comparison.py` | `data/five-hole-matched*.csv`, `data/five-hole-stabilized.csv` |
| Fig. 9 (`curved-basin-acoustics.pdf`) | `plot/plot_basin_acoustics.py` | `data/basin-refinement.csv`, `data/basin-refinement-timing.csv`, `data/basin-fields.npz` |
| Fig. 10 (`landau-damping.pdf`) | `plot/plot_landau_damping.py` | `data/landau-standing-mode.csv` |
| Fig. 11 (`reflecting-landau.pdf`) | `plot/plot_landau_three_spaces.py` | `data/landau-three-spaces-refined.csv` |
| Fig. 12 (`landau-velocity-slice.pdf`) | `plot/plot_landau_velocity_slice.py` | `data/landau-velocity-slice.npz` |
| Fig. 13 (`shelf-wave-field-cpp-ab2-bspf385.pdf`) | `plot/plot_shelf_cpp_ab2.py` | `data/shelf-wave-fields.npz` |
| Fig. 14 (`shelf-interface-cpp-ab2-mitgcm-rollover.pdf`) | `plot/plot_shelf_cpp_ab2.py` | `data/shelf-mitgcm-rollover-1800s.npz` |
| Fig. S1 (`basin-refinement.pdf`) | `plot/plot_basin_refinement.py` | `data/basin-refinement.csv` |
| Fig. S2 (`landau-spatial-cost.pdf`) | `plot/plot_landau_spatial_cost.py` | `data/landau-spatial-cost.json` |
| Fig. S3 (`shelf-fitted-replay.pdf`) | `plot/plot_shelf_fitted.py` | `data/shelf-three-methods.csv` |

## Building the Ad-Hoc C++ Curved-Basin Benchmark

From the repository root (after building `build_release` with `cmake -S . -B build_release -DCMAKE_BUILD_TYPE=Release && cmake --build build_release`):

```bash
c++ -O3 -std=c++20 -DNDEBUG -Icpp/include -I/opt/homebrew/include/eigen3 \
    docs/paper/CMAME2027/scripts/basin_cpp_benchmark.cpp \
    build_release/cpp/libbspf_sem.a build_release/cpp/libbspf_core.a \
    -framework Accelerate -o /tmp/basin_cpp_benchmark
```
