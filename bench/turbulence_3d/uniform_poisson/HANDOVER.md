# Handover — uniform-node BSPF on the curved 3D pressure benchmark

**The strongest result for the paper is the explicit acoustic stability limit.** At 177³, uniform BSPF permits a 12.6× larger leapfrog timestep than global Chebyshev–Galerkin. At 257³ the ratio reaches 18.3×. For a standalone Poisson solve at relative RMS pressure error below 10⁻⁸, optimized Chebyshev was faster on both manufactured fields. The open question is which solver advances an acoustic solution to a prescribed physical time and accuracy at lower GPU cost.

## Solver and comparison conditions

The production configuration uses a curved Q2 hexahedron, Neumann walls, a physical zero-mean pressure gauge, and N uniformly spaced reference nodes per axis. BSPF uses a degree-nine pressure spline, eight endpoint matching conditions, a 12-sample endpoint fit, and a degree-24 metric representation. The default degree-nine load spline reconstructs the mapped forcing from the original uniform samples. Span moments integrate it against the pressure basis without extra forcing samples or Gaussian quadrature points. The two separate manufactured solutions are an oblique plane wave and a signed mixture of 400 Gaussians (seed 400). Both supply analytic pressure references. [Solver](poisson_moments.py) · [Moment assembly](span_moments.py) · [Benchmark and reproduction instructions](README.md)

### Poisson accuracy and GPU cost

The paired single-A100 sweep used 29 grids from 33³ to 257³. Both optimized solvers use mixed-precision corrections with an FP64 residual check. Pressure error is relative nodal RMS after evaluating on common uniform nodes and aligning physical means. The table gives the fastest measured case below 10⁻⁸ for each timer. Warm time is the median of three solves with the load and operator ready. First-pressure time includes setup, load assembly, solve and return of pressure to the host. [Paired time-to-accuracy table](results/optimized_degree9/paired_chebyshev/time_to_accuracy.csv) · [Accuracy versus warm time](results/optimized_degree9/paired_chebyshev/accuracy_wall_time.png)

| MMS | Optimized BSPF warm | Optimized Chebyshev warm | BSPF first pressure | Chebyshev first pressure |
|---|---:|---:|---:|---:|
| Plane wave | 0.0337 s at 81³ | 0.00820 s at 41³ | 0.396 s at 81³ | 0.192 s at 49³ |
| Gaussian mixture | 1.031 s at 225³ | 0.316 s at 177³ | 3.052 s at 225³ | 1.268 s at 177³ |

In the earlier four-solver sweep, degree-eight MFEM reached 10⁻⁸ for the wave. Its Gaussian error and the order-eight FC-Gram errors on both fields stayed above that threshold over the measured grids. The four-solver report excludes nekRS. Use the paired optimized measurements above for the current BSPF–Chebyshev comparison. [Four-solver sweep](results/five_gpu_degree9/time_to_accuracy.csv)

### What limits Gaussian accuracy

At 177³, holding the stiffness matrix and pressure gauge fixed isolated the dominant error in the **volume load**. The native relative RMS error was 1.53024 × 10⁻⁷. Replacing only the face load with a quadrature reference gave 1.53026 × 10⁻⁷. Replacing only the volume load gave 2.53101 × 10⁻⁹, a 60.5× reduction. Replacing both gave the same error to the displayed precision. The reference used 16 and 22 Gauss points per refined span as an independent diagnostic. [Load-substitution plot](results/load_substitution/gaussian_177.png) · [Reference-volume record](results/load_substitution/reference_volume_q22/BSPF/177-gaussian.json)

The uniform-sample experiments compared spline degrees and endpoint treatments, local polynomials, Fourier fits and kernel fits. The best tested Gaussian reconstruction changed with resolution. These choices were identified after measuring the error against the MMS.

| Grid | Default degree-nine relative RMS | Lowest measured uniform relative RMS | Volume spline degree |
|---|---:|---:|---:|
| 97³ | 1.04 × 10⁻³ | 2.79 × 10⁻⁵ | 5 |
| 177³ | 1.53 × 10⁻⁷ | 9.65 × 10⁻⁸ | 7 |
| 257³ | 1.49 × 10⁻⁹ | 1.09 × 10⁻⁹ | 11 |

Keep degree nine as the general default. At 177³, degree seven improved Gaussian accuracy by 1.59× but increased the wave error from 1.04 × 10⁻¹² to 8.24 × 10⁻¹¹. A deployable adaptive choice would need a criterion based on the available forcing samples. [All uniform reconstructions](results/uniform_volume/comparison.csv)

Keep the optimized dense operator for the full metric refresh. At 177³ the experimental Fourier–Toeplitz operator agreed in pressure to 1.64 × 10⁻¹², but increased the Gaussian warm solve from 0.432 s to 1.471 s. [Dense record](results/fourier_metric/dense/BSPF/177-gaussian.json) · [Fourier record](results/fourier_metric/structured/BSPF/177-gaussian.json)

### Explicit acoustic timestep

For unit sound speed and reflecting walls, the semidiscrete equation is M p″ + K p = 0. The leapfrog stability limit is Δt = 2/√λₘₐₓ, where K v = λ M v. The uniform measurement used the production pressure stiffness and consistent physical mass in FP64. The Chebyshev values come from the archived spectra on the same curved geometry. [GPU estimator](uniform_acoustics.py) · [Verified measurements](results/uniform_acoustics/comparison.csv) · [Stability plot](results/uniform_acoustics/stability.png)

| Grid | Uniform BSPF critical Δt | Chebyshev critical Δt | BSPF / Chebyshev |
|---|---:|---:|---:|
| 33³ | 4.024 × 10⁻³ | 1.622 × 10⁻³ | 2.48× |
| 97³ | 1.335 × 10⁻³ | 1.911 × 10⁻⁴ | 6.99× |
| 177³ | 7.275 × 10⁻⁴ | 5.762 × 10⁻⁵ | 12.63× |
| 257³ | 4.999 × 10⁻⁴ | 2.737 × 10⁻⁵ | 18.26× |

Across these four grids, fits against h = 1/(N−1) gave exponents 1.00 for uniform BSPF and 1.96 for Chebyshev. Independent random starts reproduced the BSPF critical steps within 4.2 × 10⁻¹¹ relative difference. At 33³ the limiting mode stayed bounded for 120 actual leapfrog steps at 99% of the estimated limit and grew by 2.7 × 10¹⁴ at 101%. [Direct timestep check](results/uniform_acoustics/33.json)

The earlier **boundary-clustered BSPF** gave a timestep ratio of only 1.16× at 177³. The archived forced Gaussian march of 35.3 s for BSPF versus 72.2 s for Chebyshev belongs to that earlier formulation and used different grids. The uniform-node results above establish a stability margin at matched grid size. They do not establish an end-to-end transient speedup at matched error. [Earlier acoustic spectra](../acoustics/stability.csv) · [Earlier forced marches](../acoustics/standing.csv)

## Next experiment for the paper

Run the forced standing-wave and Gaussian acoustic MMS with the current uniform operator and optimized Chebyshev to the same final physical time. For each solver, sweep the grid and timestep under its measured stability limit, score the same final-time physical L² pressure error, and report the least GPU wall time that meets each tolerance. Record the accepted grid, timestep, step count, setup time and march time. This comparison will show when the larger stable step saves work and when temporal accuracy requires smaller steps for both solvers.
