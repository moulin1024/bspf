# Pressure forcing from 400 Gaussian vortices

The scalar pressure problem uses the instantaneous nonlinear acceleration of
a prescribed incompressible velocity snapshot in the existing curved Q2 box.
Velocity, derivatives and density are in nondimensional physical coordinates.

Let r=(X−c)/ℓ. Each eddy contributes U(e×r) exp(−|r|²/2) to velocity.
The coefficient file stores the physical centers c, widths ℓ, unit axes e,
and fitted signed amplitudes U. All gradients are summed before evaluating
the unit-density source for −Δp: f = tr(G²), with G[i,j] = ∂v_i/∂X_j.
This retains interactions between eddies. The vector (v·∇)v is Gv.
The outward flux g=−n·Gv makes the net normal acceleration after pressure
correction zero. This choice defines a projection problem; a wall-bounded
viscous flow would need its own momentum boundary data. Use volume mean
pressure zero to fix the Neumann gauge.

The five amplitude multipliers fit the trace of the velocity covariance
and five second-order velocity-increment bins of the existing plane-wave
velocity. The fit and validation use different point pairs on this same
realization. These within-realization statistics do not establish ensemble
isotropy or a temporal energy cascade.

Run `sbatch bench/turbulence_3d/vortex_pressure/run.slurm` from the repository
root after generating the seed-400 400-component coefficient file.
The output directory is `bench/turbulence_3d/evidence/vortex_pressure_400`.
For off-grid evaluation, read `eddies` from `vortices.npz` and call
`generate.load(physical_points, eddies)` (NumPy), or use
`generate.kernel_sampler(eddies)` (CuPy, output channels velocity x/y/z,
unit-density pressure load, convective acceleration x/y/z, velocity divergence).
The HDF5 volume fields are samples on 129 equally spaced reference nodes per
axis; volume integrals require the geometry Jacobian. Each Neumann face is
stored as an outward normal derivative with its two reference axes in the
dataset attributes. The flux compatibility audit uses independent
Gauss quadrature. Render the preview with `plot.py OUTPUT_DIRECTORY`.

## Mean-zero pressure convergence sweep

The canonical output for each grid is `pressure.npy`, a tensor of nodal
values in z, y, x order. The normalization is the physical integral of
pressure divided by volume, using the same physical Q2 Jacobian for all
solvers. The six-by-six-by-six geometry determinant interpolation in
`gauge.py` is exact for this triquadratic map. A separate physical Gauss
integration checks the saved mean and evaluates errors. No reference
pressure or pressure boundary trace enters a solve.

For natural Neumann Galerkin discretizations the right-hand side is
`−∫ (v·∇)v · ∇test dV`. Integration by parts gives the volume source and
all six specified outward fluxes and preserves discrete compatibility with
the constant test function. BSPF and Chebyshev use the same CUDA tensor
weak form. The reference uses independent continuous piecewise polynomial
elements with higher-order quadrature. MFEM uses degree-eight elements,
host gradient-load assembly and libCEED GPU stiffness with LOR AMG. Its
internal one-DOF pin selects a representative before the physical mean is
removed. nekRS uses its degree-eight CUDA all-Neumann operator and local
GLL weak loads. FC-Gram uses the degree-eight Fourier continuation with
50 padding points, strong-form interior collocation, mapped normal fluxes
on boundary nodes, and selects the z, then y, then x face at intersections.
Its bordered discrete equations solve for the uniform interior source
correction required for compatibility. The size of that correction, in
source units, is recorded per resolution. The reported algebraic residual
for FC-Gram refers to this augmented system.

Submit `sweep.slurm METHOD` for each of BSPF, Chebyshev, MFEM, nekRS and
FC-Gram and `sweep.slurm Reference` for the reference refinements. Rebuild
the MFEM adapter after enabling the Neumann load path. Use
`audit.slurm OUTPUT_DIRECTORY JOB_DIRECTORIES...` to audit the fields.

## Two separate manufactured pressure tests

Both tests solve −Δp = f with analytic outward flux ∂p/∂n on all six
faces of the same curved box. Each exact pressure has zero physical
volume mean and centered RMS approximately 0.70711. The two fields sum
to the mixed manufactured pressure.

* **Oblique plane wave.** Set W = sin(2π(3X₁ − 2X₂ + 4X₃) + 0.37) in
  physical coordinates. The exact pressure is W − ⟨W⟩ and f = 116π² W.
* **Gaussian mixture.** Let hⱼ = Aⱼ exp(−|X−cⱼ|²/(2σⱼ²)) and H = Σⱼ hⱼ.
  The pressure is α(H − ⟨H⟩) with α = 0.4267076752905548. The source is
  α Σⱼ hⱼ(3/σⱼ² − |X−cⱼ|²/σⱼ⁴). The fixed seed-400 realization has
  80 signed components at each width 1/64, 1/32, 1/16, 1/8 and 1/4.
  The coefficient archive is linked from the Gaussian case definition.

From the repository root, submit the five-method sweep separately with
`sbatch --export=ALL,PRESSURE_MMS=wave bench/turbulence_3d/vortex_pressure/sweep.slurm all`
and again with `PRESSURE_MMS=gaussian`. Audit each job with
`audit.slurm OUTPUT_DIRECTORY JOB_DIRECTORY`, then run
`plot_sweep.py OUTPUT_DIRECTORY`. The wave_mms and gaussian_mms
directories contain the corresponding definitions and convergence results.

### Matched 17–257 sweep

Both manufactured fields use the same 31 grids, with N = 8e + 1 nodes
per axis for e = 2 through 32. On Leonardo, submit from the repo root:

```bash
d=bench/turbulence_3d/vortex_pressure
out="$PWD/bench/turbulence_3d/evidence/pressure_matched31"
sbatch "$d/matched.slurm" "$out"
```

The array skips saved cases and writes a mean-zero pressure and solver
diagnostics for each field, method, and resolution. After all 310 cases
are present, audit and plot each field:

```bash
for field in wave_mms gaussian_mms; do
    sbatch --wait --qos=boost_qos_lprod --time=01:00:00 "$d/audit.slurm" --matched "$d/$field" "$out/$field"
    python "$d/plot_sweep.py" "$d/$field"
done
```

At each N, all five pressures are evaluated against the analytic pressure
on the same two independent tensor Gauss grids. The quadrature panels
align with the finite element boundaries. The results record the Gauss
order per panel and number of panels per axis for each audit. The CSV
and figure use the finer of the two audits.
