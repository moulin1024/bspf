# Lean 4 formalization of Theorem 1 (nodal lifting theorem)

Machine-checked proof of Theorem 1 of

> M. Lin, D. Li, X. Bai, S. Chen, *Stable harmonically enriched spectral elements for high-fidelity simulation*.

- Toolchain: Lean `v4.28.0`, Mathlib `v4.28.0` (see `lean-toolchain`, `lakefile.toml`).
- Main file: `OLRLifting/Theorem1.lean`; the combined statement is `OLR.theorem1`.
- No `sorry`; `#print axioms OLR.theorem1` reports only `propext`, `Classical.choice`, `Quot.sound`.

Location in the repository: `docs/lean`. The supplementary material (Section S1) follows this
formalization step by step; Lemma S1–S4 and Corollary S1 there correspond to `trig_zero`,
`rolle_finset`/`rolle_iter`, `iteratedDeriv_F`, `core` and `linearIndependent_gen`.

## Build

```bash
lake exe cache get   # download prebuilt Mathlib
lake build
```

## Correspondence with the paper

| Paper | Lean |
|---|---|
| `P_d` | `OLR.Pspace d` (span of `x ↦ x^k`, `k ≤ d`) |
| `span{cos ω_j ξ, sin ω_j ξ}` | `OLR.Hspace T m` (index `j : Fin m` stands for harmonic `j+1`) |
| `X_T` | `OLR.XT T d m = Pspace d ⊔ Hspace T m` |
| `E_n` | `OLR.evalAt ξ` |
| `L_T`, `L_SEM` | `OLR.lift (XT T d m) ξ _`, `OLR.lift (Pspace (d+2m)) ξ _` |
| `C_T` | `OLR.liftDiff ξ hT hξ hξI` |
| (a) `X_T ∩ P_{n-1} = P_d` | `OLR.part_a` |
| (b) `E_n` invertible on `X_T` | `OLR.part_b` |
| (c) `E_n C_T = 0`, `ker C_T = E_n(P_d)`, `rank C_T = 2m` | `OLR.part_c` |

Hypotheses: `1 < T`, nodes `ξ : Fin (d+1+2m) → ℝ` strictly increasing with values in `[0,1]`.
Functions are modelled as elements of `ℝ → ℝ`.

## Proof route

1. `trig_zero`: for `T > 1`, a trigonometric polynomial of degree `≤ m` with more than `2m`
   zeros in `[0,1]` vanishes (substitution `z = exp(2πiξ/T)`, injective on `[0,1]`).
2. `rolle_finset`, `rolle_iter`: iterated Rolle on finite sets of zeros.
3. `iteratedDeriv_F`: derivatives preserve the shape `polynomial + harmonics`, with
   `A'² + B'² = ω^{2k}(A² + B²)` for each harmonic pair.
4. `core`: vanishing at `n` distinct nodes forces all coefficients to vanish; this gives
   (b) and the dimension count `dim X_T = n`.
5. (a) by differentiating `n` times and applying `trig_zero`; (c) by linear algebra and
   rank–nullity.
