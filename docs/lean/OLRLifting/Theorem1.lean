/-
Formal verification of Theorem 1 (nodal lifting theorem) of

  M. Lin, D. Li, X. Bai, S. Chen,
  "Stable harmonically enriched spectral elements for high-fidelity simulation".

Setting.  On the reference interval `I = [0,1]` the enriched space is
  `X_T = P_d ⊕ span{cos(ω_j ξ), sin(ω_j ξ)}_{j=1}^m`,  `ω_j = 2πj/T`,  `n = d + 1 + 2m`.
Functions are modelled as elements of `ℝ → ℝ`; the harmonic index `j : Fin m`
stands for the harmonic `j + 1`.

The proof follows Section S1 of the supplementary material step by step
(Lemmas S1–S4, Corollary S1, claims (a)–(c)).

Theorem 1.  Let `T > 1` and let `ξ_1 < ⋯ < ξ_n` be nodes in `I`.  Then
  (a) `X_T ∩ P_{n-1} = P_d`;
  (b) nodal evaluation `E_n : X_T → ℝⁿ` is bijective;
  (c) `C_T = L_T - L_SEM` satisfies `E_n C_T = 0`, `ker C_T = E_n(P_d)` and
      `rank C_T = 2m`.
-/
import Mathlib

open Polynomial Finset Set

noncomputable section

namespace OLR

/-! ## Definitions -/

/-- Angular frequency of the harmonic with index `j : Fin m`, i.e. `ω_{j+1} = 2π(j+1)/T`. -/
def ω (T : ℝ) (j : ℕ) : ℝ := 2 * Real.pi * ((j : ℝ) + 1) / T

/-- Polynomials of degree at most `d`, as functions on `ℝ`. -/
def Pspace (d : ℕ) : Submodule ℝ (ℝ → ℝ) :=
  Submodule.span ℝ (Set.range fun k : Fin (d + 1) => fun x : ℝ => x ^ (k : ℕ))

/-- The harmonic part `span{cos(ω_j ξ), sin(ω_j ξ)}_{j=1}^m`. -/
def Hspace (T : ℝ) (m : ℕ) : Submodule ℝ (ℝ → ℝ) :=
  Submodule.span ℝ
    (Set.range (fun j : Fin m => fun x : ℝ => Real.cos (ω T j * x)) ∪
      Set.range (fun j : Fin m => fun x : ℝ => Real.sin (ω T j * x)))

/-- The harmonically enriched space `X_T = P_d + H_m`. -/
def XT (T : ℝ) (d m : ℕ) : Submodule ℝ (ℝ → ℝ) := Pspace d ⊔ Hspace T m

/-- Nodal evaluation `E_n v = (v(ξ_1), …, v(ξ_n))`. -/
def evalAt {n : ℕ} (ξ : Fin n → ℝ) : (ℝ → ℝ) →ₗ[ℝ] (Fin n → ℝ) where
  toFun v a := v (ξ a)
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

/-- The nodal lifting into a subspace `V` on which nodal evaluation is bijective. -/
def lift {n : ℕ} (V : Submodule ℝ (ℝ → ℝ)) (ξ : Fin n → ℝ)
    (hb : Function.Bijective ((evalAt ξ).domRestrict V)) : (Fin n → ℝ) →ₗ[ℝ] (ℝ → ℝ) :=
  V.subtype ∘ₗ (LinearEquiv.ofBijective _ hb).symm.toLinearMap

/-- A generic element of `X_T`: polynomial part `q` and harmonic coefficients `A`, `B`. -/
def F (T : ℝ) (m : ℕ) (q : ℝ[X]) (A B : Fin m → ℝ) (x : ℝ) : ℝ :=
  q.eval x + ∑ j : Fin m, (A j * Real.cos (ω T j * x) + B j * Real.sin (ω T j * x))

/-! ## The nodal lifting -/

section Lift

variable {n : ℕ} {V : Submodule ℝ (ℝ → ℝ)} {ξ : Fin n → ℝ}
  (hb : Function.Bijective ((evalAt ξ).domRestrict V))

lemma lift_mem (y : Fin n → ℝ) : lift V ξ hb y ∈ V := by
  simp [lift]

lemma evalAt_lift (y : Fin n → ℝ) : evalAt ξ (lift V ξ hb y) = y := by
  have h := (LinearEquiv.ofBijective _ hb).apply_symm_apply y
  rw [LinearEquiv.ofBijective_apply, LinearMap.domRestrict_apply] at h
  unfold lift
  simp only [LinearMap.coe_comp, Function.comp_apply, Submodule.coe_subtype, LinearEquiv.coe_coe]
  exact h

lemma lift_unique (y : Fin n → ℝ) (u : ℝ → ℝ) (hu : u ∈ V) (hy : evalAt ξ u = y) :
    lift V ξ hb y = u := by
  have : (LinearEquiv.ofBijective _ hb).symm y = ⟨u, hu⟩ := by
    rw [LinearEquiv.symm_apply_eq, LinearEquiv.ofBijective_apply]
    simp [hy]
  simp [lift, this]

end Lift

/-! ## Basic facts about the frequencies and the generic element -/

lemma ω_pos {T : ℝ} (hT : 0 < T) (j : ℕ) : 0 < ω T j := by
  unfold ω; positivity

lemma F_C_zero {T : ℝ} {m : ℕ} (q : ℝ[X]) :
    F T m q 0 0 = fun x => q.eval x := by
  funext x; simp [F]

lemma hasDerivAt_F (T : ℝ) (m : ℕ) (q : ℝ[X]) (A B : Fin m → ℝ) (x : ℝ) :
    HasDerivAt (F T m q A B)
      (F T m (derivative q) (fun j => ω T j * B j) (fun j => -(ω T j * A j)) x) x := by
  unfold F
  apply HasDerivAt.add (q.hasDerivAt x)
  apply HasDerivAt.fun_sum
  intro j _
  have hc : HasDerivAt (fun y => Real.cos (ω T j * y))
      (-Real.sin (ω T j * x) * (ω T j)) x := by
    simpa using ((hasDerivAt_id x).const_mul (ω T j)).cos
  have hs : HasDerivAt (fun y => Real.sin (ω T j * y))
      (Real.cos (ω T j * x) * (ω T j)) x := by
    simpa using ((hasDerivAt_id x).const_mul (ω T j)).sin
  convert (hc.const_mul (A j)).add (hs.const_mul (B j)) using 1
  ring

lemma deriv_F (T : ℝ) (m : ℕ) (q : ℝ[X]) (A B : Fin m → ℝ) :
    deriv (F T m q A B)
      = F T m (derivative q) (fun j => ω T j * B j) (fun j => -(ω T j * A j)) :=
  funext fun x => (hasDerivAt_F T m q A B x).deriv

lemma differentiable_F (T : ℝ) (m : ℕ) (q : ℝ[X]) (A B : Fin m → ℝ) :
    Differentiable ℝ (F T m q A B) :=
  fun x => (hasDerivAt_F T m q A B x).differentiableAt

/-- **Lemma S3.**  Differentiating `k` times keeps the shape of `F`; the polynomial part is differentiated and
each harmonic pair is rotated and scaled by `ω_j^k`. -/
lemma iteratedDeriv_F (T : ℝ) (m : ℕ) (k : ℕ) :
    ∀ (q : ℝ[X]) (A B : Fin m → ℝ), ∃ A' B' : Fin m → ℝ,
      iteratedDeriv k (F T m q A B) = F T m (derivative^[k] q) A' B' ∧
      ∀ j, A' j ^ 2 + B' j ^ 2 = ω T j ^ (2 * k) * (A j ^ 2 + B j ^ 2) := by
  induction k with
  | zero =>
    intro q A B
    exact ⟨A, B, by simp, fun j => by simp⟩
  | succ k ih =>
    intro q A B
    obtain ⟨A', B', h, hn⟩ :=
      ih (derivative q) (fun j => ω T j * B j) (fun j => -(ω T j * A j))
    refine ⟨A', B', ?_, fun j => ?_⟩
    · rw [iteratedDeriv_succ', deriv_F, h, Function.iterate_succ_apply]
    · rw [hn j]; ring

/-! ## Rolle's theorem for finite sets of zeros -/

/-- **Lemma S2 (Rolle's theorem for finite sets of zeros), one step.** -/
lemma rolle_finset (f : ℝ → ℝ) (hf : Differentiable ℝ f) (s : Finset ℝ)
    (hs : ∀ x ∈ s, x ∈ Icc (0 : ℝ) 1) (hz : ∀ x ∈ s, f x = 0) :
    ∃ t : Finset ℝ, (∀ x ∈ t, x ∈ Icc (0 : ℝ) 1) ∧ (∀ x ∈ t, deriv f x = 0) ∧
      s.card ≤ t.card + 1 := by
  classical
  have key : ∀ p : ℝ × ℝ, ∃ c : ℝ,
      p.1 < p.2 → f p.1 = f p.2 → c ∈ Ioo p.1 p.2 ∧ deriv f c = 0 := by
    intro p
    by_cases h : p.1 < p.2 ∧ f p.1 = f p.2
    · obtain ⟨c, hc, hd⟩ := exists_deriv_eq_zero h.1 hf.continuous.continuousOn h.2
      exact ⟨c, fun _ _ => ⟨hc, hd⟩⟩
    · exact ⟨0, fun h1 h2 => absurd ⟨h1, h2⟩ h⟩
  choose c hc using key
  have hc' : ∀ x ∈ s, ∀ y ∈ s, x < y → c (x, y) ∈ Ioo x y ∧ deriv f (c (x, y)) = 0 :=
    fun x hx y hy hxy => hc (x, y) hxy (by simp [hz x hx, hz y hy])
  refine ⟨((s ×ˢ s).filter (fun p => p.1 < p.2)).image c, ?_, ?_, ?_⟩
  · intro z hz'
    simp only [Finset.mem_image, Finset.mem_filter, Finset.mem_product] at hz'
    obtain ⟨⟨x, y⟩, ⟨⟨hx, hy⟩, hxy⟩, rfl⟩ := hz'
    have h := (hc' x hx y hy hxy).1
    exact ⟨(hs x hx).1.trans h.1.le, h.2.le.trans (hs y hy).2⟩
  · intro z hz'
    simp only [Finset.mem_image, Finset.mem_filter, Finset.mem_product] at hz'
    obtain ⟨⟨x, y⟩, ⟨⟨hx, hy⟩, hxy⟩, rfl⟩ := hz'
    exact (hc' x hx y hy hxy).2
  · apply Finset.card_le_of_interleaved
    intro x hx y hy hxy _
    refine ⟨c (x, y), Finset.mem_image.mpr ⟨(x, y), by simp [hx, hy, hxy], rfl⟩, ?_⟩
    exact (hc' x hx y hy hxy).1

/-- **Lemma S2, iterated.** -/
lemma rolle_iter (T : ℝ) (m : ℕ) (q : ℝ[X]) (A B : Fin m → ℝ) (s : Finset ℝ)
    (hs : ∀ x ∈ s, x ∈ Icc (0 : ℝ) 1) (hz : ∀ x ∈ s, F T m q A B x = 0) (k : ℕ) :
    ∃ t : Finset ℝ, (∀ x ∈ t, x ∈ Icc (0 : ℝ) 1) ∧
      (∀ x ∈ t, iteratedDeriv k (F T m q A B) x = 0) ∧ s.card ≤ t.card + k := by
  induction k with
  | zero => exact ⟨s, hs, by simpa using hz, by simp⟩
  | succ k ih =>
    obtain ⟨t, ht, htz, hcard⟩ := ih
    have hdiff : Differentiable ℝ (iteratedDeriv k (F T m q A B)) := by
      obtain ⟨A', B', h, -⟩ := iteratedDeriv_F T m k q A B
      rw [h]; exact differentiable_F T m _ A' B'
    obtain ⟨t', ht', htz', hcard'⟩ := rolle_finset _ hdiff t ht htz
    refine ⟨t', ht', fun x hx => ?_, by omega⟩
    rw [iteratedDeriv_succ]; exact htz' x hx

/-! ## Zero count for trigonometric polynomials on an interval shorter than the period -/

/-- The map `ξ ↦ exp(2πiξ/T)` is injective on `[0,1]` when `T > 1`. -/
lemma circle_injOn {T : ℝ} (hT : 1 < T) :
    InjOn (fun x : ℝ => Complex.exp (((2 * Real.pi / T * x : ℝ) : ℂ) * Complex.I))
      (Icc (0 : ℝ) 1) := by
  intro x hx y hy hxy
  obtain ⟨k, hk⟩ := Complex.exp_eq_exp_iff_exists_int.mp hxy
  have hT0 : 0 < T := by linarith
  have him := congrArg Complex.im hk
  simp only [Complex.mul_im, Complex.ofReal_re, Complex.I_im, Complex.ofReal_im,
    Complex.I_re, mul_zero, zero_mul, add_zero, Complex.add_im, Complex.intCast_re,
    Complex.intCast_im, mul_one, sub_zero, Complex.mul_re, Complex.re_ofNat,
    Complex.im_ofNat] at him
  have hxyk : x - y = k * T := by
    field_simp at him
    nlinarith [Real.pi_pos]
  have hk0 : k = 0 := by
    by_contra hk0
    rcases lt_or_gt_of_ne hk0 with h | h
    · have : (k : ℝ) ≤ -1 := by exact_mod_cast (show k ≤ -1 by omega)
      nlinarith [hx.1, hx.2, hy.1, hy.2]
    · have : (1 : ℝ) ≤ k := by exact_mod_cast (show 1 ≤ k by omega)
      nlinarith [hx.1, hx.2, hy.1, hy.2]
  subst hk0
  simp at hxyk
  linarith

/-- **Lemma S1 (zero count).**  If `T > 1`, a trigonometric polynomial of degree at most `m` with more than
`2m` distinct zeros in `[0,1]` has all coefficients equal to zero. -/
lemma trig_zero {T : ℝ} (hT : 1 < T) {m : ℕ} (a0 : ℝ) (A B : Fin m → ℝ) (s : Finset ℝ)
    (hs : ∀ x ∈ s, x ∈ Icc (0 : ℝ) 1) (hz : ∀ x ∈ s, F T m (C a0) A B x = 0)
    (hcard : 2 * m < s.card) : a0 = 0 ∧ A = 0 ∧ B = 0 := by
  classical
  set θ : ℝ := 2 * Real.pi / T with hθ
  let z : ℝ → ℂ := fun x => Complex.exp (((θ * x : ℝ) : ℂ) * Complex.I)
  let cp : Fin m → ℂ := fun j => ((A j : ℂ) - (B j : ℂ) * Complex.I) / 2
  let cm : Fin m → ℂ := fun j => ((A j : ℂ) + (B j : ℂ) * Complex.I) / 2
  let P : ℂ[X] := C (a0 : ℂ) * X ^ m +
    ∑ j : Fin m, (C (cp j) * X ^ (m + (j + 1)) + C (cm j) * X ^ (m - (j + 1)))
  -- evaluation identity `P(z) = z^m g`
  have hzpow : ∀ x : ℝ, ∀ k : ℕ,
      z x ^ k = Complex.exp ((((k : ℝ) * (θ * x) : ℝ) : ℂ) * Complex.I) := by
    intro x k
    simp only [z, ← Complex.exp_nat_mul]
    congr 1; push_cast; ring
  have heval : ∀ x : ℝ, P.eval (z x) = z x ^ m * (F T m (C a0) A B x : ℂ) := by
    intro x
    simp only [P, F, eval_add, eval_mul, eval_C, eval_pow, eval_X, eval_finset_sum]
    push_cast
    rw [mul_add, Finset.mul_sum]
    congr 1
    · ring
    refine Finset.sum_congr rfl fun j _ => ?_
    have hj : (j : ℕ) + 1 ≤ m := j.isLt
    set w : ℂ := Complex.exp ((ω T j : ℂ) * (x : ℂ) * Complex.I) with hw
    set w' : ℂ := Complex.exp (-((ω T j : ℂ) * (x : ℂ)) * Complex.I) with hw'
    have hww' : w * w' = 1 := by
      have h0 : (ω T j : ℂ) * (x : ℂ) * Complex.I + -((ω T j : ℂ) * (x : ℂ)) * Complex.I = 0 := by
        ring
      rw [hw, hw', ← Complex.exp_add, h0, Complex.exp_zero]
    have hwpow : z x ^ ((j : ℕ) + 1) = w := by
      rw [hzpow, hw]; congr 1; rw [hθ]; unfold ω; push_cast; ring
    set u : ℂ := z x ^ (m - ((j : ℕ) + 1)) with hu
    have hzm : z x ^ m = u * w := by
      rw [hu, ← hwpow, ← pow_add, Nat.sub_add_cancel hj]
    have hzm' : z x ^ (m + ((j : ℕ) + 1)) = u * w * w := by
      rw [pow_add, hzm, hwpow]
    rw [hzm, hzm', Complex.cos, Complex.sin]
    simp only [cp, cm]
    rw [← hw, ← hw']
    linear_combination (-(u * (A j : ℂ) / 2 + u * (B j : ℂ) * Complex.I / 2)) * hww'
  -- `P` has more than `2m` roots
  have hdeg : P.natDegree ≤ 2 * m := by
    apply (natDegree_add_le _ _).trans (max_le _ _)
    · exact (natDegree_C_mul_X_pow_le _ _).trans (by omega)
    · apply natDegree_sum_le_of_forall_le
      intro j _
      have hj : (j : ℕ) < m := j.isLt
      exact (natDegree_add_le _ _).trans (max_le
        ((natDegree_C_mul_X_pow_le _ _).trans (by omega))
        ((natDegree_C_mul_X_pow_le _ _).trans (by omega)))
  have hinj : InjOn z s := fun x hx y hy h => circle_injOn hT (hs x hx) (hs y hy) h
  have hP : P = 0 := by
    apply eq_zero_of_natDegree_lt_card_of_eval_eq_zero' P (s.image z)
    · intro w hw
      obtain ⟨x, hx, rfl⟩ := Finset.mem_image.mp hw
      rw [heval, hz x hx]; simp
    · rw [Finset.card_image_of_injOn hinj]; omega
  -- read off the coefficients
  have hcoef_m : P.coeff m = a0 := by
    simp only [P, coeff_add, finset_sum_coeff, coeff_C_mul_X_pow]
    rw [Finset.sum_eq_zero]
    · simp
    · intro j _
      have hj : (j : ℕ) < m := j.isLt
      rw [if_neg (by omega), if_neg (by omega)]; simp
  have hcoef_p : ∀ j0 : Fin m, P.coeff (m + ((j0 : ℕ) + 1)) = cp j0 := by
    intro j0
    simp only [P, coeff_add, finset_sum_coeff, coeff_C_mul_X_pow]
    rw [if_neg (by omega), Finset.sum_eq_single j0]
    · have hj : (j0 : ℕ) < m := j0.isLt
      rw [if_pos rfl, if_neg (by omega)]; simp
    · intro j _ hj
      have hj' : (j : ℕ) ≠ j0 := fun h => hj (Fin.ext h)
      have hjm : (j : ℕ) < m := j.isLt
      rw [if_neg (by omega), if_neg (by omega)]; simp
    · simp
  have ha0 : a0 = 0 := by
    have := hcoef_m; rw [hP, coeff_zero] at this
    exact_mod_cast this.symm
  have hAB : ∀ j, A j = 0 ∧ B j = 0 := by
    intro j
    have h := hcoef_p j
    rw [hP, coeff_zero] at h
    have hre := congrArg Complex.re h
    have him := congrArg Complex.im h
    simp [cp] at hre him
    exact ⟨by linarith, by linarith⟩
  exact ⟨ha0, funext fun j => (hAB j).1, funext fun j => (hAB j).2⟩

/-! ## Unisolvence at the level of coefficients -/

/-- **Lemma S4 (key lemma).**  If an element of `X_T` vanishes at `n = d + 1 + 2m` distinct points of `[0,1]`, all its
coefficients vanish. -/
lemma core {T : ℝ} (hT : 1 < T) {d m : ℕ} (ξ : Fin (d + 1 + 2 * m) → ℝ)
    (hξ : Function.Injective ξ) (hξI : ∀ a, ξ a ∈ Icc (0 : ℝ) 1)
    (q : ℝ[X]) (hq : q.natDegree ≤ d) (A B : Fin m → ℝ)
    (hz : ∀ a, F T m q A B (ξ a) = 0) : q = 0 ∧ A = 0 ∧ B = 0 := by
  classical
  have hT0 : 0 < T := by linarith
  set s : Finset ℝ := Finset.univ.image ξ with hs_def
  have hscard : s.card = d + 1 + 2 * m := by
    rw [hs_def, Finset.card_image_of_injective _ hξ]; simp
  have hs : ∀ x ∈ s, x ∈ Icc (0 : ℝ) 1 := by
    intro x hx; obtain ⟨a, -, rfl⟩ := Finset.mem_image.mp hx; exact hξI a
  have hsz : ∀ x ∈ s, F T m q A B x = 0 := by
    intro x hx; obtain ⟨a, -, rfl⟩ := Finset.mem_image.mp hx; exact hz a
  obtain ⟨t, ht, htz, hcard⟩ := rolle_iter T m q A B s hs hsz d
  obtain ⟨A', B', hder, hnorm⟩ := iteratedDeriv_F T m d q A B
  have hq0 : (derivative^[d] q).natDegree = 0 := by
    have := natDegree_iterate_derivative q d; omega
  set c := (derivative^[d] q).coeff 0
  have hqC : derivative^[d] q = C c := eq_C_of_natDegree_eq_zero hq0
  have htz' : ∀ x ∈ t, F T m (C c) A' B' x = 0 := by
    intro x hx; have := htz x hx; rwa [hder, hqC] at this
  obtain ⟨-, hA', hB'⟩ := trig_zero hT c A' B' t ht htz' (by omega)
  have hAB : ∀ j, A j = 0 ∧ B j = 0 := by
    intro j
    have h := hnorm j
    rw [hA', hB'] at h
    simp only [Pi.zero_apply, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow,
      add_zero] at h
    have hω : ω T j ^ (2 * d) ≠ 0 := pow_ne_zero _ (ω_pos hT0 j).ne'
    have h2 : A j ^ 2 + B j ^ 2 = 0 := by
      rcases mul_eq_zero.mp h.symm with h' | h'
      · exact absurd h' hω
      · exact h'
    constructor <;> nlinarith [sq_nonneg (A j), sq_nonneg (B j)]
  have hA : A = 0 := funext fun j => (hAB j).1
  have hB : B = 0 := funext fun j => (hAB j).2
  subst hA hB
  refine ⟨?_, rfl, rfl⟩
  apply eq_zero_of_natDegree_lt_card_of_eval_eq_zero q hξ
  · intro a; have := hz a; simpa [F] using this
  · simp; omega

/-! ## Characterization of the spaces by coefficients -/

lemma mem_Pspace_iff {d : ℕ} {v : ℝ → ℝ} :
    v ∈ Pspace d ↔ ∃ q : ℝ[X], q.natDegree ≤ d ∧ v = fun x => q.eval x := by
  constructor
  · intro hv
    obtain ⟨c, hc⟩ := (Submodule.mem_span_range_iff_exists_fun ℝ).mp hv
    refine ⟨∑ k : Fin (d + 1), C (c k) * X ^ (k : ℕ), ?_, ?_⟩
    · apply natDegree_sum_le_of_forall_le
      intro k _
      exact (natDegree_C_mul_X_pow_le _ _).trans (by omega)
    · rw [← hc]; funext x; simp [eval_finset_sum, Finset.sum_apply]
  · rintro ⟨q, hq, rfl⟩
    apply (Submodule.mem_span_range_iff_exists_fun ℝ).mpr
    refine ⟨fun k => q.coeff k, ?_⟩
    funext x
    simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
    rw [eval_eq_sum_range' (n := d + 1) (by omega), Finset.sum_range]

lemma mem_Hspace_iff {T : ℝ} {m : ℕ} {v : ℝ → ℝ} :
    v ∈ Hspace T m ↔ ∃ A B : Fin m → ℝ,
      v = fun x => ∑ j : Fin m, (A j * Real.cos (ω T j * x) + B j * Real.sin (ω T j * x)) := by
  unfold Hspace
  rw [Submodule.span_union, Submodule.mem_sup]
  constructor
  · rintro ⟨y, hy, z, hz, rfl⟩
    obtain ⟨A, rfl⟩ := (Submodule.mem_span_range_iff_exists_fun ℝ).mp hy
    obtain ⟨B, rfl⟩ := (Submodule.mem_span_range_iff_exists_fun ℝ).mp hz
    refine ⟨A, B, ?_⟩
    funext x; simp [Finset.sum_apply, Finset.sum_add_distrib]
  · rintro ⟨A, B, rfl⟩
    refine ⟨_, (Submodule.mem_span_range_iff_exists_fun ℝ).mpr ⟨A, rfl⟩,
      _, (Submodule.mem_span_range_iff_exists_fun ℝ).mpr ⟨B, rfl⟩, ?_⟩
    funext x; simp [Finset.sum_apply, Finset.sum_add_distrib]

lemma mem_XT_iff {T : ℝ} {d m : ℕ} {v : ℝ → ℝ} :
    v ∈ XT T d m ↔ ∃ q : ℝ[X], q.natDegree ≤ d ∧ ∃ A B : Fin m → ℝ, v = F T m q A B := by
  unfold XT
  rw [Submodule.mem_sup]
  constructor
  · rintro ⟨y, hy, z, hz, rfl⟩
    obtain ⟨q, hq, rfl⟩ := mem_Pspace_iff.mp hy
    obtain ⟨A, B, rfl⟩ := mem_Hspace_iff.mp hz
    exact ⟨q, hq, A, B, rfl⟩
  · rintro ⟨q, hq, A, B, rfl⟩
    exact ⟨_, mem_Pspace_iff.mpr ⟨q, hq, rfl⟩, _, mem_Hspace_iff.mpr ⟨A, B, rfl⟩, rfl⟩

lemma Pspace_le_XT (T : ℝ) (d m : ℕ) : Pspace d ≤ XT T d m := le_sup_left

lemma Pspace_mono {d e : ℕ} (h : d ≤ e) : Pspace d ≤ Pspace e := by
  intro v hv
  obtain ⟨q, hq, rfl⟩ := mem_Pspace_iff.mp hv
  exact mem_Pspace_iff.mpr ⟨q, hq.trans h, rfl⟩

/-! ## Dimensions -/

/-- The generators of `X_T`. -/
def gen (T : ℝ) (d m : ℕ) : Fin (d + 1) ⊕ (Fin m ⊕ Fin m) → (ℝ → ℝ) :=
  Sum.elim (fun k x => x ^ (k : ℕ))
    (Sum.elim (fun j x => Real.cos (ω T j * x)) (fun j x => Real.sin (ω T j * x)))

lemma XT_eq_span (T : ℝ) (d m : ℕ) :
    XT T d m = Submodule.span ℝ (Set.range (gen T d m)) := by
  simp only [XT, Pspace, Hspace, gen, Set.Sum.elim_range, Submodule.span_union]

/-- The coefficient of `X^k` in `∑ c_i X^i`. -/
lemma coeff_sum_monomial {N : ℕ} (c : Fin (N + 1) → ℝ) (k : Fin (N + 1)) :
    (∑ i : Fin (N + 1), C (c i) * X ^ (i : ℕ)).coeff k = c k := by
  rw [finset_sum_coeff, Finset.sum_eq_single k]
  · simp
  · intro i _ hi
    rw [coeff_C_mul_X_pow, if_neg]
    exact fun h => hi (Fin.ext h.symm)
  · simp

lemma linearIndependent_monomials (N : ℕ) :
    LinearIndependent ℝ (fun k : Fin (N + 1) => fun x : ℝ => x ^ (k : ℕ)) := by
  rw [Fintype.linearIndependent_iff]
  intro c hc k
  have hq : (∑ i : Fin (N + 1), C (c i) * X ^ (i : ℕ)) = 0 := by
    apply Polynomial.funext
    intro r
    have := congrFun hc r
    simpa [eval_finset_sum, Finset.sum_apply] using this
  have := coeff_sum_monomial c k
  rw [hq, coeff_zero] at this
  exact this.symm

lemma finrank_Pspace (N : ℕ) : Module.finrank ℝ (Pspace N) = N + 1 := by
  rw [Pspace, finrank_span_eq_card (linearIndependent_monomials N)]; simp

/-- **Corollary S1.**  The generators of `X_T` are linearly independent. -/
lemma linearIndependent_gen {T : ℝ} (hT : 1 < T) {d m : ℕ} (ξ : Fin (d + 1 + 2 * m) → ℝ)
    (hξ : Function.Injective ξ) (hξI : ∀ a, ξ a ∈ Icc (0 : ℝ) 1) :
    LinearIndependent ℝ (gen T d m) := by
  rw [Fintype.linearIndependent_iff]
  intro g hg
  set q : ℝ[X] := ∑ k : Fin (d + 1), C (g (Sum.inl k)) * X ^ (k : ℕ)
  set A : Fin m → ℝ := fun j => g (Sum.inr (Sum.inl j))
  set B : Fin m → ℝ := fun j => g (Sum.inr (Sum.inr j))
  have hF : F T m q A B = ∑ i, g i • gen T d m i := by
    funext x
    simp [F, q, A, B, gen, Fintype.sum_sum_type, eval_finset_sum, Finset.sum_apply,
      Finset.sum_add_distrib]
  have hqdeg : q.natDegree ≤ d := by
    apply natDegree_sum_le_of_forall_le
    intro k _
    exact (natDegree_C_mul_X_pow_le _ _).trans (by omega)
  obtain ⟨hq, hA, hB⟩ := core hT ξ hξ hξI q hqdeg A B (fun a => by rw [hF, hg]; rfl)
  rintro (k | j | j)
  · have h1 := coeff_sum_monomial (fun k => g (Sum.inl k)) k
    rw [show (∑ i : Fin (d + 1), C (g (Sum.inl i)) * X ^ (i : ℕ)) = 0 from hq, coeff_zero] at h1
    exact h1.symm
  · exact congrFun hA j
  · exact congrFun hB j

/-! ## Theorem 1 -/

variable {T : ℝ} {d m : ℕ}

/-- **Theorem 1 (a).**  `X_T ∩ P_{n-1} = P_d`, where `n - 1 = d + 2m`. -/
theorem part_a (hT : 1 < T) : XT T d m ⊓ Pspace (d + 2 * m) = Pspace d := by
  classical
  apply le_antisymm
  · rintro v ⟨hvX, hvP⟩
    obtain ⟨q, hq, A, B, rfl⟩ := mem_XT_iff.mp hvX
    obtain ⟨r, hr, hFr⟩ := mem_Pspace_iff.mp hvP
    -- `F (q - r) A B` vanishes identically
    have hG : F T m (q - r) A B = fun _ => 0 := by
      funext x
      have := congrFun hFr x
      simp only [F, eval_sub] at this ⊢
      linarith
    obtain ⟨A', B', hder, hnorm⟩ := iteratedDeriv_F T m (d + 2 * m + 1) (q - r) A B
    have hdeg : (q - r).natDegree < d + 2 * m + 1 :=
      lt_of_le_of_lt (natDegree_sub_le _ _) (by omega)
    rw [iterate_derivative_eq_zero hdeg] at hder
    -- `2m + 1` points in `[0,1]`
    set s : Finset ℝ := (Finset.range (2 * m + 1)).image
      (fun k : ℕ => (k : ℝ) / (2 * m + 1)) with hs_def
    have hpos : (0 : ℝ) < 2 * m + 1 := by positivity
    have hscard : s.card = 2 * m + 1 := by
      rw [hs_def, Finset.card_image_of_injective, Finset.card_range]
      intro k l hkl
      simp only at hkl
      field_simp at hkl
      exact_mod_cast hkl
    have hs : ∀ x ∈ s, x ∈ Icc (0 : ℝ) 1 := by
      intro x hx
      obtain ⟨k, hk, rfl⟩ := Finset.mem_image.mp hx
      have hk' : (k : ℝ) ≤ 2 * m := by
        have := Finset.mem_range.mp hk; exact_mod_cast (by omega : k ≤ 2 * m)
      constructor
      · positivity
      · rw [div_le_one hpos]; linarith
    have hsz : ∀ x ∈ s, F T m (C 0) A' B' x = 0 := by
      intro x _
      have h1 := congrFun hder x
      rw [hG, iteratedDeriv_const] at h1
      simp only [map_zero]
      rw [← h1]; simp
    obtain ⟨-, hA', hB'⟩ := trig_zero hT 0 A' B' s hs hsz (by omega)
    have hT0 : 0 < T := by linarith
    have hAB : ∀ j, A j = 0 ∧ B j = 0 := by
      intro j
      have h := hnorm j
      rw [hA', hB'] at h
      simp only [Pi.zero_apply, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow,
        add_zero] at h
      have hω : ω T j ^ (2 * (d + 2 * m + 1)) ≠ 0 := pow_ne_zero _ (ω_pos hT0 j).ne'
      have h2 : A j ^ 2 + B j ^ 2 = 0 := by
        rcases mul_eq_zero.mp h.symm with h' | h'
        · exact absurd h' hω
        · exact h'
      constructor <;> nlinarith [sq_nonneg (A j), sq_nonneg (B j)]
    have hA : A = 0 := funext fun j => (hAB j).1
    have hB : B = 0 := funext fun j => (hAB j).2
    subst hA hB
    rw [F_C_zero]
    exact mem_Pspace_iff.mpr ⟨q, hq, rfl⟩
  · exact le_inf (Pspace_le_XT T d m) (Pspace_mono (by omega))

section Nodes

variable (ξ : Fin (d + 1 + 2 * m) → ℝ)

instance finiteDimensional_XT : FiniteDimensional ℝ (XT T d m) := by
  rw [XT_eq_span]; exact FiniteDimensional.span_of_finite ℝ (Set.finite_range _)

instance finiteDimensional_Pspace (N : ℕ) : FiniteDimensional ℝ (Pspace N) := by
  unfold Pspace; exact FiniteDimensional.span_of_finite ℝ (Set.finite_range _)

/-- **Theorem 1 (b).**  Nodal evaluation is a bijection from `X_T` onto `ℝⁿ`. -/
theorem part_b (hT : 1 < T) (hξ : StrictMono ξ) (hξI : ∀ a, ξ a ∈ Icc (0 : ℝ) 1) :
    Function.Bijective ((evalAt ξ).domRestrict (XT T d m)) := by
  have hinj : Function.Injective ((evalAt ξ).domRestrict (XT T d m)) := by
    rw [← LinearMap.ker_eq_bot, LinearMap.ker_eq_bot']
    rintro ⟨v, hv⟩ hEv
    obtain ⟨q, hq, A, B, rfl⟩ := mem_XT_iff.mp hv
    have hz : ∀ a, F T m q A B (ξ a) = 0 := fun a => congrFun hEv a
    obtain ⟨rfl, rfl, rfl⟩ := core hT ξ hξ.injective hξI q hq A B hz
    ext x; simp [F]
  refine ⟨hinj, ?_⟩
  rwa [← LinearMap.injective_iff_surjective_of_finrank_eq_finrank]
  rw [XT_eq_span, finrank_span_eq_card (linearIndependent_gen hT ξ hξ.injective hξI),
    Module.finrank_fin_fun]
  simp; omega

/-- Nodal evaluation is a bijection from `P_{n-1}` onto `ℝⁿ` (the spectral element). -/
theorem sem_bijective (hξ : StrictMono ξ) :
    Function.Bijective ((evalAt ξ).domRestrict (Pspace (d + 2 * m))) := by
  have hinj : Function.Injective ((evalAt ξ).domRestrict (Pspace (d + 2 * m))) := by
    rw [← LinearMap.ker_eq_bot, LinearMap.ker_eq_bot']
    rintro ⟨v, hv⟩ hEv
    obtain ⟨q, hq, rfl⟩ := mem_Pspace_iff.mp hv
    have hq0 : q = 0 := by
      apply eq_zero_of_natDegree_lt_card_of_eval_eq_zero q hξ.injective
      · intro a; exact congrFun hEv a
      · simp; omega
    subst hq0
    ext x; simp
  refine ⟨hinj, ?_⟩
  rwa [← LinearMap.injective_iff_surjective_of_finrank_eq_finrank]
  rw [finrank_Pspace, Module.finrank_fin_fun]; omega

/-- The lifting difference `C_T = L_T - L_SEM`. -/
def liftDiff (hT : 1 < T) (hξ : StrictMono ξ) (hξI : ∀ a, ξ a ∈ Icc (0 : ℝ) 1) :
    (Fin (d + 1 + 2 * m) → ℝ) →ₗ[ℝ] (ℝ → ℝ) :=
  lift (XT T d m) ξ (part_b ξ hT hξ hξI) - lift (Pspace (d + 2 * m)) ξ (sem_bijective ξ hξ)

/-- **Theorem 1 (c).**  The lifting difference vanishes at the nodes, its kernel is the set of
nodal data of polynomials of degree at most `d`, and its rank is `2m`. -/
theorem part_c (hT : 1 < T) (hξ : StrictMono ξ) (hξI : ∀ a, ξ a ∈ Icc (0 : ℝ) 1) :
    evalAt ξ ∘ₗ liftDiff ξ hT hξ hξI = 0 ∧
    LinearMap.ker (liftDiff ξ hT hξ hξI) = (Pspace d).map (evalAt ξ) ∧
    Module.finrank ℝ (LinearMap.range (liftDiff ξ hT hξ hξI)) = 2 * m := by
  set hb := part_b ξ hT hξ hξI
  set hs := sem_bijective ξ hξ
  have hker : LinearMap.ker (liftDiff ξ hT hξ hξI) = (Pspace d).map (evalAt ξ) := by
    ext y
    simp only [LinearMap.mem_ker, liftDiff, LinearMap.sub_apply, sub_eq_zero,
      Submodule.mem_map]
    constructor
    · intro h
      refine ⟨lift (XT T d m) ξ hb y, ?_, evalAt_lift hb y⟩
      rw [← part_a (m := m) hT]
      exact ⟨lift_mem hb y, h ▸ lift_mem hs y⟩
    · rintro ⟨u, hu, rfl⟩
      rw [lift_unique hb _ u (Pspace_le_XT T d m hu) rfl,
        lift_unique hs _ u (Pspace_mono (by omega) hu) rfl]
  refine ⟨?_, hker, ?_⟩
  · ext y a
    simp [liftDiff, evalAt_lift]
  · have hrn := LinearMap.finrank_range_add_finrank_ker (liftDiff ξ hT hξ hξI)
    have hPinj : Function.Injective ((evalAt ξ).comp (Pspace d).subtype) := by
      rw [← LinearMap.ker_eq_bot, LinearMap.ker_eq_bot']
      rintro ⟨v, hv⟩ hEv
      obtain ⟨q, hq, rfl⟩ := mem_Pspace_iff.mp hv
      have hq0 : q = 0 := by
        apply eq_zero_of_natDegree_lt_card_of_eval_eq_zero q hξ.injective
        · intro a; exact congrFun hEv a
        · simp; omega
      subst hq0
      ext x; simp
    have hmap : (Pspace d).map (evalAt ξ) = LinearMap.range ((evalAt ξ).comp (Pspace d).subtype) := by
      rw [LinearMap.range_comp, Submodule.range_subtype]
    have hkerdim : Module.finrank ℝ (LinearMap.ker (liftDiff ξ hT hξ hξI)) = d + 1 := by
      rw [hker, hmap, LinearMap.finrank_range_of_inj hPinj, finrank_Pspace]
    rw [hkerdim, Module.finrank_fin_fun] at hrn
    omega

/-- **Theorem 1** of the paper, all parts together. -/
theorem theorem1 (hT : 1 < T) (hξ : StrictMono ξ) (hξI : ∀ a, ξ a ∈ Icc (0 : ℝ) 1) :
    XT T d m ⊓ Pspace (d + 2 * m) = Pspace d ∧
    Function.Bijective ((evalAt ξ).domRestrict (XT T d m)) ∧
    evalAt ξ ∘ₗ liftDiff ξ hT hξ hξI = 0 ∧
    LinearMap.ker (liftDiff ξ hT hξ hξI) = (Pspace d).map (evalAt ξ) ∧
    Module.finrank ℝ (LinearMap.range (liftDiff ξ hT hξ hξI)) = 2 * m :=
  ⟨part_a hT, part_b ξ hT hξ hξI, part_c ξ hT hξ hξI⟩

end Nodes

end OLR
