import K2MultipleParticipants
import Mathlib.Analysis.Matrix.GelfandRadius
import Mathlib.Analysis.Normed.Algebra.GelfandFormula
import Mathlib.LinearAlgebra.Matrix.Charpoly.Eigs
import Mathlib.LinearAlgebra.Matrix.ToLinearEquiv
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Positivity

namespace Korsgaard.K2.MultipleParticipants.ProposerDependent

open scoped Matrix.Norms.Operator
open Filter Matrix

private theorem rowNorm_lt_one_iff {ι : Type*} [Fintype ι] (M : Matrix ι ι ℚ)
    (nonnegative : ∀ i j, 0 ≤ M i j) :
    ‖M‖ < 1 ↔ ∀ i, (M *ᵥ (fun _ => 1)) i < 1 := by
  have normComparison : ‖M‖ < 1 ↔ ‖M‖₊ < 1 := by
    simpa only [coe_nnNorm, NNReal.coe_one] using (@NNReal.coe_lt_coe ‖M‖₊ 1)
  rw [normComparison, Matrix.linfty_opNNNorm_def]
  rw [Finset.sup_lt_iff (show (⊥ : NNReal) < 1 by simp)]
  simp only [Finset.mem_univ, true_implies]
  apply forall_congr'
  intro i
  rw [← NNReal.coe_lt_coe]
  simp only [NNReal.coe_sum, coe_nnNorm, NNReal.coe_one, Matrix.mulVec, dotProduct, mul_one]
  have entryNorm (j : ι) : ‖M i j‖ = (M i j : ℝ) := by
    rw [← Rat.norm_cast_real, Real.norm_eq_abs, abs_of_nonneg (Rat.cast_nonneg.mpr (nonnegative i j))]
  simp only [entryNorm, ← Rat.cast_sum]
  norm_cast

private theorem gelfandRadius_lt_of_subinvariant {ι : Type*} [Fintype ι] [DecidableEq ι]
    (M : Matrix ι ι ℚ) (nonnegative : ∀ i j, 0 ≤ M i j)
    (x : ι → ℚ) (positive : ∀ i, 0 < x i) (contractive : ∀ i, (M *ᵥ x) i < x i) :
    gelfandRadius M < 1 := by
  let D := Matrix.diagonal x
  let E := Matrix.diagonal fun i => (x i)⁻¹
  have inv : D * E = 1 := by
    rw [Matrix.diagonal_mul_diagonal]
    simp [ne_of_gt (positive _)]
  have radius : gelfandRadius (E * M * D) = gelfandRadius M := by
    rw [Matrix.gelfandRadius_mul_comm, ← mul_assoc, inv, one_mul]
  rw [← radius]
  apply (gelfandRadius_le_norm _).trans_lt
  have entries (i j : ι) : (E * M * D) i j = (x i)⁻¹ * (M i j * x j) := by
    simp [E, D, Matrix.mul_diagonal, Matrix.diagonal_mul, mul_assoc]
  have scaledNonnegative (i j : ι) : 0 ≤ (E * M * D) i j := by
    rw [entries]
    exact mul_nonneg (inv_nonneg.mpr (positive i).le) (mul_nonneg (nonnegative i j) (positive j).le)
  apply (rowNorm_lt_one_iff _ scaledNonnegative).mpr
  intro i
  simp only [Matrix.mulVec, dotProduct, mul_one, entries, ← Finset.mul_sum]
  have h := (mul_lt_mul_of_pos_left (contractive i) (inv_pos.mpr (positive i)))
  simpa [Matrix.mulVec, dotProduct, ne_of_gt (positive i)] using h

private theorem rowNorm_le_one_iff {ι : Type*} [Fintype ι] (M : Matrix ι ι ℚ)
    (nonnegative : ∀ i j, 0 ≤ M i j) :
    ‖M‖ ≤ 1 ↔ ∀ i, (M *ᵥ (fun _ => 1)) i ≤ 1 := by
  have normComparison : ‖M‖ ≤ 1 ↔ ‖M‖₊ ≤ 1 := by
    simpa only [coe_nnNorm, NNReal.coe_one] using (@NNReal.coe_le_coe ‖M‖₊ 1)
  rw [normComparison, Matrix.linfty_opNNNorm_def, Finset.sup_le_iff]
  simp only [Finset.mem_univ, true_implies]
  apply forall_congr'
  intro i
  rw [← NNReal.coe_le_coe]
  simp only [NNReal.coe_sum, coe_nnNorm, NNReal.coe_one, Matrix.mulVec, dotProduct, mul_one]
  have entryNorm (j : ι) : ‖M i j‖ = (M i j : ℝ) := by
    rw [← Rat.norm_cast_real, Real.norm_eq_abs, abs_of_nonneg (Rat.cast_nonneg.mpr (nonnegative i j))]
  simp only [entryNorm, ← Rat.cast_sum]
  norm_cast

private theorem gelfandRadius_le_of_weak_subinvariant {ι : Type*} [Fintype ι] [DecidableEq ι]
    (M : Matrix ι ι ℚ) (nonnegative : ∀ i j, 0 ≤ M i j)
    (x : ι → ℚ) (positive : ∀ i, 0 < x i) (weak : ∀ i, (M *ᵥ x) i ≤ x i) :
    gelfandRadius M ≤ 1 := by
  let D := Matrix.diagonal x
  let E := Matrix.diagonal fun i => (x i)⁻¹
  have inv : D * E = 1 := by
    rw [Matrix.diagonal_mul_diagonal]
    simp [ne_of_gt (positive _)]
  have radius : gelfandRadius (E * M * D) = gelfandRadius M := by
    rw [Matrix.gelfandRadius_mul_comm, ← mul_assoc, inv, one_mul]
  rw [← radius]
  apply (gelfandRadius_le_norm _).trans
  have entries (i j : ι) : (E * M * D) i j = (x i)⁻¹ * (M i j * x j) := by
    simp [E, D, Matrix.mul_diagonal, Matrix.diagonal_mul, mul_assoc]
  have scaledNonnegative (i j : ι) : 0 ≤ (E * M * D) i j := by
    rw [entries]
    exact mul_nonneg (inv_nonneg.mpr (positive i).le) (mul_nonneg (nonnegative i j) (positive j).le)
  apply (rowNorm_le_one_iff _ scaledNonnegative).mpr
  intro i
  simp only [Matrix.mulVec, dotProduct, mul_one, entries, ← Finset.mul_sum]
  have h := mul_le_mul_of_nonneg_left (weak i) (inv_nonneg.mpr (positive i).le)
  simpa [Matrix.mulVec, dotProduct, ne_of_gt (positive i)] using h

private theorem exists_norm_pow_lt_one {A : Type*} [NormedRing A]
    (M : A) (stable : gelfandRadius M < 1) : ∃ k : ℕ, 0 < k ∧ ‖M ^ k‖ < 1 := by
  have eventual := (tendsto_gelfandRadius M).eventually (gt_mem_nhds stable)
  obtain ⟨k, positive, bound⟩ := ((eventually_gt_atTop 0).and eventual).exists
  refine ⟨k, positive, lt_of_not_ge fun large => ?_⟩
  have powBound := Real.rpow_le_rpow (show (0 : ℝ) ≤ 1 by norm_num) large
    (by positivity : 0 ≤ (1 / (k : ℝ)))
  simp at powBound
  exact (not_lt_of_ge powBound) bound

private def partialResponse {ι : Type*} [Fintype ι] (M : Matrix ι ι ℚ) : ℕ → ι → ℚ
  | 0 => 0
  | k + 1 => (fun _ => 1) + M *ᵥ partialResponse M k

private theorem partialResponse_nonnegative {ι : Type*} [Fintype ι]
    (M : Matrix ι ι ℚ) (nonnegative : ∀ i j, 0 ≤ M i j) (k : ℕ) :
    ∀ i, 0 ≤ partialResponse M k i := by
  induction k with
  | zero => intro i; exact le_refl 0
  | succ k ih =>
    intro i
    change 0 ≤ 1 + ∑ j, M i j * partialResponse M k j
    exact add_nonneg zero_le_one (Finset.sum_nonneg fun j _ => mul_nonneg (nonnegative i j) (ih j))

private theorem partialResponse_sub {ι : Type*} [Fintype ι] [DecidableEq ι]
    (M : Matrix ι ι ℚ) (k : ℕ) :
    partialResponse M k - M *ᵥ partialResponse M k = (fun _ => 1) - M ^ k *ᵥ (fun _ => 1) := by
  induction k with
  | zero => simp [partialResponse]
  | succ k ih =>
    simp only [partialResponse, pow_succ', ← Matrix.mulVec_mulVec, Matrix.mulVec_add]
    calc
      _ = (fun _ => 1) - M *ᵥ (fun _ => 1) + M *ᵥ (partialResponse M k - M *ᵥ partialResponse M k) := by
        rw [Matrix.mulVec_sub]
        abel
      _ = _ := by rw [ih, Matrix.mulVec_sub]; abel

private theorem subinvariant_of_gelfandRadius_lt {ι : Type*} [Fintype ι] [DecidableEq ι]
    (M : Matrix ι ι ℚ) (nonnegative : ∀ i j, 0 ≤ M i j) (stable : gelfandRadius M < 1) :
    ∃ x : ι → ℚ, (∀ i, 0 ≤ x i) ∧ ∀ i, (M *ᵥ x) i < x i := by
  obtain ⟨k, _, bound⟩ := exists_norm_pow_lt_one M stable
  have powersNonnegative (k : ℕ) : ∀ i j, 0 ≤ (M ^ k) i j := by
    induction k with
    | zero => intro i j; simp [Matrix.one_apply]; positivity
    | succ k ih =>
      intro i j
      rw [pow_succ, Matrix.mul_apply]
      exact Finset.sum_nonneg fun r _ => mul_nonneg (ih i r) (nonnegative r j)
  have rows := (rowNorm_lt_one_iff _ (powersNonnegative k)).mp bound
  refine ⟨partialResponse M k, partialResponse_nonnegative M nonnegative k, fun i => ?_⟩
  have eq := congrFun (partialResponse_sub M k) i
  change partialResponse M k i - (M *ᵥ partialResponse M k) i =
    1 - (M ^ k *ᵥ (fun _ => 1)) i at eq
  linarith [rows i]

private theorem gelfandRadius_eq_complex {ι : Type*} [Fintype ι] [DecidableEq ι]
    (M : Matrix ι ι ℚ) :
    gelfandRadius ((Rat.castHom ℂ).mapMatrix M) = gelfandRadius M := by
  apply Isometry.gelfandRadius_map
  apply AddMonoidHomClass.isometry_of_norm
  intro A
  have entries (i j : ι) : ‖(Rat.castHom ℂ).mapMatrix A i j‖₊ = ‖A i j‖₊ := by
    apply NNReal.eq
    simp [RingHom.mapMatrix_apply, ← Rat.norm_cast_real, Real.norm_eq_abs]
  simp only [Matrix.linfty_opNorm_def, entries]

def normalizedLoss {n : ℕ} (profile : Profile n) : Matrix (People n) (People n) ℚ :=
  fun i j => bypassLoss profile j i / marginalGain profile i

private theorem matrix_exposure {n : ℕ} (profile : Profile n) (weights : People n → ℚ) (i : People n) :
    (normalizedLoss profile *ᵥ weights) i = exposure profile weights i / marginalGain profile i := by
  change (∑ j, (bypassLoss profile j i / marginalGain profile i) * weights j) =
    (List.map (fun j => weights j * bypassLoss profile j i) (List.finRange (n + 2))).sum / marginalGain profile i
  rw [← List.sum_toFinset _ (List.nodup_finRange _), List.toFinset_finRange, Finset.sum_div]
  apply Finset.sum_congr rfl
  intro j _
  ring

private theorem total_eq_sum {n : ℕ} (x : People n → ℚ) : total x = ∑ i, x i := by
  change (List.map x (List.finRange (n + 2))).sum = _
  rw [← List.sum_toFinset _ (List.nodup_finRange _), List.toFinset_finRange]

private def normalizeLottery {n : ℕ} (x : People n → ℚ) (hx : ∀ i, 0 ≤ x i) (mass : 0 < total x) : Lottery n :=
  ⟨fun i => x i / total x, fun i => div_nonneg (hx i) mass.le, by
    rw [total_eq_sum, ← Finset.sum_div, ← total_eq_sum, div_self (ne_of_gt mass)]⟩

private theorem mulVec_normalize {n : ℕ} (M : Matrix (People n) (People n) ℚ)
    (x : People n → ℚ) (hx : ∀ i, 0 ≤ x i) (mass : 0 < total x) (i : People n) :
    (M *ᵥ (normalizeLottery x hx mass).probability) i = (M *ᵥ x) i / total x := by
  simp only [normalizeLottery, Matrix.mulVec, dotProduct, ← mul_div_assoc, Finset.sum_div]

theorem someLottery_iff_spectralRadius_lt_one {n : ℕ} (profile : Profile n) :
    (∃ lottery, StrictUnanimity profile lottery) ↔
      (∀ i, 0 < marginalGain profile i) ∧
      spectralRadius ℂ ((Rat.castHom ℂ).mapMatrix (normalizedLoss profile)) < 1 := by
  rw [spectrum.spectralRadius_eq_gelfandRadius, gelfandRadius_eq_complex, ENNReal.ofReal_lt_one]
  have nonnegative (gains : ∀ i, 0 < marginalGain profile i) : ∀ i j, 0 ≤ normalizedLoss profile i j := by
    intro i j
    apply div_nonneg _ (gains i).le
    by_cases same : i = j
    · simp [bypassLoss, same]
    · unfold bypassLoss IndividualInclusion.bypassLoss
      rw [ite_eq_right same]
      split
      · assumption
      · exact le_refl _
  constructor
  · rintro ⟨lottery, unanimous⟩
    have h := (strictUnanimity_iff_coupled profile lottery).mp unanimous
    have gains : ∀ i, 0 < marginalGain profile i := fun i => (h i).1
    refine ⟨gains, gelfandRadius_lt_of_subinvariant _ (nonnegative gains) lottery.probability
      (fun i => (positiveGain_and_chance profile lottery unanimous i).2) (fun i => ?_)⟩
    rw [matrix_exposure]
    exact (h i).2
  · rintro ⟨gains, stable⟩
    obtain ⟨x, hx, comparison⟩ := subinvariant_of_gelfandRadius_lt _ (nonnegative gains) stable
    have positive (i : People n) : 0 < x i :=
      (Finset.sum_nonneg fun j _ => mul_nonneg (nonnegative gains i j) (hx j)).trans_lt (comparison i)
    have mass : 0 < total x := total_eq_sum x ▸ Finset.sum_pos (fun i _ => positive i) Finset.univ_nonempty
    refine ⟨normalizeLottery x hx mass, ?_⟩
    apply (strictUnanimity_iff_coupled profile _).mpr
    intro i
    refine ⟨gains i, ?_⟩
    rw [← matrix_exposure, mulVec_normalize]
    exact div_lt_div_of_pos_right (comparison i) mass

theorem someLottery_iff_spectralRadius_of_positive_gains {n : ℕ} (profile : Profile n)
    (gains : ∀ i, 0 < marginalGain profile i) :
    (∃ lottery, StrictUnanimity profile lottery) ↔
      spectralRadius ℂ ((Rat.castHom ℂ).mapMatrix (normalizedLoss profile)) < 1 := by
  exact (someLottery_iff_spectralRadius_lt_one profile).trans ⟨And.right, fun bound => ⟨gains, bound⟩⟩

theorem threePerson_spectralRadius_lt_one :
    spectralRadius ℂ ((Rat.castHom ℂ).mapMatrix (normalizedLoss threePeople)) < 1 :=
  ((someLottery_iff_spectralRadius_lt_one threePeople).mp
    ⟨threePersonLottery, threePerson_counterexample.1⟩).2

theorem reciprocalControl_spectralRadius_ge_one :
    1 ≤ spectralRadius ℂ ((Rat.castHom ℂ).mapMatrix (normalizedLoss reciprocalControl)) := by
  exact not_lt.mp (fun stable => reciprocalControl_noLottery
    ((someLottery_iff_spectralRadius_of_positive_gains reciprocalControl reciprocalControl_positiveGains).mpr stable))

section WeakPreference

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

def WeakWithGain (M : Matrix ι ι ℚ) (x : ι → ℚ) : Prop :=
  (∀ i, 0 ≤ x i) ∧ (∀ i, (M *ᵥ x) i ≤ x i) ∧ ∃ i, (M *ᵥ x) i < x i

/-- An edge runs from the proposer column to the affected row. -/
def ClosedForLosses (M : Matrix ι ι ℚ) (S : Finset ι) : Prop :=
  ∀ j ∈ S, ∀ i ∉ S, M i j = 0

/-- The principal block, with every entry outside the block set to zero. -/
def maskedLoss (M : Matrix ι ι ℚ) (S : Finset ι) : Matrix ι ι ℚ :=
  fun i j => if i ∈ S ∧ j ∈ S then M i j else 0

private theorem gelfandRadius_lt_one_iff_complex (M : Matrix ι ι ℚ) :
    gelfandRadius M < 1 ↔ spectralRadius ℂ ((Rat.castHom ℂ).mapMatrix M) < 1 := by
  rw [spectrum.spectralRadius_eq_gelfandRadius, gelfandRadius_eq_complex, ENNReal.ofReal_lt_one]

private def AttainableSlack (M : Matrix ι ι ℚ) (i : ι) : Prop :=
  ∃ x : ι → ℚ, (∀ r, 0 ≤ x r) ∧ (∀ r, (M *ᵥ x) r ≤ x r) ∧ (M *ᵥ x) i < x i

private theorem slack_follows_edge (M : Matrix ι ι ℚ) (nonnegative : ∀ i j, 0 ≤ M i j)
    {i j : ι} (atJ : AttainableSlack M j) (edge : 0 < M i j) : AttainableSlack M i := by
  by_cases same : i = j
  · exact same ▸ atJ
  obtain ⟨x, hx, weak, strict⟩ := atJ
  let d := (x j - (M *ᵥ x) j) / 2
  have dPositive : 0 < d := by dsimp [d]; linarith
  let y := x - Pi.single j d
  have delta (r : ι) : (M *ᵥ y) r = (M *ᵥ x) r - M r j * d := by
    simp [y, Matrix.mulVec_sub, Matrix.mulVec_single, mul_comm]
  have own : y j = x j - d := by simp [y]
  have other (r : ι) (h : r ≠ j) : y r = x r := by simp [y, Pi.single_eq_of_ne h]
  have mulNonnegative (r : ι) : 0 ≤ M r j * d := mul_nonneg (nonnegative r j) dPositive.le
  refine ⟨y, ?_, ?_, ?_⟩
  · intro r
    by_cases h : r = j
    · subst r
      have oldNonnegative : 0 ≤ (M *ᵥ x) j :=
        Finset.sum_nonneg fun i _ => mul_nonneg (nonnegative j i) (hx i)
      rw [own]
      dsimp [d]
      linarith
    · rw [other r h]
      exact hx r
  · intro r
    rw [delta]
    by_cases h : r = j
    · subst r
      rw [own]
      have h := mulNonnegative j
      dsimp [d] at h ⊢
      linarith
    · rw [other r h]
      linarith [weak r, mulNonnegative r]
  · rw [delta, other i same]
    linarith [weak i, mul_pos edge dPositive]

private noncomputable def slackRows (M : Matrix ι ι ℚ) : Finset ι := by
  classical
  exact Finset.univ.filter (AttainableSlack M)

omit [DecidableEq ι] in
private theorem mem_slackRows (M : Matrix ι ι ℚ) (i : ι) : i ∈ slackRows M ↔ AttainableSlack M i := by
  classical
  simp [slackRows]

omit [Fintype ι] in
private theorem maskedLoss_nonnegative (M : Matrix ι ι ℚ) (nonnegative : ∀ i j, 0 ≤ M i j)
    (S : Finset ι) (r j : ι) : 0 ≤ maskedLoss M S r j := by
  by_cases h : r ∈ S ∧ j ∈ S <;> simp [maskedLoss, h, nonnegative]

private theorem slackRows_closed_subcritical (M : Matrix ι ι ℚ) (nonnegative : ∀ i j, 0 ≤ M i j) :
    ClosedForLosses M (slackRows M) ∧
      spectralRadius ℂ ((Rat.castHom ℂ).mapMatrix (maskedLoss M (slackRows M))) < 1 := by
  classical
  let S := slackRows M
  have mem (j : ι) : j ∈ S ↔ AttainableSlack M j := mem_slackRows M j
  have closed : ClosedForLosses M S := by
    intro j hj r hr
    by_contra h
    have edge := lt_of_le_of_ne (nonnegative r j) (Ne.symm h)
    exact hr ((mem r).mpr (slack_follows_edge M nonnegative ((mem j).mp hj) edge))
  have witness (j : S) := (mem j).mp j.property
  let v (j : S) := Classical.choose (witness j)
  have hv (j : S) := Classical.choose_spec (witness j)
  let z := ∑ j : S, v j
  have hz (r : ι) : 0 ≤ z r := by
    simp only [z, Finset.sum_apply]
    exact Finset.sum_nonneg fun j _ => (hv j).1 r
  have zStrict (r : ι) (hr : r ∈ S) : (M *ᵥ z) r < z r := by
    simp only [z, Matrix.mulVec_sum, Finset.sum_apply]
    exact Finset.sum_lt_sum (fun j _ => (hv j).2.1 r)
      ⟨⟨r, hr⟩, Finset.mem_univ _, (hv ⟨r, hr⟩).2.2⟩
  let w (r : ι) := if r ∈ S then z r else 1
  refine ⟨closed, (gelfandRadius_lt_one_iff_complex _).mp ?_⟩
  apply gelfandRadius_lt_of_subinvariant _ (maskedLoss_nonnegative M nonnegative S) w
  · intro r
    by_cases hr : r ∈ S
    · have lower : 0 ≤ (M *ᵥ z) r := Finset.sum_nonneg fun j _ => mul_nonneg (nonnegative r j) (hz j)
      simpa [w, hr] using lower.trans_lt (zStrict r hr)
    · simp [w, hr]
  · intro r
    by_cases hr : r ∈ S
    · have comparison : (maskedLoss M S *ᵥ w) r ≤ (M *ᵥ z) r := by
        apply Finset.sum_le_sum
        intro j _
        by_cases hj : j ∈ S
        · simp [maskedLoss, hr, hj, w]
        · simpa [maskedLoss, hr, hj] using mul_nonneg (nonnegative r j) (hz j)
      simpa [w, hr] using comparison.trans_lt (zStrict r hr)
    · simp [Matrix.mulVec, dotProduct, maskedLoss, w, hr]

private def restrict (S : Finset ι) (x : ι → ℚ) (r : ι) : ℚ := if r ∈ S then x r else 0

private theorem mulVec_restrict_in (M : Matrix ι ι ℚ) (S : Finset ι) (x : ι → ℚ) {r : ι} (hr : r ∈ S) :
    (M *ᵥ restrict S x) r = (maskedLoss M S *ᵥ x) r := by
  apply Finset.sum_congr rfl
  intro j _
  by_cases hj : j ∈ S <;> simp [maskedLoss, hr, hj, restrict]

private theorem mulVec_restrict_out (M : Matrix ι ι ℚ) (S : Finset ι) (x : ι → ℚ)
    (closed : ClosedForLosses M S) {r : ι} (hr : r ∉ S) : (M *ᵥ restrict S x) r = 0 := by
  apply Finset.sum_eq_zero
  intro j _
  by_cases hj : j ∈ S
  · simp [closed j hj r hr]
  · simp [restrict, hj]

theorem weakWithGain_iff_closed_subcritical (M : Matrix ι ι ℚ) (nonnegative : ∀ i j, 0 ≤ M i j) :
    (∃ x, WeakWithGain M x) ↔ ∃ S : Finset ι, S.Nonempty ∧ ClosedForLosses M S ∧
      spectralRadius ℂ ((Rat.castHom ℂ).mapMatrix (maskedLoss M S)) < 1 := by
  constructor
  · rintro ⟨x, hx, weak, i, strict⟩
    exact ⟨slackRows M, ⟨i, (mem_slackRows M i).mpr ⟨x, hx, weak, strict⟩⟩,
      slackRows_closed_subcritical M nonnegative⟩
  · rintro ⟨S, ⟨i, hi⟩, closed, radius⟩
    obtain ⟨z, hz, strict⟩ := subinvariant_of_gelfandRadius_lt _ (maskedLoss_nonnegative M nonnegative S)
      ((gelfandRadius_lt_one_iff_complex _).mpr radius)
    refine ⟨restrict S z, ?_, ?_, i, ?_⟩
    · intro r
      by_cases hr : r ∈ S <;> simp [restrict, hr, hz]
    · intro r
      by_cases hr : r ∈ S
      · simpa [mulVec_restrict_in M S z hr, restrict, hr] using (strict r).le
      · simp [mulVec_restrict_out M S z closed hr, restrict, hr]
    · simpa [mulVec_restrict_in M S z hi, restrict, hi] using strict i

/-- A fixed vector of the complementary principal block, extended by zero on `S`. -/
def PositiveComplementFixed (M : Matrix ι ι ℚ) (S : Finset ι) : Prop :=
  ∃ u : ι → ℚ, (∀ i ∈ S, u i = 0) ∧ (∀ i ∉ S, 0 < u i) ∧ maskedLoss M Sᶜ *ᵥ u = u

private theorem complement_rows (M : Matrix ι ι ℚ) (S : Finset ι) (u : ι → ℚ)
    (zeroOn : ∀ i ∈ S, u i = 0) {r : ι} (hr : r ∉ S) :
    (maskedLoss M Sᶜ *ᵥ u) r = (M *ᵥ u) r := by
  apply Finset.sum_congr rfl
  intro j _
  by_cases hj : j ∈ S
  · simp [maskedLoss, hj, zeroOn j hj]
  · simp [maskedLoss, hr, hj]

private theorem positive_vector_with_prescribed_slack
    (M : Matrix ι ι ℚ) (nonnegative : ∀ i j, 0 ≤ M i j) (S : Finset ι)
    (closed : ClosedForLosses M S)
    (stable : spectralRadius ℂ ((Rat.castHom ℂ).mapMatrix (maskedLoss M S)) < 1)
    (complement : PositiveComplementFixed M S) :
    ∃ x : ι → ℚ, (∀ r, 0 < x r) ∧ (∀ r ∈ S, (M *ᵥ x) r < x r) ∧
      (∀ r ∉ S, (M *ᵥ x) r = x r) := by
  obtain ⟨u, zeroOn, positiveOff, fixed⟩ := complement
  obtain ⟨z, hz, strict⟩ := subinvariant_of_gelfandRadius_lt _ (maskedLoss_nonnegative M nonnegative S)
    ((gelfandRadius_lt_one_iff_complex _).mpr stable)
  let y := restrict S z
  have splitRow (r : ι) (hr : r ∈ S) : (M *ᵥ y) r = (maskedLoss M S *ᵥ z) r :=
    mulVec_restrict_in M S z hr
  have yStrict (r : ι) (hr : r ∈ S) : (M *ᵥ y) r < y r := by
    simpa [splitRow r hr, y, restrict, hr] using strict r
  have yNonnegative (r : ι) : 0 ≤ y r := by
    by_cases hr : r ∈ S <;> simp [y, restrict, hr, hz]
  have yPositive (r : ι) (hr : r ∈ S) : 0 < y r :=
    (Finset.sum_nonneg fun j _ => mul_nonneg (nonnegative r j) (yNonnegative j)).trans_lt (yStrict r hr)
  have uNonnegative (r : ι) : 0 ≤ u r := by
    by_cases hr : r ∈ S
    · simp [zeroOn r hr]
    · exact (positiveOff r hr).le
  let gap (r : ι) := y r - (M *ᵥ y) r
  let ratio (r : ι) := (M *ᵥ u) r / gap r
  have ratioNonnegative (r : ι) (hr : r ∈ S) : 0 ≤ ratio r :=
    div_nonneg (Finset.sum_nonneg fun j _ => mul_nonneg (nonnegative r j) (uNonnegative j))
      (sub_pos.mpr (yStrict r hr)).le
  let c := 1 + ∑ r ∈ S, ratio r
  have cPositive : 0 < c := by
    have h := Finset.sum_nonneg ratioNonnegative
    dsimp [c]
    linarith
  have scaledGap (r : ι) (hr : r ∈ S) : (M *ᵥ u) r < c * gap r := by
    apply (div_lt_iff₀ (sub_pos.mpr (yStrict r hr))).mp
    have bound := Finset.single_le_sum ratioNonnegative hr
    change ratio r < c
    dsimp [c]
    linarith
  let x : ι → ℚ := u + c • y
  have xPositive (r : ι) : 0 < x r := by
    change 0 < u r + c * y r
    by_cases hr : r ∈ S
    · rw [zeroOn r hr, zero_add]
      exact mul_pos cPositive (yPositive r hr)
    · simpa [y, restrict, hr] using positiveOff r hr
  have xMul (r : ι) : (M *ᵥ x) r = (M *ᵥ u) r + c * (M *ᵥ y) r := by
    rw [Matrix.mulVec_add, Matrix.mulVec_smul]
    rfl
  have strictOn (r : ι) (hr : r ∈ S) : (M *ᵥ x) r < x r := by
    rw [xMul]
    change (M *ᵥ u) r + c * (M *ᵥ y) r < u r + c * y r
    have inequality := scaledGap r hr
    dsimp [gap] at inequality
    rw [mul_sub] at inequality
    linarith [zeroOn r hr]
  refine ⟨x, xPositive, strictOn, ?_⟩
  intro r hr
  have uFixed : (M *ᵥ u) r = u r := by
    rw [← complement_rows M S u zeroOn hr, fixed]
  have yZero : (M *ᵥ y) r = 0 := mulVec_restrict_out M S z closed hr
  rw [xMul, uFixed, yZero]
  change u r + c * 0 = u r + c * y r
  simp [y, restrict, hr]

theorem positiveWeakWithGain_iff_closed_subcritical_and_complement
    (M : Matrix ι ι ℚ) (nonnegative : ∀ i j, 0 ≤ M i j) :
    (∃ x, (∀ i, 0 < x i) ∧ WeakWithGain M x) ↔
      ∃ S : Finset ι, S.Nonempty ∧ ClosedForLosses M S ∧
        spectralRadius ℂ ((Rat.castHom ℂ).mapMatrix (maskedLoss M S)) < 1 ∧
        PositiveComplementFixed M S := by
  constructor
  · rintro ⟨x, positive, hx, weak, i, strict⟩
    let S := slackRows M
    obtain ⟨closed, stable⟩ := slackRows_closed_subcritical M nonnegative
    refine ⟨S, ⟨i, (mem_slackRows M i).mpr ⟨x, hx, weak, strict⟩⟩, closed, stable, ?_⟩
    let u := restrict Sᶜ x
    have zeroOn (r : ι) (hr : r ∈ S) : u r = 0 := by simp [u, restrict, hr]
    have partition : restrict S x + u = x := by
      funext r
      by_cases hr : r ∈ S <;> simp [u, restrict, hr]
    refine ⟨u, zeroOn, fun r hr => by simpa [u, restrict, hr] using positive r, ?_⟩
    funext r
    by_cases hr : r ∈ S
    · simp [Matrix.mulVec, dotProduct, maskedLoss, hr, zeroOn r hr]
    · have tight : (M *ᵥ x) r = x r := by
        apply le_antisymm (weak r)
        by_contra! slack
        exact hr ((mem_slackRows M r).mpr ⟨x, hx, weak, slack⟩)
      have sameRow := congrFun (Matrix.mulVec_add M (restrict S x) u) r
      rw [partition, Pi.add_apply, mulVec_restrict_out M S x closed hr, zero_add, tight] at sameRow
      rw [complement_rows M S u zeroOn hr, ← sameRow]
      simp [u, restrict, hr]
  · rintro ⟨S, ⟨i, hi⟩, closed, stable, complement⟩
    obtain ⟨x, positive, strictOn, fixedOff⟩ :=
      positive_vector_with_prescribed_slack M nonnegative S closed stable complement
    refine ⟨x, positive, fun r => (positive r).le, ?_, i, strictOn i hi⟩
    intro r
    by_cases hr : r ∈ S
    · exact (strictOn r hr).le
    · exact (fixedOff r hr).le

end WeakPreference

def UnanimousWithGain {n : ℕ} (profile : Profile n) (lottery : Lottery n) : Prop :=
  (∀ i, 0 ≤ advantage profile lottery.probability i) ∧ ∃ i, 0 < advantage profile lottery.probability i

private theorem advantage_eq_slack {n : ℕ} (profile : Profile n) (x : People n → ℚ)
    (i : People n) (positiveGain : 0 < marginalGain profile i) :
    advantage profile x i = (x i - (normalizedLoss profile *ᵥ x) i) * marginalGain profile i := by
  rw [matrix_exposure, sub_mul, div_mul_cancel₀ _ (ne_of_gt positiveGain)]
  rfl

theorem unanimousWithGain_iff {n : ℕ} (profile : Profile n) (lottery : Lottery n)
    (gains : ∀ i, 0 < marginalGain profile i) :
    UnanimousWithGain profile lottery ↔ WeakWithGain (normalizedLoss profile) lottery.probability := by
  have weak (i : People n) : 0 ≤ advantage profile lottery.probability i ↔
      (normalizedLoss profile *ᵥ lottery.probability) i ≤ lottery.probability i := by
    rw [advantage_eq_slack _ _ _ (gains i), mul_nonneg_iff_of_pos_right (gains i), sub_nonneg]
  have strict (i : People n) : 0 < advantage profile lottery.probability i ↔
      (normalizedLoss profile *ᵥ lottery.probability) i < lottery.probability i := by
    rw [advantage_eq_slack _ _ _ (gains i), mul_pos_iff_of_pos_right (gains i), sub_pos]
  simp only [UnanimousWithGain, WeakWithGain, weak, strict]
  exact ⟨fun h => ⟨lottery.nonnegative, h⟩, And.right⟩

private theorem normalizedLoss_nonnegative {n : ℕ} (profile : Profile n)
    (gains : ∀ i, 0 < marginalGain profile i) (i j : People n) : 0 ≤ normalizedLoss profile i j := by
  apply div_nonneg _ (gains i).le
  unfold bypassLoss IndividualInclusion.bypassLoss
  split
  · exact le_refl _
  · split
    · assumption
    · exact le_refl _

private theorem positive_mass_of_weakWithGain {n : ℕ} (M : Matrix (People n) (People n) ℚ)
    (nonnegative : ∀ i j, 0 ≤ M i j) {x : People n → ℚ} (weak : WeakWithGain M x) : 0 < total x := by
  obtain ⟨hx, _, winner, strict⟩ := weak
  have positive : 0 < x winner :=
    (Finset.sum_nonneg fun j _ => mul_nonneg (nonnegative winner j) (hx j)).trans_lt strict
  rw [total_eq_sum]
  exact lt_of_lt_of_le positive (Finset.single_le_sum (fun j _ => hx j) (Finset.mem_univ winner))

private theorem weakWithGain_normalized {n : ℕ} {M : Matrix (People n) (People n) ℚ}
    {x : People n → ℚ} (weak : WeakWithGain M x) (mass : 0 < total x) :
    WeakWithGain M (normalizeLottery x weak.1 mass).probability := by
  obtain ⟨hx, comparable, winner, strict⟩ := weak
  refine ⟨(normalizeLottery x hx mass).nonnegative, ?_, winner, ?_⟩
  · intro i
    rw [mulVec_normalize]
    exact div_le_div_of_nonneg_right (comparable i) mass.le
  · rw [mulVec_normalize]
    exact div_lt_div_of_pos_right strict mass

theorem someUnanimousWithGain_iff_closed_subcritical {n : ℕ} (profile : Profile n)
    (gains : ∀ i, 0 < marginalGain profile i) :
    (∃ lottery, UnanimousWithGain profile lottery) ↔ ∃ S : Finset (People n),
      S.Nonempty ∧ ClosedForLosses (normalizedLoss profile) S ∧
      spectralRadius ℂ ((Rat.castHom ℂ).mapMatrix (maskedLoss (normalizedLoss profile) S)) < 1 := by
  have nonnegative := normalizedLoss_nonnegative profile gains
  rw [← weakWithGain_iff_closed_subcritical _ nonnegative]
  constructor
  · rintro ⟨lottery, preferred⟩
    exact ⟨lottery.probability, (unanimousWithGain_iff profile lottery gains).mp preferred⟩
  · rintro ⟨x, weak⟩
    have mass := positive_mass_of_weakWithGain _ nonnegative weak
    exact ⟨normalizeLottery x weak.1 mass, (unanimousWithGain_iff profile _ gains).mpr
      (weakWithGain_normalized weak mass)⟩

theorem someFullSupportWithGain_iff {n : ℕ} (profile : Profile n)
    (gains : ∀ i, 0 < marginalGain profile i) :
    (∃ lottery, (∀ i, 0 < lottery.probability i) ∧ UnanimousWithGain profile lottery) ↔
      ∃ S : Finset (People n), S.Nonempty ∧ ClosedForLosses (normalizedLoss profile) S ∧
        spectralRadius ℂ ((Rat.castHom ℂ).mapMatrix (maskedLoss (normalizedLoss profile) S)) < 1 ∧
        PositiveComplementFixed (normalizedLoss profile) S := by
  have nonnegative := normalizedLoss_nonnegative profile gains
  rw [← positiveWeakWithGain_iff_closed_subcritical_and_complement _ nonnegative]
  constructor
  · rintro ⟨lottery, positive, preferred⟩
    exact ⟨lottery.probability, positive, (unanimousWithGain_iff profile lottery gains).mp preferred⟩
  · rintro ⟨x, positive, weak⟩
    have mass := positive_mass_of_weakWithGain _ nonnegative weak
    refine ⟨normalizeLottery x weak.1 mass, fun i => div_pos (positive i) mass, ?_⟩
    exact (unanimousWithGain_iff profile _ gains).mpr (weakWithGain_normalized weak mass)

theorem no_gain_at_radius_one_of_no_closed_proper_set {ι : Type*} [Fintype ι] [DecidableEq ι]
    (M : Matrix ι ι ℚ) (nonnegative : ∀ i j, 0 ≤ M i j)
    (radius : spectralRadius ℂ ((Rat.castHom ℂ).mapMatrix M) = 1)
    (noProper : ∀ S : Finset ι, S.Nonempty → ClosedForLosses M S → S = Finset.univ) :
    ¬ ∃ x, WeakWithGain M x := by
  intro h
  obtain ⟨S, nonempty, closed, stable⟩ := (weakWithGain_iff_closed_subcritical M nonnegative).mp h
  rw [noProper S nonempty closed, show maskedLoss M Finset.univ = M from by ext; simp [maskedLoss], radius] at stable
  exact (lt_irrefl 1) stable

private theorem radius_one_of_cube_and_fixed {ι : Type*} [Fintype ι] [DecidableEq ι]
    (M : Matrix ι ι ℚ) (cube : M ^ 3 = M) (v : ι → ℚ) (nonzero : v ≠ 0) (fixed : M *ᵥ v = v) :
    spectralRadius ℂ ((Rat.castHom ℂ).mapMatrix M) = 1 := by
  rw [spectrum.spectralRadius_eq_gelfandRadius, gelfandRadius_eq_complex]
  have upper : gelfandRadius M ≤ 1 := by
    have power := gelfandRadius_pow_of_ne_zero M (show (3 : ℕ) ≠ 0 by decide)
    rw [cube] at power
    by_contra! above
    have positive : 0 < gelfandRadius M := zero_lt_one.trans above
    nlinarith [mul_pos (sub_pos.mpr above) positive,
      mul_pos (sub_pos.mpr above) (mul_pos positive positive)]
  have lower : 1 ≤ gelfandRadius M := by
    by_contra! stable
    obtain ⟨k, _, bound⟩ := exists_norm_pow_lt_one M stable
    have powers (r : ℕ) : M ^ r *ᵥ v = v := by
      induction r with
      | zero => simp
      | succ r ih => rw [pow_succ', ← Matrix.mulVec_mulVec, ih, fixed]
    have norm := Matrix.linfty_opNorm_mulVec (M ^ k) v
    rw [powers] at norm
    nlinarith [mul_pos (sub_pos.mpr bound) (norm_pos_iff.mpr nonzero)]
  simp [upper.antisymm lower]

def boundaryWithGain : Profile 1 :=
  { reciprocalControl with loss := fun proposer participant =>
      if proposer = 2 then 0 else reciprocalControl.loss proposer participant }

private def boundaryVector : People 1 → ℚ := fun i => if i = 2 then 0 else 1

private theorem boundaryVector_nonzero : boundaryVector ≠ 0 := by
  intro h
  have atZero := congrFun h 0
  norm_num [boundaryVector] at atZero

theorem boundary_radii :
    spectralRadius ℂ ((Rat.castHom ℂ).mapMatrix (normalizedLoss boundaryWithGain)) = 1 ∧
    spectralRadius ℂ ((Rat.castHom ℂ).mapMatrix (normalizedLoss reciprocalControl)) = 1 := by
  have cube₁ : ∀ i j : Fin 3, ((normalizedLoss boundaryWithGain) ^ 3) i j = normalizedLoss boundaryWithGain i j := by
    intro i j
    fin_cases i <;> fin_cases j <;> decide +kernel
  have cube₂ : ∀ i j : Fin 3, ((normalizedLoss reciprocalControl) ^ 3) i j = normalizedLoss reciprocalControl i j := by
    intro i j
    fin_cases i <;> fin_cases j <;> decide +kernel
  have fixed₁ : ∀ i, (normalizedLoss boundaryWithGain *ᵥ boundaryVector) i = boundaryVector i := by
    decide +kernel
  have fixed₂ : ∀ i, (normalizedLoss reciprocalControl *ᵥ boundaryVector) i = boundaryVector i := by
    decide +kernel
  exact ⟨radius_one_of_cube_and_fixed _ (Matrix.ext cube₁) _ boundaryVector_nonzero (funext fixed₁),
    radius_one_of_cube_and_fixed _ (Matrix.ext cube₂) _ boundaryVector_nonzero (funext fixed₂)⟩

def equalBoundaryLottery : Lottery 1 where
  probability _ := 1 / 3
  nonnegative := by decide +kernel
  normalized := by decide +kernel

theorem boundary_with_gain : UnanimousWithGain boundaryWithGain equalBoundaryLottery := by
  unfold UnanimousWithGain
  decide +kernel

theorem boundary_equal_lottery_payoffs :
    advantage boundaryWithGain equalBoundaryLottery.probability 0 = 0 ∧
    advantage boundaryWithGain equalBoundaryLottery.probability 1 = 0 ∧
    advantage boundaryWithGain equalBoundaryLottery.probability 2 = 2 / 3 := by decide +kernel

def reciprocalTieLottery : Lottery 1 where
  probability i := if i = 2 then 0 else 1 / 2
  nonnegative := by decide +kernel
  normalized := by decide +kernel

theorem reciprocal_tie : ∀ i, advantage reciprocalControl reciprocalTieLottery.probability i = 0 := by
  decide +kernel

theorem reciprocalControl_no_weak_gain : ¬ ∃ lottery, UnanimousWithGain reciprocalControl lottery := by
  rintro ⟨lottery, unanimous⟩
  obtain ⟨_, weak, winner, strict⟩ := (unanimousWithGain_iff _ _ reciprocalControl_positiveGains).mp unanimous
  let p := lottery.probability
  have coefficients (j : People 1) :
      normalizedLoss reciprocalControl 0 j = (if j = 0 then 0 else 1) ∧
      normalizedLoss reciprocalControl 1 j = (if j = 0 then 1 else 0) ∧
      normalizedLoss reciprocalControl 2 j = 0 := by
    revert j
    decide +kernel
  have first : (normalizedLoss reciprocalControl *ᵥ p) 0 = p 1 + p 2 := by
    change (∑ j : Fin 3, normalizedLoss reciprocalControl 0 j * p j) = p 1 + p 2
    rw [Fin.sum_univ_three]
    simp [fun j => (coefficients j).1]
  have second : (normalizedLoss reciprocalControl *ᵥ p) 1 = p 0 := by
    simp [Matrix.mulVec, dotProduct, fun j => (coefficients j).2.1]
  have third : (normalizedLoss reciprocalControl *ᵥ p) 2 = 0 := by
    simp [Matrix.mulVec, dotProduct, fun j => (coefficients j).2.2]
  have le₀ := weak 0
  have le₁ := weak 1
  rw [first] at le₀
  rw [second] at le₁
  have p2Nonnegative := lottery.nonnegative 2
  change 0 ≤ p 2 at p2Nonnegative
  have p2Zero : p 2 = 0 := by linarith
  have same : p 0 = p 1 := by linarith
  have allTight : ∀ i, (normalizedLoss reciprocalControl *ᵥ p) i = p i := by
    intro i
    fin_cases i
    · change (normalizedLoss reciprocalControl *ᵥ p) 0 = p 0
      rw [first, p2Zero, add_zero, same]
    · exact second.trans same
    · exact third.trans p2Zero.symm
  exact (lt_irrefl _) ((allTight winner) ▸ strict)

def boundaryWithZeroRequired : Profile 2 where
  contribution proposer _ := if proposer = 1 then 2 else 1
  loss proposer participant :=
    if proposer = 3 then 0
    else if proposer = 0 then (if participant = 1 then 2 else -1)
    else if participant = 0 then 1 else -1

theorem zeroRequired_radius :
    spectralRadius ℂ ((Rat.castHom ℂ).mapMatrix (normalizedLoss boundaryWithZeroRequired)) = 1 := by
  let M := normalizedLoss boundaryWithZeroRequired
  let v : People 2 → ℚ := fun i => if i = 0 ∨ i = 1 then 1 else 0
  have cube : ∀ i j : Fin 4, (M ^ 3) i j = M i j := by
    intro i j
    fin_cases i <;> fin_cases j <;> decide +kernel
  have fixed : ∀ i, (M *ᵥ v) i = v i := by decide +kernel
  have nonzero : v ≠ 0 := by
    intro h
    have atZero := congrFun h 0
    norm_num [v] at atZero
  exact radius_one_of_cube_and_fixed M (Matrix.ext cube) v nonzero (funext fixed)

def onlyLastProposes : Lottery 2 where
  probability i := if i = 3 then 1 else 0
  nonnegative := by decide +kernel
  normalized := by decide +kernel

theorem zeroRequired_has_gain : UnanimousWithGain boundaryWithZeroRequired onlyLastProposes := by
  unfold UnanimousWithGain
  decide +kernel

theorem zeroRequired_forces_third_chance_zero (lottery : Lottery 2)
    (weak : ∀ i, 0 ≤ advantage boundaryWithZeroRequired lottery.probability i) :
    lottery.probability 2 = 0 := by
  have gains : ∀ i, 0 < marginalGain boundaryWithZeroRequired i := by decide +kernel
  let M := normalizedLoss boundaryWithZeroRequired
  let p := lottery.probability
  have rows (j : People 2) :
      M 0 j = (if j = 1 ∨ j = 2 then 1 else 0) ∧ M 1 j = (if j = 0 then 1 else 0) := by
    revert j
    decide +kernel
  have first : (M *ᵥ p) 0 = p 1 + p 2 := by
    change (∑ j : Fin 4, M 0 j * p j) = p 1 + p 2
    rw [Fin.sum_univ_succ, Fin.sum_univ_three]
    simp [fun j => (rows j).1, Fin.succ]
  have second : (M *ᵥ p) 1 = p 0 := by
    simp [Matrix.mulVec, dotProduct, fun j => (rows j).2]
  have a : (M *ᵥ p) 0 ≤ p 0 := by
    have h := weak 0
    rw [advantage_eq_slack _ _ _ (gains 0), mul_nonneg_iff_of_pos_right (gains 0), sub_nonneg] at h
    exact h
  have b : (M *ᵥ p) 1 ≤ p 1 := by
    have h := weak 1
    rw [advantage_eq_slack _ _ _ (gains 1), mul_nonneg_iff_of_pos_right (gains 1), sub_nonneg] at h
    exact h
  rw [first] at a
  rw [second] at b
  have h : 0 ≤ p 2 := lottery.nonnegative 2
  change p 2 = 0
  linarith

theorem boundary_fullSupport_with_gain :
    ∃ lottery, (∀ i, 0 < lottery.probability i) ∧ UnanimousWithGain boundaryWithGain lottery :=
  ⟨equalBoundaryLottery, by decide +kernel, boundary_with_gain⟩

def boundaryWithIncomingLoss : Profile 1 where
  contribution proposer participant :=
    if proposer = 0 ∧ participant = 2 then 0 else boundaryWithGain.contribution proposer participant
  loss proposer participant :=
    if proposer = 0 ∧ participant = 2 then 1 else boundaryWithGain.loss proposer participant

theorem incomingLoss_boundary_with_fullSupport :
    spectralRadius ℂ ((Rat.castHom ℂ).mapMatrix (normalizedLoss boundaryWithIncomingLoss)) = 1 ∧
      (∀ i, 0 < equalBoundaryLottery.probability i) ∧
      UnanimousWithGain boundaryWithIncomingLoss equalBoundaryLottery := by
  let M := normalizedLoss boundaryWithIncomingLoss
  let v : People 1 → ℚ := fun i => if i = 2 then 1 / 2 else 1
  have cube : ∀ i j : Fin 3, (M ^ 3) i j = M i j := by
    intro i j
    fin_cases i <;> fin_cases j <;> decide +kernel
  have fixed : ∀ i, (M *ᵥ v) i = v i := by decide +kernel
  have nonzero : v ≠ 0 := by
    intro h
    have atZero := congrFun h 0
    norm_num [v] at atZero
  refine ⟨radius_one_of_cube_and_fixed M (Matrix.ext cube) v nonzero (funext fixed), by decide +kernel, ?_⟩
  unfold UnanimousWithGain
  decide +kernel

theorem incomingLoss_boundary_payoffs :
    advantage boundaryWithIncomingLoss equalBoundaryLottery.probability 0 = 0 ∧
    advantage boundaryWithIncomingLoss equalBoundaryLottery.probability 1 = 0 ∧
    advantage boundaryWithIncomingLoss equalBoundaryLottery.probability 2 = 1 / 3 := by decide +kernel

theorem zeroRequired_no_fullSupport :
    ¬ ∃ lottery, (∀ i, 0 < lottery.probability i) ∧ UnanimousWithGain boundaryWithZeroRequired lottery := by
  rintro ⟨lottery, positive, weak, _⟩
  exact (ne_of_gt (positive 2)) (zeroRequired_forces_third_chance_zero lottery weak)

section Components

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

noncomputable abbrev lossRadius (M : Matrix ι ι ℚ) : ENNReal :=
  spectralRadius ℂ ((Rat.castHom ℂ).mapMatrix M)

/-- Loss edges are directed from the proposer to the person bearing the loss. -/
def LossReach (M : Matrix ι ι ℚ) : ι → ι → Prop :=
  Relation.ReflTransGen (fun j i => 0 < M i j)

noncomputable def component (M : Matrix ι ι ℚ) (j : ι) : Finset ι := by
  classical
  exact Finset.univ.filter fun i => LossReach M j i ∧ LossReach M i j

omit [DecidableEq ι] in
private theorem mem_component (M : Matrix ι ι ℚ) (j i : ι) :
    i ∈ component M j ↔ LossReach M j i ∧ LossReach M i j := by
  classical
  simp [component]

omit [DecidableEq ι] in
private theorem component_self (M : Matrix ι ι ℚ) (j : ι) : j ∈ component M j :=
  (mem_component M j j).mpr ⟨.refl, .refl⟩

omit [DecidableEq ι] in
private theorem component_eq_of_mem (M : Matrix ι ι ℚ) {j i : ι} (hi : i ∈ component M j) :
    component M i = component M j := by
  obtain ⟨ji, ij⟩ := (mem_component M j i).mp hi
  ext r
  simp only [mem_component]
  exact ⟨fun ⟨ir, ri⟩ => ⟨ji.trans ir, ri.trans ij⟩, fun ⟨jr, rj⟩ => ⟨ij.trans jr, rj.trans ji⟩⟩

omit [Fintype ι] in
private theorem scalar_matrix (ev : ℂ) : ev • (1 : Matrix ι ι ℂ) = Matrix.diagonal (fun _ => ev) := by
  ext i j
  by_cases same : i = j <;> simp [same]

private theorem exists_complex_eigenvector {A : Matrix ι ι ℂ} {ev : ℂ} (inSpectrum : ev ∈ spectrum ℂ A) :
    ∃ v ≠ 0, A *ᵥ v = ev • v := by
  have singular : (ev • (1 : Matrix ι ι ℂ) - A).det = 0 := by
    have root := (Matrix.mem_spectrum_iff_isRoot_charpoly.mp inSpectrum).eq_zero
    simpa [Matrix.eval_charpoly, scalar_matrix] using root
  obtain ⟨v, nonzero, kernel⟩ := Matrix.exists_mulVec_eq_zero_iff.mpr singular
  refine ⟨v, nonzero, ?_⟩
  rw [Matrix.sub_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec, sub_eq_zero] at kernel
  exact kernel.symm

private theorem lossRadius_mono (A B : Matrix ι ι ℚ) (nonnegative : ∀ i j, 0 ≤ A i j)
    (bounded : ∀ i j, A i j ≤ B i j) : lossRadius A ≤ lossRadius B := by
  have nonnegativeB (i j : ι) : 0 ≤ B i j := (nonnegative i j).trans (bounded i j)
  have powBound (k : ℕ) : ∀ i j, 0 ≤ (A ^ k) i j ∧ (A ^ k) i j ≤ (B ^ k) i j := by
    induction k with
    | zero => intro i j; simp [Matrix.one_apply]; positivity
    | succ k ih =>
      intro i j
      simp only [pow_succ, Matrix.mul_apply]
      exact ⟨Finset.sum_nonneg fun r _ => mul_nonneg (ih i r).1 (nonnegative r j),
        Finset.sum_le_sum fun r _ => mul_le_mul (ih i r).2 (bounded r j) (nonnegative r j)
          ((ih i r).1.trans (ih i r).2)⟩
  have norms (k : ℕ) : ‖A ^ k‖ ≤ ‖B ^ k‖ := by
    rw [Matrix.linfty_opNorm_def, Matrix.linfty_opNorm_def]
    apply NNReal.coe_le_coe.mpr
    apply Finset.sup_mono_fun
    intro i _
    apply Finset.sum_le_sum
    intro j _
    apply NNReal.coe_le_coe.mp
    simp only [coe_nnNorm, ← Rat.norm_cast_real, Real.norm_eq_abs]
    rw [abs_of_nonneg (Rat.cast_nonneg.mpr (powBound k i j).1),
      abs_of_nonneg (Rat.cast_nonneg.mpr ((powBound k i j).1.trans (powBound k i j).2))]
    exact_mod_cast (powBound k i j).2
  have order : gelfandRadius A ≤ gelfandRadius B :=
    gelfandRadius_le_of_norm_pow_le 1 (fun k => by simpa using norms k)
  rw [lossRadius, lossRadius, spectrum.spectralRadius_eq_gelfandRadius, spectrum.spectralRadius_eq_gelfandRadius,
    gelfandRadius_eq_complex, gelfandRadius_eq_complex]
  exact ENNReal.ofReal_le_ofReal order

private theorem radius_mask_le (M : Matrix ι ι ℚ) (nonnegative : ∀ i j, 0 ≤ M i j) (S : Finset ι) :
    lossRadius (maskedLoss M S) ≤ lossRadius M := by
  apply lossRadius_mono _ _ (maskedLoss_nonnegative M nonnegative S)
  intro i j
  by_cases h : i ∈ S ∧ j ∈ S <;> simp [maskedLoss, h, nonnegative]

private theorem masked_eigenvalue_in_component (M : Matrix ι ι ℚ) (nonnegative : ∀ i j, 0 ≤ M i j)
    (S : Finset ι) (union : ∀ i ∈ S, component M i ⊆ S) {ev : ℂ} (nonzero : ev ≠ 0)
    (spectral : ev ∈ spectrum ℂ ((Rat.castHom ℂ).mapMatrix (maskedLoss M S))) :
    ∃ i ∈ S, ev ∈ spectrum ℂ ((Rat.castHom ℂ).mapMatrix (maskedLoss M (component M i))) := by
  classical
  obtain ⟨v, vNonzero, eigen⟩ := exists_complex_eigenvector spectral
  have supported (i : ι) (hi : v i ≠ 0) : i ∈ S := by
    by_contra outside
    have atI := congrFun eigen i
    simp [Matrix.mulVec, dotProduct, RingHom.mapMatrix_apply, maskedLoss, outside, nonzero, hi] at atI
  let support := Finset.univ.filter fun i => v i ≠ 0
  let prior (i : ι) := Finset.univ.filter fun j => LossReach M j i
  have nonempty : support.Nonempty := by
    by_contra h
    apply vNonzero
    funext i
    by_contra hi
    exact h ⟨i, by simpa [support] using hi⟩
  obtain ⟨i, hi, minimal⟩ := Finset.exists_min_image support (fun i => (prior i).card) nonempty
  have vi : v i ≠ 0 := by simpa [support] using hi
  let C := component M i
  have inside : C ⊆ S := union i (supported i vi)
  have noFromSupport (r : ι) (hr : r ∈ C) (j : ι) (hj : j ∉ C) (vj : v j ≠ 0) : M r j = 0 := by
    by_contra h
    have edge : LossReach M j r := Relation.ReflTransGen.single (lt_of_le_of_ne (nonnegative r j) (Ne.symm h))
    have ji : LossReach M j i := edge.trans ((mem_component M i r).mp hr).2
    have subset : prior j ⊆ prior i := by
      intro k hk
      simp only [prior, Finset.mem_filter, Finset.mem_univ, true_and] at hk ⊢
      exact hk.trans ji
    have missing : i ∉ prior j := by
      intro hij
      apply hj
      exact (mem_component M i j).mpr ⟨by simpa [prior] using hij, ji⟩
    have present : i ∈ prior i := Finset.mem_filter.mpr ⟨Finset.mem_univ _, .refl⟩
    have smaller := Finset.card_lt_card (Finset.ssubset_iff_subset_ne.mpr
      ⟨subset, fun eq => missing (eq.symm ▸ present)⟩)
    exact (not_lt_of_ge (minimal j (by simp [support, vj]))) smaller
  let w (r : ι) := if r ∈ C then v r else 0
  have wi : w i ≠ 0 := by simpa [w, C, component_self] using vi
  let B := (Rat.castHom ℂ).mapMatrix (maskedLoss M C)
  have restricted : B *ᵥ w = ev • w := by
    funext r
    by_cases hr : r ∈ C
    · have row : (B *ᵥ w) r = (((Rat.castHom ℂ).mapMatrix (maskedLoss M S)) *ᵥ v) r := by
        apply Finset.sum_congr rfl
        intro j _
        by_cases hj : j ∈ C
        · simp [B, maskedLoss, hr, hj, w, inside hr, inside hj]
        · by_cases vj : v j = 0
          · simp [B, maskedLoss, hr, hj, w, vj]
          · simp [B, maskedLoss, hr, hj, w, noFromSupport r hr j hj vj]
      rw [row, eigen]
      simp [w, hr]
    · simp [B, Matrix.mulVec, dotProduct, maskedLoss, w, hr]
  refine ⟨i, supported i vi, ?_⟩
  apply Matrix.mem_spectrum_iff_not_isUnit_eval_charpoly.mpr
  have kernel : (ev • (1 : Matrix ι ι ℂ) - B) *ᵥ w = 0 := by
    rw [Matrix.sub_mulVec, Matrix.smul_mulVec, one_mulVec, restricted, sub_self]
  have singular := Matrix.exists_mulVec_eq_zero_iff.mp
    ⟨w, fun h => wi (congrFun h i), kernel⟩
  change ¬ IsUnit (B.charpoly.eval ev)
  rw [Matrix.eval_charpoly]
  change ¬ IsUnit ((Matrix.diagonal (fun _ => ev) - B).det)
  rw [← scalar_matrix, singular]
  exact not_isUnit_zero

private theorem radius_mask_lt_of_components (M : Matrix ι ι ℚ) (nonnegative : ∀ i j, 0 ≤ M i j)
    (S : Finset ι) (union : ∀ i ∈ S, component M i ⊆ S)
    (stable : ∀ i ∈ S, lossRadius (maskedLoss M (component M i)) < 1) :
    lossRadius (maskedLoss M S) < 1 := by
  by_contra! high
  have nonempty : Nonempty ι := by
    by_contra h
    have : IsEmpty ι := not_nonempty_iff.mp h
    have zero : maskedLoss M S = 0 := Subsingleton.elim _ _
    simp [lossRadius, zero] at high
  have := nonempty
  obtain ⟨ev, spectral, radius⟩ := spectrum.exists_eNorm_eq_spectralRadius
    ((Rat.castHom ℂ).mapMatrix (maskedLoss M S))
  have nonzero : ev ≠ 0 := by
    intro h
    change 1 ≤ spectralRadius ℂ ((Rat.castHom ℂ).mapMatrix (maskedLoss M S)) at high
    rw [← radius, h] at high
    simp at high
  obtain ⟨i, hi, occurs⟩ := masked_eigenvalue_in_component M nonnegative S union nonzero spectral
  have below : ‖ev‖ₑ ≤ lossRadius (maskedLoss M (component M i)) := by
    rw [lossRadius, spectralRadius_def, quasispectrum_eq_spectrum_union_zero]
    exact le_iSup_of_le ev (le_iSup_of_le (Or.inl occurs) le_rfl)
  have small := below.trans_lt (stable i hi)
  rw [radius] at small
  exact (not_lt_of_ge high) small

private theorem realCast_gelfandRadius (M : Matrix ι ι ℚ) :
    gelfandRadius ((Rat.castHom ℝ).mapMatrix M) = gelfandRadius M := by
  apply Isometry.gelfandRadius_map
  apply AddMonoidHomClass.isometry_of_norm
  intro A
  have entries (i j : ι) : ‖(Rat.castHom ℝ).mapMatrix A i j‖₊ = ‖A i j‖₊ := by
    apply NNReal.eq
    exact Rat.norm_cast_real _
  simp only [Matrix.linfty_opNorm_def, entries]

omit [DecidableEq ι] in
private theorem mulVec_mono_real (A : Matrix ι ι ℝ) (nonnegative : ∀ i j, 0 ≤ A i j)
    {x y : ι → ℝ} (below : ∀ i, x i ≤ y i) (i : ι) : (A *ᵥ x) i ≤ (A *ᵥ y) i :=
  Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (below j) (nonnegative i j)

private theorem stable_forbids_supervector (A : Matrix ι ι ℝ) (nonnegative : ∀ i j, 0 ≤ A i j)
    (stable : gelfandRadius A < 1) (x : ι → ℝ) (hx : ∀ i, 0 ≤ x i) (nonzero : x ≠ 0)
    (super : ∀ i, x i ≤ (A *ᵥ x) i) : False := by
  obtain ⟨k, _, contraction⟩ := exists_norm_pow_lt_one A stable
  have powers (r : ℕ) : ∀ i, x i ≤ (A ^ r *ᵥ x) i := by
    induction r with
    | zero => simp
    | succ r ih =>
      rw [pow_succ', ← Matrix.mulVec_mulVec]
      exact fun i => (super i).trans (mulVec_mono_real A nonnegative ih i)
  have bound : ‖x‖ ≤ ‖A ^ k *ᵥ x‖ := by
    rw [pi_norm_le_iff_of_nonneg (norm_nonneg _)]
    intro i
    have h := powers k i
    calc
      ‖x i‖ = x i := Real.norm_of_nonneg (hx i)
      _ ≤ ‖(A ^ k *ᵥ x) i‖ := h.trans (le_abs_self _)
      _ ≤ ‖A ^ k *ᵥ x‖ := norm_le_pi_norm _ i
  have positive := norm_pos_iff.mpr nonzero
  nlinarith [Matrix.linfty_opNorm_mulVec (A ^ k) x, mul_pos (sub_pos.mpr contraction) positive]

private theorem super_on_component_is_fixed (M : Matrix ι ι ℚ) (nonnegative : ∀ i j, 0 ≤ M i j)
    (root : ι) (radius : lossRadius (maskedLoss M (component M root)) = 1)
    (x : ι → ℝ) (hx : ∀ i, 0 ≤ x i)
    (super : ∀ i, x i ≤ (((Rat.castHom ℝ).mapMatrix (maskedLoss M (component M root))) *ᵥ x) i) :
    ((Rat.castHom ℝ).mapMatrix (maskedLoss M (component M root))) *ᵥ x = x := by
  classical
  let C := component M root
  let N := maskedLoss M C
  let A := (Rat.castHom ℝ).mapMatrix N
  have spectral : gelfandRadius A = 1 := by
    have h : ENNReal.ofReal (gelfandRadius N) = 1 := by
      simpa only [lossRadius, spectrum.spectralRadius_eq_gelfandRadius, gelfandRadius_eq_complex] using radius
    rw [realCast_gelfandRadius]
    simpa [gelfandRadius_nonneg] using congrArg ENNReal.toReal h
  have nn (i j : ι) : 0 ≤ A i j := Rat.cast_nonneg.mpr (maskedLoss_nonnegative M nonnegative C i j)
  let attainable (i : ι) := ∃ y : ι → ℝ, (∀ r, 0 ≤ y r) ∧ (∀ r, y r ≤ (A *ᵥ y) r) ∧ y i < (A *ᵥ y) i
  have propagate {i j : ι} (hj : attainable j) (edge : 0 < A i j) : attainable i := by
    obtain ⟨y, hy, weak, strict⟩ := hj
    refine ⟨y + A *ᵥ y, fun r => add_nonneg (hy r) ((hy r).trans (weak r)), ?_, ?_⟩
    · intro r
      rw [Matrix.mulVec_add, Pi.add_apply, Pi.add_apply]
      exact add_le_add (weak r) (mulVec_mono_real A nn weak r)
    · rw [Matrix.mulVec_add, Pi.add_apply, Pi.add_apply]
      apply add_lt_add_of_le_of_lt (weak i)
      apply Finset.sum_lt_sum (fun r _ => mul_le_mul_of_nonneg_left (weak r) (nn i r))
      exact ⟨j, Finset.mem_univ _, mul_lt_mul_of_pos_left strict edge⟩
  funext i
  apply le_antisymm _ (super i)
  by_contra! strict
  have inside : i ∈ C := by
    by_contra hi
    have rowZero : (A *ᵥ x) i = 0 := by simp [A, N, maskedLoss, hi, Matrix.mulVec, dotProduct]
    exact (not_lt_of_ge (hx i)) (rowZero ▸ strict)
  have reachable (r : ι) (hr : r ∈ C) : attainable r := by
    have fromRoot := (mem_component M root r).mp hr
    have fromI := ((mem_component M root i).mp inside).2.trans fromRoot.1
    have propagatePath : ∀ {j}, LossReach M i j → LossReach M j root → attainable j := by
      intro j path back
      induction path with
      | refl => exact ⟨x, hx, super, strict⟩
      | @tail j r prior edge ih =>
        have jr : LossReach M j r := Relation.ReflTransGen.single edge
        have jBack := jr.trans back
        have jIn : j ∈ C := (mem_component M root j).mpr
          ⟨((mem_component M root i).mp inside).1.trans prior, jBack⟩
        have rIn : r ∈ C := (mem_component M root r).mpr
          ⟨((mem_component M root i).mp inside).1.trans (prior.tail edge), back⟩
        apply propagate (ih jBack)
        change 0 < ((maskedLoss M C r j : ℚ) : ℝ)
        simpa [maskedLoss, rIn, jIn] using (Rat.cast_pos.mpr edge : 0 < ((M r j : ℚ) : ℝ))
    exact propagatePath fromI fromRoot.2
  let y (j : C) := Classical.choose (reachable j j.property)
  have hy (j : C) := Classical.choose_spec (reachable j j.property)
  let z := ∑ j : C, y j
  have zNonnegative (r : ι) : 0 ≤ z r := by
    simp only [z, Finset.sum_apply]
    exact Finset.sum_nonneg fun j _ => (hy j).1 r
  have zSuper (r : ι) : z r ≤ (A *ᵥ z) r := by
    simp only [z, Matrix.mulVec_sum, Finset.sum_apply]
    exact Finset.sum_le_sum fun j _ => (hy j).2.1 r
  have zStrict (r : ι) (hr : r ∈ C) : z r < (A *ᵥ z) r := by
    simp only [z, Matrix.mulVec_sum, Finset.sum_apply]
    exact Finset.sum_lt_sum (fun j _ => (hy j).2.1 r) ⟨⟨r, hr⟩, Finset.mem_univ _, (hy ⟨r, hr⟩).2.2⟩
  let ratio (r : ι) := z r / ((A *ᵥ z) r - z r)
  have ratioNonnegative (r : ι) (hr : r ∈ C) : 0 ≤ ratio r :=
    div_nonneg (zNonnegative r) (sub_pos.mpr (zStrict r hr)).le
  let c := 1 + ∑ r ∈ C, ratio r
  have cPositive : 0 < c := by
    have h := Finset.sum_nonneg ratioNonnegative
    dsimp [c]; linarith
  let t := 1 + c⁻¹
  have oneLT : 1 < t := by dsimp [t]; linarith [inv_pos.mpr cPositive]
  have stretched (r : ι) : t * z r ≤ (A *ᵥ z) r := by
    by_cases hr : r ∈ C
    · have bound := Finset.single_le_sum ratioNonnegative hr
      have lt : ratio r < c := by dsimp [c]; linarith
      have multiplied := (div_lt_iff₀ (sub_pos.mpr (zStrict r hr))).mp lt
      have divided := (div_lt_iff₀ cPositive).mpr (by simpa [mul_comm] using multiplied)
      dsimp [t]
      rw [add_mul, one_mul, ← div_eq_inv_mul]
      linarith
    · have rowZero : (A *ᵥ z) r = 0 := by simp [A, N, maskedLoss, hr, Matrix.mulVec, dotProduct]
      have hz0 : z r = 0 := le_antisymm (rowZero ▸ zSuper r) (zNonnegative r)
      simp [hz0, rowZero]
  have zNonzero : z ≠ 0 := by
    intro zero
    have bad := zStrict i inside
    simp [zero] at bad
  let B := t⁻¹ • A
  have tPositive := zero_lt_one.trans oneLT
  have stable : gelfandRadius B < 1 := by
    rw [gelfandRadius_smul, spectral, mul_one, Real.norm_of_nonneg (inv_pos.mpr tPositive).le]
    simpa using (inv_lt_one_of_one_lt₀ oneLT)
  have hB (r j : ι) : 0 ≤ B r j := mul_nonneg (inv_pos.mpr tPositive).le (nn r j)
  apply stable_forbids_supervector B hB stable z zNonnegative zNonzero
  intro r
  have scaled := mul_le_mul_of_nonneg_left (stretched r) (inv_pos.mpr tPositive).le
  simpa [B, Matrix.smul_mulVec, mul_assoc, ne_of_gt tPositive] using scaled

/-- Only the radius-one part of Perron–Frobenius is needed here. Taking moduli of a complex
eigenvector gives a nonnegative supervector. Strictness would contradict the radius bound. -/
private theorem critical_component_fixed (M : Matrix ι ι ℚ) (nonnegative : ∀ i j, 0 ≤ M i j)
    (root : ι) (radius : lossRadius (maskedLoss M (component M root)) = 1) :
    ∃ x : ι → ℚ, (∀ i, 0 ≤ x i) ∧ (∀ i ∈ component M root, 0 < x i) ∧
      (∀ i ∉ component M root, x i = 0) ∧ maskedLoss M (component M root) *ᵥ x = x := by
  have : Nonempty ι := ⟨root⟩
  let C := component M root
  let N := maskedLoss M C
  let A := (Rat.castHom ℝ).mapMatrix N
  have nn (i j : ι) : 0 ≤ N i j := maskedLoss_nonnegative M nonnegative C i j
  obtain ⟨ev, spectral, modulus⟩ := spectrum.exists_eNorm_eq_spectralRadius ((Rat.castHom ℂ).mapMatrix N)
  have eNormOne : ‖ev‖ₑ = 1 := modulus.trans radius
  have normOne : ‖ev‖ = 1 := by
    simpa using congrArg ENNReal.toReal eNormOne
  obtain ⟨v, vNonzero, eig⟩ := exists_complex_eigenvector spectral
  let y (i : ι) := ‖v i‖
  have yNonzero : y ≠ 0 := by
    intro zero
    apply vNonzero
    funext i
    exact norm_eq_zero.mp (congrFun zero i)
  have ySuper (i : ι) : y i ≤ (A *ᵥ y) i := by
    have entryEig := congrFun eig i
    change (∑ j, (N i j : ℂ) * v j) = ev * v i at entryEig
    calc
      y i = ‖∑ j, (N i j : ℂ) * v j‖ := by rw [entryEig, norm_mul, normOne, one_mul]
      _ ≤ ∑ j, ‖(N i j : ℂ) * v j‖ := norm_sum_le _ _
      _ = (A *ᵥ y) i := by
        apply Finset.sum_congr rfl
        intro j _
        rw [norm_mul, Complex.norm_ratCast, abs_of_nonneg (Rat.cast_nonneg.mpr (nn i j))]
        rfl
  have fixed := super_on_component_is_fixed M nonnegative root radius y (fun i => norm_nonneg _) ySuper
  have singular : (1 - N).det = 0 := by
    have realSingular : (1 - A).det = 0 := Matrix.exists_mulVec_eq_zero_iff.mp
      ⟨y, yNonzero, by rw [Matrix.sub_mulVec, Matrix.one_mulVec, fixed, sub_self]⟩
    have castDet : ((1 - N).det : ℝ) = 0 := by
      change (Rat.castHom ℝ) (1 - N).det = 0
      rw [RingHom.map_det, map_sub, map_one]
      exact realSingular
    exact_mod_cast castDet
  obtain ⟨w, wNonzero, kernel⟩ := Matrix.exists_mulVec_eq_zero_iff.mpr singular
  have wFixed : N *ᵥ w = w := by
    rw [Matrix.sub_mulVec, Matrix.one_mulVec, sub_eq_zero] at kernel
    exact kernel.symm
  let x (i : ι) := |w i|
  have xNonnegative (i : ι) : 0 ≤ x i := abs_nonneg _
  have castMul (i : ι) : ((N *ᵥ x) i : ℝ) = (A *ᵥ fun j => (x j : ℝ)) i :=
    RingHom.map_mulVec (Rat.castHom ℝ) N x i
  have castSuper (i : ι) : (x i : ℝ) ≤ (A *ᵥ (fun j => (x j : ℝ))) i := by
    have entryFixed := congrFun wFixed i
    change (∑ j, N i j * w j) = w i at entryFixed
    have h : x i ≤ (N *ᵥ x) i := by
      calc
        x i = |∑ j, N i j * w j| := by rw [entryFixed]
        _ ≤ ∑ j, |N i j * w j| := Finset.abs_sum_le_sum_abs _ _
        _ = (N *ᵥ x) i := by
          apply Finset.sum_congr rfl
          intro j _
          rw [abs_mul, abs_of_nonneg (nn i j)]
    rw [← castMul i]
    exact_mod_cast h
  have realFixed := super_on_component_is_fixed M nonnegative root radius _
    (fun i => Rat.cast_nonneg.mpr (xNonnegative i)) castSuper
  have xFixed : N *ᵥ x = x := by
    funext i
    have atI := congrFun realFixed i
    change (A *ᵥ (fun j => (x j : ℝ))) i = (x i : ℝ) at atI
    rw [← castMul i] at atI
    exact_mod_cast atI
  have outside (i : ι) (hi : i ∉ C) : x i = 0 := by
    rw [← congrFun xFixed i]
    simp [N, Matrix.mulVec, dotProduct, maskedLoss, hi]
  have somePositive : ∃ i, i ∈ C ∧ 0 < x i := by
    by_contra! no
    apply wNonzero
    funext i
    apply abs_eq_zero.mp
    change x i = 0
    by_cases hi : i ∈ C
    · exact le_antisymm (no i hi) (xNonnegative i)
    · exact outside i hi
  obtain ⟨first, firstIn, firstPositive⟩ := somePositive
  have positive (i : ι) (hi : i ∈ C) : 0 < x i := by
    have travel : LossReach M first i := ((mem_component M root first).mp firstIn).2.trans
      ((mem_component M root i).mp hi).1
    have propagate : ∀ {j}, LossReach M first j → LossReach M j root → 0 < x j := by
      intro j path back
      induction path with
      | refl => exact firstPositive
      | @tail j r prior edge ih =>
        have jr : LossReach M j r := Relation.ReflTransGen.single edge
        have jBack := jr.trans back
        have jIn : j ∈ C := (mem_component M root j).mpr
          ⟨((mem_component M root first).mp firstIn).1.trans prior, jBack⟩
        have rIn : r ∈ C := (mem_component M root r).mpr
          ⟨((mem_component M root first).mp firstIn).1.trans (prior.tail edge), back⟩
        have term : 0 < N r j * x j := by
          simpa [N, maskedLoss, rIn, jIn] using mul_pos edge (ih jBack)
        have lower : N r j * x j ≤ (N *ᵥ x) r :=
          Finset.single_le_sum (fun k _ => mul_nonneg (nn r k) (xNonnegative k)) (Finset.mem_univ j)
        rw [← congrFun xFixed r]
        exact term.trans_le lower
    exact propagate travel ((mem_component M root i).mp hi).2
  exact ⟨x, xNonnegative, positive, outside, xFixed⟩

def NoIncomingLoss (M : Matrix ι ι ℚ) (S : Finset ι) : Prop :=
  ∀ i ∈ S, ∀ j ∉ S, M i j = 0

omit [Fintype ι] in
private theorem closed_reach (M : Matrix ι ι ℚ) (S : Finset ι) (closed : ClosedForLosses M S)
    {i j : ι} (hi : i ∈ S) (path : LossReach M i j) : j ∈ S := by
  induction path with
  | refl => exact hi
  | @tail a b _ edge ih =>
    by_contra h
    exact (ne_of_gt edge) (closed a ih b h)

private theorem internal_reach (M : Matrix ι ι ℚ) (root : ι) {i j : ι}
    (hi : i ∈ component M root) (hj : j ∈ component M root) :
    LossReach (maskedLoss M (component M root)) i j := by
  obtain ⟨ri, ir⟩ := (mem_component M root i).mp hi
  obtain ⟨rj, jr⟩ := (mem_component M root j).mp hj
  have path : LossReach M i j := ir.trans rj
  have walk : ∀ {k}, LossReach M i k → LossReach M k root →
      LossReach (maskedLoss M (component M root)) i k := by
    intro k prior back
    induction prior with
    | refl => exact .refl
    | @tail a b before edge ih =>
      have ab : LossReach M a b := Relation.ReflTransGen.single edge
      have aBack := ab.trans back
      have aIn := (mem_component M root a).mpr ⟨ri.trans before, aBack⟩
      have bIn := (mem_component M root b).mpr ⟨ri.trans (before.tail edge), back⟩
      exact (ih aBack).tail (by simpa [maskedLoss, aIn, bIn] using edge)
  exact walk path jr

private theorem critical_block_no_slack (M : Matrix ι ι ℚ) (nonnegative : ∀ i j, 0 ≤ M i j)
    (root : ι) (critical : lossRadius (maskedLoss M (component M root)) = 1)
    {i : ι} (hi : i ∈ component M root) :
    ¬ AttainableSlack (maskedLoss M (component M root)) i := by
  intro atI
  let C := component M root
  let N := maskedLoss M C
  have nn := maskedLoss_nonnegative M nonnegative C
  have propagate (r : ι) (path : LossReach N i r) : AttainableSlack N r := by
    induction path with
    | refl => exact atI
    | tail _ edge ih => exact slack_follows_edge N nn ih edge
  have included : C ⊆ slackRows N := by
    intro r hr
    exact (mem_slackRows N r).mpr (propagate r (internal_reach M root hi hr))
  have masked : maskedLoss N (slackRows N) = N := by
    ext a b
    by_cases caseA : a ∈ C <;> by_cases caseB : b ∈ C
    · simp [maskedLoss, included caseA, included caseB]
    · simp [maskedLoss, N, caseB]
    · simp [maskedLoss, N, caseA]
    · simp [maskedLoss, N, caseA]
  have stable := (slackRows_closed_subcritical N nn).2
  rw [masked] at stable
  change lossRadius (maskedLoss M (component M root)) < 1 at stable
  rw [critical] at stable
  exact (lt_irrefl 1) stable

private theorem critical_no_incoming_of_positive_weak (M : Matrix ι ι ℚ) (nonnegative : ∀ i j, 0 ≤ M i j)
    (x : ι → ℚ) (positive : ∀ i, 0 < x i) (weak : ∀ i, (M *ᵥ x) i ≤ x i)
    (root : ι) (critical : lossRadius (maskedLoss M (component M root)) = 1) :
    NoIncomingLoss M (component M root) := by
  let C := component M root
  let N := maskedLoss M C
  have term (r j : ι) : N r j * x j ≤ M r j * x j := by
    apply mul_le_mul_of_nonneg_right _ (positive j).le
    by_cases h : r ∈ C ∧ j ∈ C <;> simp [N, maskedLoss, h, nonnegative]
  have weakN (r : ι) : (N *ᵥ x) r ≤ x r :=
    (Finset.sum_le_sum fun j _ => term r j).trans (weak r)
  intro i hi j hj
  by_contra h
  have edge := lt_of_le_of_ne (nonnegative i j) (Ne.symm h)
  have strictTerm : N i j * x j < M i j * x j := by
    have jOut : j ∉ C := hj
    simpa [N, maskedLoss, jOut] using mul_pos edge (positive j)
  have strictSum : (N *ᵥ x) i < (M *ᵥ x) i :=
    Finset.sum_lt_sum (fun r _ => term i r) ⟨j, Finset.mem_univ _, strictTerm⟩
  have atI : AttainableSlack N i := ⟨x, fun i => (positive i).le, weakN, strictSum.trans_le (weak i)⟩
  exact critical_block_no_slack M nonnegative root critical hi atI

/-- Critical rows tie in every nonnegative weak solution, even when some weights vanish. -/
theorem critical_row_ties (M : Matrix ι ι ℚ) (nonnegative : ∀ i j, 0 ≤ M i j)
    (x : ι → ℚ) (hx : ∀ i, 0 ≤ x i) (weak : ∀ i, (M *ᵥ x) i ≤ x i)
    (root : ι) (critical : lossRadius (maskedLoss M (component M root)) = 1) :
    (M *ᵥ x) root = x root := by
  apply le_antisymm (weak root)
  by_contra! strict
  let N := maskedLoss M (component M root)
  have comparison (r : ι) : (N *ᵥ x) r ≤ (M *ᵥ x) r := by
    apply Finset.sum_le_sum
    intro j _
    apply mul_le_mul_of_nonneg_right _ (hx j)
    by_cases h : r ∈ component M root ∧ j ∈ component M root <;>
      simp [N, maskedLoss, h, nonnegative]
  exact critical_block_no_slack M nonnegative root critical (component_self M root)
    ⟨x, hx, fun r => (comparison r).trans (weak r), (comparison root).trans_lt strict⟩

private theorem subcritical_block_and_critical_complement
    (M : Matrix ι ι ℚ) (nonnegative : ∀ i j, 0 ≤ M i j) (boundary : lossRadius M = 1)
    (sources : ∀ i, lossRadius (maskedLoss M (component M i)) = 1 → NoIncomingLoss M (component M i)) :
    ∃ S : Finset ι, (∀ i, i ∈ S ↔ lossRadius (maskedLoss M (component M i)) < 1) ∧
      ClosedForLosses M S ∧ lossRadius (maskedLoss M S) < 1 ∧ PositiveComplementFixed M S := by
  classical
  let S := Finset.univ.filter fun i => lossRadius (maskedLoss M (component M i)) < 1
  have mem (i : ι) : i ∈ S ↔ lossRadius (maskedLoss M (component M i)) < 1 := by simp [S]
  have critical (i : ι) (outside : i ∉ S) : lossRadius (maskedLoss M (component M i)) = 1 := by
    have h := radius_mask_le M nonnegative (component M i)
    rw [boundary] at h
    exact h.antisymm (le_of_not_gt (fun lt => outside ((mem i).mpr lt)))
  have uniform (i : ι) {j : ι} (hj : j ∈ component M i) : j ∈ S ↔ i ∈ S := by
    simp [mem, component_eq_of_mem M hj]
  have closed : ClosedForLosses M S := by
    intro j hj i hi
    apply sources i (critical i hi) i (component_self M i) j
    exact fun member => hi ((uniform i member).mp hj)
  refine ⟨S, mem, closed, radius_mask_lt_of_components M nonnegative S
    (fun i hi j hj => (uniform i hj).mpr hi) (fun i hi => (mem i).mp hi), ?_⟩
  have witness (j : ↥(Sᶜ)) := critical_component_fixed M nonnegative j
    (critical j (Finset.mem_compl.mp j.property))
  let v (j : ↥(Sᶜ)) := Classical.choose (witness j)
  have hv (j : ↥(Sᶜ)) := Classical.choose_spec (witness j)
  let u := ∑ j : ↥(Sᶜ), v j
  refine ⟨u, ?_, ?_, ?_⟩
  · intro r hr
    simp only [u, Finset.sum_apply]
    apply Finset.sum_eq_zero
    intro j _
    exact (hv j).2.2.1 r (fun member => Finset.mem_compl.mp j.property ((uniform j member).mp hr))
  · intro r hr
    have inCompl : r ∈ Sᶜ := Finset.mem_compl.mpr hr
    let j : ↥(Sᶜ) := ⟨r, inCompl⟩
    have pos : 0 < v j r := (hv j).2.1 r (component_self M r)
    simp only [u, Finset.sum_apply]
    exact pos.trans_le (Finset.single_le_sum (fun j _ => (hv j).1 r) (Finset.mem_univ j))
  · simp only [u, Matrix.mulVec_sum]
    apply Finset.sum_congr rfl
    intro j _
    calc
      maskedLoss M Sᶜ *ᵥ v j = maskedLoss M (component M (j : ι)) *ᵥ v j := by
        funext r
        apply Finset.sum_congr rfl
        intro q _
        by_cases hq : q ∈ component M (j : ι)
        · have qOut : q ∉ S := fun hp => Finset.mem_compl.mp j.property ((uniform j hq).mp hp)
          by_cases hr : r ∈ component M (j : ι)
          · have rOut : r ∉ S := fun hp => Finset.mem_compl.mp j.property ((uniform j hr).mp hp)
            simp [maskedLoss, qOut, rOut, hq, hr]
          · by_cases rS : r ∈ S
            · simp [maskedLoss, rS, hr]
            · have cross : M r q = 0 := by
                apply sources r (critical r rS) r (component_self M r) q
                intro qr
                have same := (component_eq_of_mem M qr).symm.trans (component_eq_of_mem M hq)
                exact hr (same ▸ component_self M r)
              simp [maskedLoss, hr, cross]
        · have zero : v j q = 0 := (hv j).2.2.1 q hq
          simp [zero]
      _ = v j := (hv j).2.2.2

theorem positiveWeakWithGain_iff_criticalComponents (M : Matrix ι ι ℚ)
    (nonnegative : ∀ i j, 0 ≤ M i j) (boundary : lossRadius M = 1) :
    (∃ x, (∀ i, 0 < x i) ∧ WeakWithGain M x) ↔
      (∀ i, lossRadius (maskedLoss M (component M i)) = 1 → NoIncomingLoss M (component M i)) ∧
      ∃ i, lossRadius (maskedLoss M (component M i)) < 1 := by
  classical
  constructor
  · rintro ⟨x, positive, hx, weak, winner, strict⟩
    refine ⟨critical_no_incoming_of_positive_weak M nonnegative x positive weak, winner, ?_⟩
    have winnerIn : winner ∈ slackRows M := (mem_slackRows M winner).mpr ⟨x, hx, weak, strict⟩
    have block := slackRows_closed_subcritical M nonnegative
    have included : component M winner ⊆ slackRows M := fun j hj =>
      closed_reach M (slackRows M) block.1 winnerIn ((mem_component M winner j).mp hj).1
    have comparison (i j : ι) : maskedLoss M (component M winner) i j ≤ maskedLoss M (slackRows M) i j := by
      by_cases h : i ∈ component M winner ∧ j ∈ component M winner
      · simp [maskedLoss, h, included h.1, included h.2]
      · simpa [maskedLoss, h] using maskedLoss_nonnegative M nonnegative (slackRows M) i j
    exact (lossRadius_mono _ _ (maskedLoss_nonnegative M nonnegative _) comparison).trans_lt block.2
  · rintro ⟨sources, k, hk⟩
    obtain ⟨S, mem, closed, stable, complement⟩ :=
      subcritical_block_and_critical_complement M nonnegative boundary sources
    exact (positiveWeakWithGain_iff_closed_subcritical_and_complement M nonnegative).mpr
      ⟨S, ⟨k, (mem k).mpr hk⟩, closed, stable, complement⟩

noncomputable abbrev componentRadius (M : Matrix ι ι ℚ) (i : ι) : ENNReal :=
  lossRadius (maskedLoss M (component M i))

/-- A single positive vector attains strict slack at every subcritical row and equality
at every critical row exactly when the critical components have no incoming loss edges. -/
theorem positiveVector_componentPayoffs_iff (M : Matrix ι ι ℚ)
    (nonnegative : ∀ i j, 0 ≤ M i j) (boundary : lossRadius M = 1) :
    (∃ x : ι → ℚ, (∀ i, 0 < x i) ∧
      (∀ i, componentRadius M i < 1 → (M *ᵥ x) i < x i) ∧
      (∀ i, componentRadius M i = 1 → (M *ᵥ x) i = x i)) ↔
      ∀ i, componentRadius M i = 1 → NoIncomingLoss M (component M i) := by
  constructor
  · rintro ⟨x, positive, gains, ties⟩
    have weak (i : ι) : (M *ᵥ x) i ≤ x i := by
      have bound := radius_mask_le M nonnegative (component M i)
      rw [boundary] at bound
      rcases lt_or_eq_of_le bound with h | h
      · exact (gains i h).le
      · exact (ties i h).le
    exact critical_no_incoming_of_positive_weak M nonnegative x positive weak
  · intro sources
    obtain ⟨S, mem, closed, stable, complement⟩ :=
      subcritical_block_and_critical_complement M nonnegative boundary sources
    obtain ⟨x, positive, gains, ties⟩ :=
      positive_vector_with_prescribed_slack M nonnegative S closed stable complement
    refine ⟨x, positive, fun i h => gains i ((mem i).mpr h), fun i h => ties i ?_⟩
    exact fun hi => (lt_irrefl (1 : ENNReal)) (h ▸ (mem i).mp hi)

private theorem det_one_sub_ne_zero (M : Matrix ι ι ℚ) (stable : lossRadius M < 1) :
    (1 - M).det ≠ 0 := by
  intro singular
  let A := (Rat.castHom ℂ).mapMatrix M
  have castDet : (1 - A).det = 0 := by
    have h : (Rat.castHom ℂ) (1 - M).det = 0 := by rw [singular, map_zero]
    rwa [RingHom.map_det, map_sub, map_one] at h
  have spectral : (1 : ℂ) ∈ spectrum ℂ A := by
    rw [spectrum.mem_iff, map_one, Matrix.isUnit_iff_isUnit_det, castDet]
    exact not_isUnit_zero
  have bound : ‖(1 : ℂ)‖ₑ ≤ lossRadius M := by
    rw [lossRadius, spectralRadius_def, quasispectrum_eq_spectrum_union_zero]
    exact le_iSup_of_le 1 (le_iSup_of_le (Or.inl spectral) le_rfl)
  exact (not_le_of_gt stable) (by simpa using bound)

private theorem stable_fixed_eq_zero (M : Matrix ι ι ℚ) (stable : lossRadius M < 1)
    {x : ι → ℚ} (fixed : M *ᵥ x = x) : x = 0 := by
  by_contra h
  have kernel : (1 - M) *ᵥ x = 0 := by rw [Matrix.sub_mulVec, Matrix.one_mulVec, fixed, sub_self]
  exact det_one_sub_ne_zero M stable (Matrix.exists_mulVec_eq_zero_iff.mp ⟨x, h, kernel⟩)

private theorem stable_solve_nonnegative (M : Matrix ι ι ℚ) (nn : ∀ i j, 0 ≤ M i j)
    (stable : lossRadius M < 1) (b : ι → ℚ) (hb : ∀ i, 0 ≤ b i) :
    ∃ y : ι → ℚ, (∀ i, 0 ≤ y i) ∧ y = M *ᵥ y + b := by
  let y := (1 - M)⁻¹ *ᵥ b
  have kernel : (1 - M) *ᵥ y = b := by
    change (1 - M) *ᵥ ((1 - M)⁻¹ *ᵥ b) = b
    rw [Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv _ (isUnit_iff_ne_zero.mpr (det_one_sub_ne_zero M stable)),
      Matrix.one_mulVec]
  have solve : y = M *ᵥ y + b := by
    rw [Matrix.sub_mulVec, Matrix.one_mulVec, sub_eq_iff_eq_add] at kernel
    simpa [add_comm] using kernel
  obtain ⟨z, hz, strict⟩ := subinvariant_of_gelfandRadius_lt M nn
    ((gelfandRadius_lt_one_iff_complex M).mpr stable)
  have zPositive (i : ι) : 0 < z i :=
    (Finset.sum_nonneg fun j _ => mul_nonneg (nn i j) (hz j)).trans_lt (strict i)
  refine ⟨y, ?_, solve⟩
  intro i
  by_contra! negative
  obtain ⟨j, _, minimum⟩ := Finset.exists_min_image Finset.univ (fun r => y r / z r)
    (show (Finset.univ : Finset ι).Nonempty from ⟨i, Finset.mem_univ i⟩)
  let t := y j / z j
  have tNegative : t < 0 :=
    (minimum i (Finset.mem_univ i)).trans_lt (div_neg_of_neg_of_pos negative (zPositive i))
  have lower (r : ι) : t * z r ≤ y r :=
    (le_div_iff₀ (zPositive r)).mp (minimum r (Finset.mem_univ r))
  have comparison : t * (M *ᵥ z) j ≤ (M *ᵥ y) j := by
    simp only [Matrix.mulVec, dotProduct, Finset.mul_sum]
    apply Finset.sum_le_sum
    intro r _
    simpa [mul_left_comm, mul_assoc, mul_comm] using mul_le_mul_of_nonneg_left (lower r) (nn j r)
  have same : t * z j = y j := div_mul_cancel₀ _ (ne_of_gt (zPositive j))
  have impossible : y j < (M *ᵥ y) j := by
    rw [← same]
    exact (mul_lt_mul_of_neg_left (strict j) tNegative).trans_le comparison
  have atJ : y j = (M *ᵥ y) j + b j := congrFun solve j
  linarith [hb j]

def GainsExactly (M : Matrix ι ι ℚ) (W : Finset ι) (x : ι → ℚ) : Prop :=
  (∀ i, 0 < x i) ∧ (∀ i ∈ W, (M *ᵥ x) i < x i) ∧ (∀ i ∉ W, (M *ᵥ x) i = x i)

def RealizesSlack (M : Matrix ι ι ℚ) (s : ι → ℚ) (x : ι → ℚ) : Prop :=
  (∀ i, 0 < x i) ∧ ∀ i, x i - (M *ᵥ x) i = s i

/-- The starting vertices are the critical components and the selected winners. -/
def ReachableFromGains (M : Matrix ι ι ℚ) (W : Finset ι) (i : ι) : Prop :=
  ∃ j, (componentRadius M j = 1 ∨ j ∈ W) ∧ LossReach M j i

private theorem realizesSlack_of_reachability (M : Matrix ι ι ℚ) (nn : ∀ i j, 0 ≤ M i j)
    (boundary : lossRadius M = 1) (s : ι → ℚ) (hs : ∀ i, 0 ≤ s i)
    (sources : ∀ i, componentRadius M i = 1 → NoIncomingLoss M (component M i))
    (onlySubcritical : ∀ i, 0 < s i → componentRadius M i < 1)
    (reaches : ∀ i, ReachableFromGains M (Finset.univ.filter fun j => 0 < s j) i) :
    ∃ x, RealizesSlack M s x := by
  classical
  obtain ⟨S, mem, closed, stable, u, zeroOn, positiveOff, uFixed⟩ :=
    subcritical_block_and_critical_complement M nn boundary sources
  have sZeroOff (r : ι) (hr : r ∉ S) : s r = 0 := by
    by_contra h
    exact hr ((mem r).mpr (onlySubcritical r (lt_of_le_of_ne (hs r) (Ne.symm h))))
  have hu (r : ι) : 0 ≤ u r := by
    by_cases h : r ∈ S
    · simp [zeroOn r h]
    · exact (positiveOff r h).le
  let b (r : ι) := (if r ∈ S then (M *ᵥ u) r else 0) + s r
  have hb (r : ι) : 0 ≤ b r := by
    have term : 0 ≤ (M *ᵥ u) r := Finset.sum_nonneg fun j _ => mul_nonneg (nn r j) (hu j)
    by_cases hr : r ∈ S
    · simpa [b, hr] using add_nonneg term (hs r)
    · simpa [b, hr] using hs r
  obtain ⟨y, hy, solve⟩ := stable_solve_nonnegative _ (maskedLoss_nonnegative M nn S) stable b hb
  have yZero (r : ι) (hr : r ∉ S) : y r = 0 := by
    simpa [b, Matrix.mulVec, dotProduct, maskedLoss, hr, sZeroOff r hr] using congrFun solve r
  have yRestricted : restrict S y = y := by
    funext r
    by_cases hr : r ∈ S <;> simp [restrict, hr, yZero]
  let x := u + y
  have slack (r : ι) : x r - (M *ᵥ x) r = s r := by
    rw [Matrix.mulVec_add]
    change u r + y r - ((M *ᵥ u) r + (M *ᵥ y) r) = s r
    by_cases hr : r ∈ S
    · have masked := mulVec_restrict_in M S y hr
      rw [yRestricted] at masked
      have yRow := congrFun solve r
      change y r = (maskedLoss M S *ᵥ y) r + b r at yRow
      rw [← masked] at yRow
      rw [zeroOn r hr, zero_add, yRow]
      simp only [b, ite_eq_left hr]
      ring
    · have uRow : (M *ᵥ u) r = u r := by rw [← complement_rows M S u zeroOn hr, uFixed]
      have yRow := mulVec_restrict_out M S y closed hr
      rw [yRestricted] at yRow
      simp [uRow, yRow, yZero r hr, sZeroOff r hr]
  have xNonnegative (r : ι) : 0 ≤ x r := add_nonneg (hu r) (hy r)
  have weak (r : ι) : (M *ᵥ x) r ≤ x r := by
    have h := slack r
    linarith [hs r]
  have seedPositive (r : ι)
      (seed : componentRadius M r = 1 ∨ r ∈ Finset.univ.filter fun j => 0 < s j) : 0 < x r := by
    rcases seed with critical | win
    · have off : r ∉ S := fun hr => (lt_irrefl (1 : ENNReal)) (critical ▸ (mem r).mp hr)
      exact add_pos_of_pos_of_nonneg (positiveOff r off) (hy r)
    · have pos : 0 < s r := (Finset.mem_filter.mp win).2
      have h := slack r
      have below : 0 ≤ (M *ᵥ x) r := Finset.sum_nonneg fun j _ => mul_nonneg (nn r j) (xNonnegative j)
      linarith
  have positive (r : ι) : 0 < x r := by
    obtain ⟨j, seed, path⟩ := reaches r
    induction path with
    | refl => exact seedPositive j seed
    | @tail a c _ edge ih =>
      have lower : M c a * x a ≤ (M *ᵥ x) c :=
        Finset.single_le_sum (fun j _ => mul_nonneg (nn c j) (xNonnegative j)) (Finset.mem_univ a)
      exact (mul_pos edge ih).trans_le (lower.trans (weak c))
  exact ⟨x, positive, slack⟩

theorem gainsExactly_iff_reachability (M : Matrix ι ι ℚ) (nn : ∀ i j, 0 ≤ M i j)
    (boundary : lossRadius M = 1) (W : Finset ι) :
    (∃ x, GainsExactly M W x) ↔
      (∀ i, componentRadius M i = 1 → NoIncomingLoss M (component M i)) ∧
      (∀ i ∈ W, componentRadius M i < 1) ∧ ∀ i, ReachableFromGains M W i := by
  classical
  constructor
  · rintro ⟨x, hx, strict, equal⟩
    have weak (i : ι) : (M *ᵥ x) i ≤ x i := by
      by_cases hi : i ∈ W
      · exact (strict i hi).le
      · exact (equal i hi).le
    refine ⟨critical_no_incoming_of_positive_weak M nn x hx weak, ?_, ?_⟩
    · intro i hi
      have bound := (radius_mask_le M nn (component M i)).trans_eq boundary
      refine lt_of_le_of_ne bound fun critical => ?_
      exact (ne_of_lt (strict i hi)) (critical_row_ties M nn x (fun r => (hx r).le) weak i critical)
    · intro i
      by_contra missing
      let U := Finset.univ.filter fun r => ¬ ReachableFromGains M W r
      have mem (r : ι) : r ∈ U ↔ ¬ ReachableFromGains M W r := by simp [U]
      have union (r : ι) (hr : r ∈ U) : component M r ⊆ U := by
        intro j hj
        apply (mem j).mpr
        rintro ⟨k, seed, path⟩
        exact (mem r).mp hr ⟨k, seed, path.trans ((mem_component M r j).mp hj).2⟩
      have subcritical (r : ι) (hr : r ∈ U) : componentRadius M r < 1 := by
        refine lt_of_le_of_ne ((radius_mask_le M nn (component M r)).trans_eq boundary) fun critical => ?_
        exact (mem r).mp hr ⟨r, Or.inl critical, .refl⟩
      have stable := radius_mask_lt_of_components M nn U union subcritical
      have noIncoming : NoIncomingLoss M U := by
        intro r hr j hj
        by_contra h
        obtain ⟨k, seed, path⟩ := not_not.mp (fun absent => hj ((mem j).mpr absent))
        exact (mem r).mp hr ⟨k, seed, path.tail (lt_of_le_of_ne (nn r j) (Ne.symm h))⟩
      let y := restrict U x
      have fixed : maskedLoss M U *ᵥ y = y := by
        funext r
        by_cases hr : r ∈ U
        · have noGain : r ∉ W := fun gain => (mem r).mp hr ⟨r, Or.inr gain, .refl⟩
          have row : (maskedLoss M U *ᵥ y) r = (M *ᵥ x) r := by
            apply Finset.sum_congr rfl
            intro j _
            by_cases hj : j ∈ U
            · simp [y, restrict, maskedLoss, hr, hj]
            · simp [maskedLoss, hr, hj, noIncoming r hr j hj]
          rw [row, equal r noGain]
          simp [y, restrict, hr]
        · simp [Matrix.mulVec, dotProduct, maskedLoss, y, restrict, hr]
      have zero := stable_fixed_eq_zero _ stable fixed
      have hi := (mem i).mpr missing
      have atI := congrFun zero i
      have impossible : x i = 0 := by simpa [y, restrict, hi] using atI
      exact (ne_of_gt (hx i)) impossible
  · rintro ⟨sources, onlySubcritical, reaches⟩
    let s : ι → ℚ := fun r => if r ∈ W then 1 else 0
    have hs (r : ι) : 0 ≤ s r := by by_cases hr : r ∈ W <;> simp [s, hr]
    have support : (Finset.univ.filter fun j => 0 < s j) = W := by
      ext j
      by_cases hj : j ∈ W <;> simp [s, hj]
    have sub (r : ι) (hr : 0 < s r) : componentRadius M r < 1 := by
      apply onlySubcritical r
      by_contra h
      simp [s, h] at hr
    obtain ⟨x, positive, slack⟩ := realizesSlack_of_reachability M nn boundary s hs sources sub (support ▸ reaches)
    refine ⟨x, positive, ?_, ?_⟩
    · intro r hr
      have h := slack r
      simp [s, hr] at h
      linarith
    · intro r hr
      exact (sub_eq_zero.mp (by simpa [s, hr] using slack r)).symm

theorem realizesSlack_iff_reachability (M : Matrix ι ι ℚ) (nn : ∀ i j, 0 ≤ M i j)
    (boundary : lossRadius M = 1) (s : ι → ℚ) (hs : ∀ i, 0 ≤ s i) :
    (∃ x, RealizesSlack M s x) ↔
      (∀ i, componentRadius M i = 1 → NoIncomingLoss M (component M i)) ∧
      (∀ i, 0 < s i → componentRadius M i < 1) ∧
      ∀ i, ReachableFromGains M (Finset.univ.filter fun j => 0 < s j) i := by
  let W := Finset.univ.filter fun j => 0 < s j
  constructor
  · rintro ⟨x, positive, slack⟩
    have exact : GainsExactly M W x := by
      refine ⟨positive, ?_, ?_⟩
      · intro i hi
        have pos : 0 < s i := (Finset.mem_filter.mp hi).2
        linarith [slack i]
      · intro i hi
        have zero : s i = 0 := le_antisymm (not_lt.mp (by simpa [W] using hi)) (hs i)
        linarith [slack i]
    obtain ⟨sources, onlySubcritical, reaches⟩ := (gainsExactly_iff_reachability M nn boundary W).mp ⟨x, exact⟩
    exact ⟨sources, fun i hi => onlySubcritical i (Finset.mem_filter.mpr ⟨Finset.mem_univ i, hi⟩), reaches⟩
  · rintro ⟨sources, onlySubcritical, reaches⟩
    exact realizesSlack_of_reachability M nn boundary s hs sources onlySubcritical reaches

omit [DecidableEq ι] in
private theorem reaches_from_source_component (M : Matrix ι ι ℚ) (nn : ∀ i j, 0 ≤ M i j) (i : ι) :
    ∃ j, LossReach M j i ∧ NoIncomingLoss M (component M j) := by
  classical
  let prior (r : ι) := Finset.univ.filter fun k => LossReach M k r
  have mem (r k : ι) : k ∈ prior r ↔ LossReach M k r := by simp [prior]
  have nonempty : (prior i).Nonempty := ⟨i, (mem i i).mpr .refl⟩
  obtain ⟨j, hj, minimal⟩ := Finset.exists_min_image (prior i) (fun r => (prior r).card) nonempty
  have ji := (mem i j).mp hj
  refine ⟨j, ji, ?_⟩
  intro r hr k hk
  by_contra h
  have edge : LossReach M k r := Relation.ReflTransGen.single (lt_of_le_of_ne (nn r k) (Ne.symm h))
  have kj := edge.trans ((mem_component M j r).mp hr).2
  have subset : prior k ⊆ prior j := fun q hq => (mem j q).mpr (((mem k q).mp hq).trans kj)
  have missing : j ∉ prior k := fun h => hk ((mem_component M j k).mpr ⟨(mem k j).mp h, kj⟩)
  have present := (mem j j).mpr .refl
  have smaller := Finset.card_lt_card (Finset.ssubset_iff_subset_ne.mpr
    ⟨subset, fun eq => missing (eq.symm ▸ present)⟩)
  exact (not_lt_of_ge (minimal k ((mem i k).mpr (kj.trans ji)))) smaller

theorem reachableFromGains_iff_source_hits (M : Matrix ι ι ℚ) (nn : ∀ i j, 0 ≤ M i j)
    (boundary : lossRadius M = 1) (W : Finset ι) :
    (∀ i, ReachableFromGains M W i) ↔
      ∀ i, componentRadius M i < 1 → NoIncomingLoss M (component M i) →
        ∃ j ∈ component M i, j ∈ W := by
  constructor
  · intro reachable i subcritical source
    obtain ⟨j, seed, path⟩ := reachable i
    have noOutside {r k : ι} (travel : LossReach M r k) (inside : k ∈ component M i) : r ∈ component M i := by
      induction travel with
      | refl => exact inside
      | @tail a b _ edge ih =>
        apply ih
        by_contra outside
        exact (ne_of_gt edge) (source b inside a outside)
    have inside := noOutside path (component_self M i)
    refine ⟨j, inside, ?_⟩
    rcases seed with critical | win
    · rw [componentRadius, component_eq_of_mem M inside] at critical
      exact ((ne_of_lt subcritical) critical).elim
    · exact win
  · intro hit i
    obtain ⟨j, path, source⟩ := reaches_from_source_component M nn i
    have bound := (radius_mask_le M nn (component M j)).trans_eq boundary
    rcases lt_or_eq_of_le bound with subcritical | critical
    · obtain ⟨k, inside, win⟩ := hit j subcritical source
      exact ⟨k, Or.inr win, ((mem_component M j k).mp inside).2.trans path⟩
    · exact ⟨j, Or.inl critical, path⟩

theorem lossRadius_le_one_of_positive_weak (M : Matrix ι ι ℚ) (nn : ∀ i j, 0 ≤ M i j)
    (x : ι → ℚ) (positive : ∀ i, 0 < x i) (weak : ∀ i, (M *ᵥ x) i ≤ x i) :
    lossRadius M ≤ 1 := by
  rw [lossRadius, spectrum.spectralRadius_eq_gelfandRadius, gelfandRadius_eq_complex, ← ENNReal.ofReal_one]
  exact ENNReal.ofReal_le_ofReal (gelfandRadius_le_of_weak_subinvariant M nn x positive weak)

noncomputable def subcriticalSet (M : Matrix ι ι ℚ) : Finset ι := by
  classical
  exact Finset.univ.filter fun i => componentRadius M i < 1

private theorem mem_subcriticalSet (M : Matrix ι ι ℚ) (i : ι) :
    i ∈ subcriticalSet M ↔ componentRadius M i < 1 := by
  classical
  simp [subcriticalSet]

private theorem exists_critical_of_radius_one (M : Matrix ι ι ℚ) (nn : ∀ i j, 0 ≤ M i j)
    (boundary : lossRadius M = 1) : ∃ i, i ∉ subcriticalSet M := by
  by_contra allSub
  push Not at allSub
  have union (r : ι) (_ : r ∈ (Finset.univ : Finset ι)) : component M r ⊆ Finset.univ :=
    fun _ _ => Finset.mem_univ _
  have sub (r : ι) (_ : r ∈ (Finset.univ : Finset ι)) : componentRadius M r < 1 :=
    (mem_subcriticalSet M r).mp (allSub r)
  have stable := radius_mask_lt_of_components M nn Finset.univ union sub
  have fullMask : maskedLoss M Finset.univ = M := by ext i j; simp [maskedLoss]
  rw [fullMask, boundary] at stable
  exact lt_irrefl _ stable

private theorem stable_unique_solve (M : Matrix ι ι ℚ) (stable : lossRadius M < 1)
    {x b : ι → ℚ} (h : (1 - M) *ᵥ x = b) : x = (1 - M)⁻¹ *ᵥ b := by
  have inv : (1 - M)⁻¹ * (1 - M) = 1 :=
    Matrix.nonsing_inv_mul _ (isUnit_iff_ne_zero.mpr (det_one_sub_ne_zero M stable))
  rw [← h, Matrix.mulVec_mulVec, inv, Matrix.one_mulVec]

theorem realizesSlack_exactScale_iff (M : Matrix ι ι ℚ) (nn : ∀ i j, 0 ≤ M i j)
    (boundary : lossRadius M = 1) (s : ι → ℚ) (hs : ∀ i, 0 ≤ s i)
    (sources : ∀ i, componentRadius M i = 1 → NoIncomingLoss M (component M i))
    (onlySubcritical : ∀ i, 0 < s i → componentRadius M i < 1)
    (reaches : ∀ i, ReachableFromGains M (Finset.univ.filter fun j => 0 < s j) i)
    (c : ℚ) (cPos : 0 < c) :
    (∃ x, RealizesSlack M (c • s) x ∧ ∑ i, x i = 1) ↔
      c * ∑ i, ((1 - maskedLoss M (subcriticalSet M))⁻¹ *ᵥ s) i < 1 := by
  classical
  obtain ⟨S, mem, closed, stable, u, zeroOn, positiveOff, uFixed⟩ :=
    subcritical_block_and_critical_complement M nn boundary sources
  have sameS : S = subcriticalSet M := by
    ext i
    rw [mem i, mem_subcriticalSet M i]
  rw [← sameS]
  let y₀ := (1 - maskedLoss M S)⁻¹ *ᵥ s
  have sZeroOff (r : ι) (hr : r ∉ S) : s r = 0 := by
    by_contra h
    exact hr ((mem r).mpr (onlySubcritical r (lt_of_le_of_ne (hs r) (Ne.symm h))))
  have hy₀_ex := stable_solve_nonnegative _ (maskedLoss_nonnegative M nn S) stable s hs
  obtain ⟨y₀', hy₀'_nn, hy₀'_eq⟩ := hy₀_ex
  have y₀_eq_y₀' : y₀ = y₀' := by
    apply (stable_unique_solve _ stable _).symm
    rw [Matrix.sub_mulVec, Matrix.one_mulVec, sub_eq_iff_eq_add]
    simpa [add_comm] using hy₀'_eq
  have hy₀ (r : ι) : 0 ≤ y₀ r := y₀_eq_y₀' ▸ hy₀'_nn r
  have y₀_solve : y₀ = maskedLoss M S *ᵥ y₀ + s := y₀_eq_y₀' ▸ hy₀'_eq
  have y₀_kernel : (1 - maskedLoss M S) *ᵥ y₀ = s := by
    rw [Matrix.sub_mulVec, Matrix.one_mulVec, sub_eq_iff_eq_add]
    simpa [add_comm] using y₀_solve
  have y₀Zero (r : ι) (hr : r ∉ S) : y₀ r = 0 := by
    simpa [Matrix.mulVec, dotProduct, maskedLoss, hr, sZeroOff r hr] using congrFun y₀_solve r
  have y₀Restricted : restrict S y₀ = y₀ := by
    funext r
    by_cases hr : r ∈ S <;> simp [restrict, hr, y₀Zero]
  have y₀Slack (r : ι) : y₀ r - (M *ᵥ y₀) r = s r := by
    by_cases hr : r ∈ S
    · have masked := mulVec_restrict_in M S y₀ hr
      rw [y₀Restricted] at masked
      have row := congrFun y₀_solve r
      change y₀ r = (maskedLoss M S *ᵥ y₀) r + s r at row
      rw [← masked] at row
      linarith
    · have row := mulVec_restrict_out M S y₀ closed hr
      rw [y₀Restricted] at row
      simp [row, y₀Zero r hr, sZeroOff r hr]
  obtain ⟨k, hk⟩ := exists_critical_of_radius_one M nn boundary
  rw [← sameS] at hk
  constructor
  · rintro ⟨x, ⟨positive, slack⟩, sumOne⟩
    let xS := restrict S x
    let xT := restrict Sᶜ x
    have xSplit : x = xS + xT := by
      funext r
      by_cases hr : r ∈ S <;> simp [xS, xT, restrict, hr]
    let bT (r : ι) := if r ∈ S then (M *ᵥ xT) r else 0
    have hbT (r : ι) : 0 ≤ bT r := by
      by_cases hr : r ∈ S
      · simp only [bT, hr, ↓reduceIte]
        exact Finset.sum_nonneg fun j _ =>
          mul_nonneg (nn r j) (by by_cases hj : j ∈ Sᶜ <;> simp [xT, restrict, hj, (positive j).le])
      · simp [bT, hr]
    have diffEq : (1 - maskedLoss M S) *ᵥ (xS - c • y₀) = bT := by
      rw [Matrix.mulVec_sub, Matrix.mulVec_smul, y₀_kernel]
      funext r
      by_cases hr : r ∈ S
      · have mSplit : (M *ᵥ x) r = (maskedLoss M S *ᵥ x) r + (M *ᵥ xT) r := by
          have h1 : (M *ᵥ x) r = (M *ᵥ xS) r + (M *ᵥ xT) r := by
            rw [xSplit, Matrix.mulVec_add]; rfl
          rw [h1, mulVec_restrict_in M S x hr]
        have xRow : (1 - maskedLoss M S) *ᵥ xS = fun q => xS q - (maskedLoss M S *ᵥ xS) q := by
          rw [Matrix.sub_mulVec, Matrix.one_mulVec]; rfl
        have mSame : (maskedLoss M S *ᵥ xS) r = (maskedLoss M S *ᵥ x) r := by
          apply Finset.sum_congr rfl
          intro j _
          by_cases hj : j ∈ S <;> simp [maskedLoss, xS, restrict, hr, hj]
        have hRow := congrFun xRow r
        have hSlack := slack r
        simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, bT, hr, ↓reduceIte] at hRow hSlack ⊢
        rw [hRow, mSame]
        simp only [xS, restrict, hr, ↓reduceIte]
        linarith
      · have zeroMask : (maskedLoss M S *ᵥ xS) r = 0 := by
          simp [Matrix.mulVec, dotProduct, maskedLoss, hr]
        simp [Matrix.sub_mulVec, Matrix.one_mulVec, xS, restrict, hr, zeroMask, sZeroOff r hr, bT]
    obtain ⟨w, hw, wEq⟩ := stable_solve_nonnegative _ (maskedLoss_nonnegative M nn S) stable bT hbT
    have diffNonneg (r : ι) : 0 ≤ (xS - c • y₀) r := by
      have eq1 : xS - c • y₀ = (1 - maskedLoss M S)⁻¹ *ᵥ bT := stable_unique_solve _ stable diffEq
      have eq2 : w = (1 - maskedLoss M S)⁻¹ *ᵥ bT := by
        apply stable_unique_solve _ stable
        rw [Matrix.sub_mulVec, Matrix.one_mulVec, sub_eq_iff_eq_add]
        simpa [add_comm] using wEq
      rw [eq1, ← eq2]
      exact hw r
    have leS (r : ι) : c * y₀ r ≤ xS r := by
      have h := diffNonneg r
      simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, sub_nonneg] at h
      exact h
    have sumBound : c * ∑ i, y₀ i ≤ ∑ i, xS i := by
      rw [Finset.mul_sum]
      exact Finset.sum_le_sum fun i _ => leS i
    have xT_nonneg (i : ι) : 0 ≤ xT i := by
      by_cases hi : i ∈ Sᶜ <;> simp [xT, restrict, hi, (positive i).le]
    have xT_pos : 0 < ∑ i, xT i := by
      have hk' : k ∈ Sᶜ := Finset.mem_compl.mpr hk
      have lower : xT k ≤ ∑ i, xT i := Finset.single_le_sum (fun i _ => xT_nonneg i) (Finset.mem_univ k)
      have posK : 0 < xT k := by simpa [xT, restrict, hk'] using positive k
      exact posK.trans_le lower
    have totalSplit : ∑ i, x i = (∑ i, xS i) + ∑ i, xT i := by
      rw [← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl
      intro i _
      exact congrFun xSplit i
    change c * ∑ i, y₀ i < 1
    linarith
  · intro bound
    have hu (r : ι) : 0 ≤ u r := by
      by_cases h : r ∈ S
      · simp [zeroOn r h]
      · exact (positiveOff r h).le
    let b₀ (r : ι) := if r ∈ S then (M *ᵥ u) r else 0
    have hb₀ (r : ι) : 0 ≤ b₀ r := by
      by_cases hr : r ∈ S
      · simp only [b₀, hr, ↓reduceIte]
        exact Finset.sum_nonneg fun j _ => mul_nonneg (nn r j) (hu j)
      · simp [b₀, hr]
    obtain ⟨yu, hyu, yuSolve⟩ := stable_solve_nonnegative _ (maskedLoss_nonnegative M nn S) stable b₀ hb₀
    have yuZero (r : ι) (hr : r ∉ S) : yu r = 0 := by
      simpa [b₀, Matrix.mulVec, dotProduct, maskedLoss, hr] using congrFun yuSolve r
    have yuRestricted : restrict S yu = yu := by
      funext r
      by_cases hr : r ∈ S <;> simp [restrict, hr, yuZero]
    let x₀ := u + yu
    have hx₀ (r : ι) : 0 ≤ x₀ r := add_nonneg (hu r) (hyu r)
    have x₀Fixed (r : ι) : x₀ r - (M *ᵥ x₀) r = 0 := by
      rw [Matrix.mulVec_add]
      change u r + yu r - ((M *ᵥ u) r + (M *ᵥ yu) r) = 0
      by_cases hr : r ∈ S
      · have masked := mulVec_restrict_in M S yu hr
        rw [yuRestricted] at masked
        have row := congrFun yuSolve r
        change yu r = (maskedLoss M S *ᵥ yu) r + b₀ r at row
        rw [← masked] at row
        rw [zeroOn r hr, zero_add, row]
        simp only [b₀, hr, ↓reduceIte]
        ring
      · have uRow : (M *ᵥ u) r = u r := by rw [← complement_rows M S u zeroOn hr, uFixed]
        have yRow := mulVec_restrict_out M S yu closed hr
        rw [yuRestricted] at yRow
        simp [uRow, yRow, yuZero r hr]
    have mass₀Pos : 0 < ∑ i, x₀ i := by
      have lower : x₀ k ≤ ∑ i, x₀ i := Finset.single_le_sum (fun i _ => hx₀ i) (Finset.mem_univ k)
      have posK : 0 < x₀ k := add_pos_of_pos_of_nonneg (positiveOff k hk) (hyu k)
      exact posK.trans_le lower
    let t := (1 - c * ∑ i, y₀ i) / ∑ i, x₀ i
    have tPos : 0 < t := div_pos (sub_pos.mpr bound) mass₀Pos
    let x := t • x₀ + c • y₀
    have hx (r : ι) : 0 ≤ x r :=
      add_nonneg (mul_nonneg tPos.le (hx₀ r)) (mul_nonneg cPos.le (hy₀ r))
    have xSlack (r : ι) : x r - (M *ᵥ x) r = (c • s) r := by
      rw [Matrix.mulVec_add, Matrix.mulVec_smul, Matrix.mulVec_smul]
      change t * x₀ r + c * y₀ r - (t * (M *ᵥ x₀) r + c * (M *ᵥ y₀) r) = c * s r
      have h0 := x₀Fixed r
      have h1 := y₀Slack r
      linear_combination t * h0 + c * h1
    have weak (r : ι) : (M *ᵥ x) r ≤ x r := by
      have h := xSlack r
      have hcs : 0 ≤ (c • s) r := mul_nonneg cPos.le (hs r)
      linarith
    have seedPositive (r : ι)
        (seed : componentRadius M r = 1 ∨ r ∈ Finset.univ.filter fun j => 0 < s j) : 0 < x r := by
      rcases seed with critical | win
      · have off : r ∉ S := fun hr => (lt_irrefl (1 : ENNReal)) (critical ▸ (mem r).mp hr)
        have txPos : 0 < t * x₀ r := mul_pos tPos (add_pos_of_pos_of_nonneg (positiveOff r off) (hyu r))
        exact add_pos_of_pos_of_nonneg txPos (mul_nonneg cPos.le (hy₀ r))
      · have pos : 0 < s r := (Finset.mem_filter.mp win).2
        have h := xSlack r
        have hcs : 0 < (c • s) r := mul_pos cPos pos
        have below : 0 ≤ (M *ᵥ x) r := Finset.sum_nonneg fun j _ => mul_nonneg (nn r j) (hx j)
        linarith
    have positive (r : ι) : 0 < x r := by
      obtain ⟨j, seed, path⟩ := reaches r
      induction path with
      | refl => exact seedPositive j seed
      | @tail a d _ edge ih =>
        have lower : M d a * x a ≤ (M *ᵥ x) d :=
          Finset.single_le_sum (fun j _ => mul_nonneg (nn d j) (hx j)) (Finset.mem_univ a)
        exact (mul_pos edge ih).trans_le (lower.trans (weak d))
    refine ⟨x, ⟨positive, xSlack⟩, ?_⟩
    have sumX : ∑ i, x i = t * (∑ i, x₀ i) + c * ∑ i, y₀ i := by
      simp only [x, Pi.add_apply, Pi.smul_apply, smul_eq_mul, Finset.sum_add_distrib, ← Finset.mul_sum]
    rw [sumX]
    dsimp [t]
    rw [div_mul_cancel₀ _ (ne_of_gt mass₀Pos)]
    ring

theorem weakRealizesSlack_iff_reachable_subcritical (M : Matrix ι ι ℚ) (nn : ∀ i j, 0 ≤ M i j)
    (s : ι → ℚ) (hs : ∀ i, 0 ≤ s i) :
    (∃ x : ι → ℚ, (∀ i, 0 ≤ x i) ∧ ∀ i, x i - (M *ᵥ x) i = s i) ↔
      ∀ j, 0 < s j → ∀ i, LossReach M j i → componentRadius M i < 1 := by
  classical
  let R := Finset.univ.filter fun i => ∃ j, 0 < s j ∧ LossReach M j i
  have memR (i : ι) : i ∈ R ↔ ∃ j, 0 < s j ∧ LossReach M j i := by simp [R]
  have closedR : ClosedForLosses M R := by
    intro j hj i hi
    by_contra h
    obtain ⟨k, hsk, path⟩ := (memR j).mp hj
    exact hi ((memR i).mpr ⟨k, hsk, path.tail (lt_of_le_of_ne (nn i j) (Ne.symm h))⟩)
  have unionR (r : ι) (hr : r ∈ R) : component M r ⊆ R := by
    intro q hq
    obtain ⟨k, hsk, path⟩ := (memR r).mp hr
    exact (memR q).mpr ⟨k, hsk, path.trans ((mem_component M r q).mp hq).1⟩
  constructor
  · rintro ⟨x, hx, slack⟩ j hsj i path
    have weak (r : ι) : (M *ᵥ x) r ≤ x r := by linarith [slack r, hs r]
    have attJ : AttainableSlack M j := ⟨x, hx, weak, by linarith [slack j]⟩
    have attI : AttainableSlack M i := by
      induction path with
      | refl => exact attJ
      | tail _ edge ih => exact slack_follows_edge M nn ih edge
    obtain ⟨closedA, stableA⟩ := slackRows_closed_subcritical M nn
    have compSub : component M i ⊆ slackRows M := by
      intro q hq
      have travel : LossReach M i q := ((mem_component M i q).mp hq).1
      have attQ : AttainableSlack M q := by
        clear hq
        induction travel with
        | refl => exact attI
        | tail _ edge ih => exact slack_follows_edge M nn ih edge
      exact (mem_slackRows M q).mpr attQ
    have entryLe (a b : ι) : maskedLoss M (component M i) a b ≤ maskedLoss M (slackRows M) a b := by
      by_cases h : a ∈ component M i ∧ b ∈ component M i
      · simp [maskedLoss, h, compSub h.1, compSub h.2]
      · simp only [maskedLoss, h, ↓reduceIte]
        exact maskedLoss_nonnegative M nn (slackRows M) a b
    exact (lossRadius_mono _ _ (maskedLoss_nonnegative M nn _) entryLe).trans_lt stableA
  · intro sub
    have subR (r : ι) (hr : r ∈ R) : componentRadius M r < 1 := by
      obtain ⟨j, hsj, path⟩ := (memR r).mp hr
      exact sub j hsj r path
    have stableR := radius_mask_lt_of_components M nn R unionR subR
    obtain ⟨y, hy, solve⟩ := stable_solve_nonnegative _ (maskedLoss_nonnegative M nn R) stableR s hs
    have sZeroOff (r : ι) (hr : r ∉ R) : s r = 0 := by
      by_contra h
      exact hr ((memR r).mpr ⟨r, lt_of_le_of_ne (hs r) (Ne.symm h), .refl⟩)
    have yZero (r : ι) (hr : r ∉ R) : y r = 0 := by
      simpa [Matrix.mulVec, dotProduct, maskedLoss, hr, sZeroOff r hr] using congrFun solve r
    have yRestricted : restrict R y = y := by
      funext r
      by_cases hr : r ∈ R <;> simp [restrict, hr, yZero]
    refine ⟨y, hy, fun r => ?_⟩
    by_cases hr : r ∈ R
    · have masked := mulVec_restrict_in M R y hr
      rw [yRestricted] at masked
      have row := congrFun solve r
      change y r = (maskedLoss M R *ᵥ y) r + s r at row
      rw [← masked] at row
      linarith
    · have row := mulVec_restrict_out M R y closedR hr
      rw [yRestricted] at row
      simp [row, yZero r hr, sZeroOff r hr]

end Components

theorem someFullSupportWithGain_iff_criticalComponents {n : ℕ} (profile : Profile n)
    (gains : ∀ i, 0 < marginalGain profile i) (boundary : lossRadius (normalizedLoss profile) = 1) :
    (∃ lottery, (∀ i, 0 < lottery.probability i) ∧ UnanimousWithGain profile lottery) ↔
      (∀ i, lossRadius (maskedLoss (normalizedLoss profile) (component (normalizedLoss profile) i)) = 1 →
        NoIncomingLoss (normalizedLoss profile) (component (normalizedLoss profile) i)) ∧
      ∃ i, lossRadius (maskedLoss (normalizedLoss profile) (component (normalizedLoss profile) i)) < 1 := by
  have nonnegative := normalizedLoss_nonnegative profile gains
  rw [← positiveWeakWithGain_iff_criticalComponents _ nonnegative boundary]
  constructor
  · rintro ⟨lottery, positive, preferred⟩
    exact ⟨lottery.probability, positive, (unanimousWithGain_iff profile lottery gains).mp preferred⟩
  · rintro ⟨x, positive, weak⟩
    have mass := positive_mass_of_weakWithGain _ nonnegative weak
    refine ⟨normalizeLottery x weak.1 mass, fun i => div_pos (positive i) mass, ?_⟩
    exact (unanimousWithGain_iff profile _ gains).mpr (weakWithGain_normalized weak mass)

theorem fullSupport_componentPayoffs_iff {n : ℕ} (profile : Profile n)
    (gains : ∀ i, 0 < marginalGain profile i) (boundary : lossRadius (normalizedLoss profile) = 1) :
    (∃ lottery : Lottery n, (∀ i, 0 < lottery.probability i) ∧
      (∀ i, componentRadius (normalizedLoss profile) i < 1 → 0 < advantage profile lottery.probability i) ∧
      (∀ i, componentRadius (normalizedLoss profile) i = 1 → advantage profile lottery.probability i = 0)) ↔
      ∀ i, componentRadius (normalizedLoss profile) i = 1 →
        NoIncomingLoss (normalizedLoss profile) (component (normalizedLoss profile) i) := by
  let M := normalizedLoss profile
  rw [← positiveVector_componentPayoffs_iff _ (normalizedLoss_nonnegative profile gains) boundary]
  constructor
  · rintro ⟨lottery, positive, better, equal⟩
    refine ⟨lottery.probability, positive, ?_, ?_⟩
    · intro i h
      have comparison := better i h
      rwa [advantage_eq_slack _ _ _ (gains i), mul_pos_iff_of_pos_right (gains i), sub_pos] at comparison
    · intro i h
      have comparison := equal i h
      rw [advantage_eq_slack _ _ _ (gains i), mul_eq_zero, or_iff_left (ne_of_gt (gains i)), sub_eq_zero] at comparison
      exact comparison.symm
  · rintro ⟨x, positive, better, equal⟩
    have hx : ∀ i, 0 ≤ x i := fun i => (positive i).le
    have mass : 0 < total x := by
      rw [total_eq_sum]
      exact Finset.sum_pos (fun i _ => positive i) Finset.univ_nonempty
    let lottery := normalizeLottery x hx mass
    refine ⟨lottery, fun i => div_pos (positive i) mass, ?_, ?_⟩
    · intro i h
      rw [advantage_eq_slack _ _ _ (gains i), mul_pos_iff_of_pos_right (gains i), sub_pos, mulVec_normalize]
      exact div_lt_div_of_pos_right (better i h) mass
    · intro i h
      rw [advantage_eq_slack _ _ _ (gains i), mulVec_normalize, equal i h]
      simp [lottery, normalizeLottery]

theorem critical_person_ties_of_weak_preference {n : ℕ} (profile : Profile n) (lottery : Lottery n)
    (gains : ∀ i, 0 < marginalGain profile i) (weak : ∀ i, 0 ≤ advantage profile lottery.probability i)
    (i : People n) (critical : componentRadius (normalizedLoss profile) i = 1) :
    advantage profile lottery.probability i = 0 := by
  have weakRows (j : People n) : (normalizedLoss profile *ᵥ lottery.probability) j ≤ lottery.probability j := by
    have comparison := weak j
    rwa [advantage_eq_slack _ _ _ (gains j), mul_nonneg_iff_of_pos_right (gains j), sub_nonneg] at comparison
  have tie := critical_row_ties _ (normalizedLoss_nonnegative profile gains) _ lottery.nonnegative weakRows i critical
  simp [advantage_eq_slack _ _ _ (gains i), tie]

def ExactWinners {n : ℕ} (profile : Profile n) (W : Finset (People n)) (lottery : Lottery n) : Prop :=
  (∀ i, 0 < lottery.probability i) ∧ (∀ i ∈ W, 0 < advantage profile lottery.probability i) ∧
    ∀ i ∉ W, advantage profile lottery.probability i = 0

theorem someFullSupportExactWinners_iff {n : ℕ} (profile : Profile n)
    (gains : ∀ i, 0 < marginalGain profile i) (boundary : lossRadius (normalizedLoss profile) = 1)
    (W : Finset (People n)) :
    (∃ lottery, ExactWinners profile W lottery) ↔
      (∀ i, componentRadius (normalizedLoss profile) i = 1 →
        NoIncomingLoss (normalizedLoss profile) (component (normalizedLoss profile) i)) ∧
      (∀ i ∈ W, componentRadius (normalizedLoss profile) i < 1) ∧
      ∀ i, componentRadius (normalizedLoss profile) i < 1 →
        NoIncomingLoss (normalizedLoss profile) (component (normalizedLoss profile) i) →
        ∃ j ∈ component (normalizedLoss profile) i, j ∈ W := by
  have nn := normalizedLoss_nonnegative profile gains
  rw [← reachableFromGains_iff_source_hits _ nn boundary W, ← gainsExactly_iff_reachability _ nn boundary W]
  constructor
  · rintro ⟨lottery, positive, strict, tie⟩
    refine ⟨lottery.probability, positive, ?_, ?_⟩
    · intro i hi
      have h := strict i hi
      rwa [advantage_eq_slack _ _ _ (gains i), mul_pos_iff_of_pos_right (gains i), sub_pos] at h
    · intro i hi
      have h := tie i hi
      rw [advantage_eq_slack _ _ _ (gains i), mul_eq_zero, or_iff_left (ne_of_gt (gains i)), sub_eq_zero] at h
      exact h.symm
  · rintro ⟨x, positive, strict, tie⟩
    have mass : 0 < total x := by
      rw [total_eq_sum]
      exact Finset.sum_pos (fun i _ => positive i) Finset.univ_nonempty
    let lottery := normalizeLottery x (fun i => (positive i).le) mass
    refine ⟨lottery, fun i => div_pos (positive i) mass, ?_, ?_⟩
    · intro i hi
      rw [advantage_eq_slack _ _ _ (gains i), mul_pos_iff_of_pos_right (gains i), sub_pos, mulVec_normalize]
      exact div_lt_div_of_pos_right (strict i hi) mass
    · intro i hi
      rw [advantage_eq_slack _ _ _ (gains i), mulVec_normalize, tie i hi]
      simp [lottery, normalizeLottery]

def winnerSet {n : ℕ} (g : People n → ℚ) : Finset (People n) :=
  Finset.univ.filter fun i => 0 < g i

def RealizesScaledGains {n : ℕ} (profile : Profile n) (g : People n → ℚ) (lottery : Lottery n) : Prop :=
  (∀ i, 0 < lottery.probability i) ∧ ∃ c : ℚ, 0 < c ∧ ∀ i, advantage profile lottery.probability i = c * g i

theorem someFullSupportScaledGains_iff_exactWinners {n : ℕ} (profile : Profile n)
    (gains : ∀ i, 0 < marginalGain profile i) (boundary : lossRadius (normalizedLoss profile) = 1)
    (g : People n → ℚ) (nonnegative : ∀ i, 0 ≤ g i) :
    (∃ lottery, RealizesScaledGains profile g lottery) ↔
      ∃ lottery, ExactWinners profile (winnerSet g) lottery := by
  constructor
  · rintro ⟨lottery, positive, c, cPos, scaled⟩
    refine ⟨lottery, positive, ?_, ?_⟩
    · intro i hi
      rw [scaled i]
      exact mul_pos cPos (Finset.mem_filter.mp hi).2
    · intro i hi
      have zero : g i = 0 := le_antisymm (not_lt.mp (by simpa [winnerSet] using hi)) (nonnegative i)
      rw [scaled i, zero, mul_zero]
  · intro feasible
    have nn := normalizedLoss_nonnegative profile gains
    obtain ⟨sources, onlySubcritical, hits⟩ :=
      (someFullSupportExactWinners_iff profile gains boundary (winnerSet g)).mp feasible
    have reaches := (reachableFromGains_iff_source_hits _ nn boundary (winnerSet g)).mpr hits
    let s : People n → ℚ := fun i => g i / marginalGain profile i
    have hs (i : People n) : 0 ≤ s i := div_nonneg (nonnegative i) (gains i).le
    have sameWinners : (Finset.univ.filter fun j => 0 < s j) = winnerSet g := by
      ext j
      simp [s, winnerSet, div_pos_iff_of_pos_right (gains j)]
    have sub (i : People n) (hi : 0 < s i) : componentRadius (normalizedLoss profile) i < 1 :=
      onlySubcritical i (sameWinners ▸ Finset.mem_filter.mpr ⟨Finset.mem_univ i, hi⟩)
    obtain ⟨x, positive, slack⟩ :=
      (realizesSlack_iff_reachability _ nn boundary s hs).mpr ⟨sources, sub, sameWinners.symm ▸ reaches⟩
    have mass : 0 < total x := by
      rw [total_eq_sum]
      exact Finset.sum_pos (fun i _ => positive i) Finset.univ_nonempty
    let lottery := normalizeLottery x (fun i => (positive i).le) mass
    refine ⟨lottery, fun i => div_pos (positive i) mass, 1 / total x, div_pos one_pos mass, fun i => ?_⟩
    rw [advantage_eq_slack _ _ _ (gains i), mulVec_normalize]
    change (x i / total x - (normalizedLoss profile *ᵥ x) i / total x) * marginalGain profile i =
      1 / total x * g i
    rw [← sub_div, slack i]
    dsimp [s]
    have hgain : marginalGain profile i ≠ 0 := ne_of_gt (gains i)
    have hmass : total x ≠ 0 := ne_of_gt mass
    field_simp [hgain, hmass]

theorem someFullSupportScaledGains_iff {n : ℕ} (profile : Profile n)
    (gains : ∀ i, 0 < marginalGain profile i) (boundary : lossRadius (normalizedLoss profile) = 1)
    (g : People n → ℚ) (nonnegative : ∀ i, 0 ≤ g i) :
    (∃ lottery, RealizesScaledGains profile g lottery) ↔
      (∀ i, componentRadius (normalizedLoss profile) i = 1 →
        NoIncomingLoss (normalizedLoss profile) (component (normalizedLoss profile) i)) ∧
      (∀ i, 0 < g i → componentRadius (normalizedLoss profile) i < 1) ∧
      ∀ i, componentRadius (normalizedLoss profile) i < 1 →
        NoIncomingLoss (normalizedLoss profile) (component (normalizedLoss profile) i) →
        ∃ j ∈ component (normalizedLoss profile) i, 0 < g j := by
  rw [someFullSupportScaledGains_iff_exactWinners profile gains boundary g nonnegative,
    someFullSupportExactWinners_iff profile gains boundary (winnerSet g)]
  simp [winnerSet]

theorem no_fullSupport_weak_of_radius_gt_one {n : ℕ} (profile : Profile n)
    (gains : ∀ i, 0 < marginalGain profile i) (supercritical : 1 < lossRadius (normalizedLoss profile)) :
    ¬ ∃ lottery : Lottery n, (∀ i, 0 < lottery.probability i) ∧
      ∀ i, 0 ≤ advantage profile lottery.probability i := by
  rintro ⟨lottery, positive, weak⟩
  have weakRows (i : People n) : (normalizedLoss profile *ᵥ lottery.probability) i ≤ lottery.probability i := by
    have h := weak i
    rwa [advantage_eq_slack _ _ _ (gains i), mul_nonneg_iff_of_pos_right (gains i), sub_nonneg] at h
  have bound := lossRadius_le_one_of_positive_weak _ (normalizedLoss_nonnegative profile gains)
    lottery.probability positive weakRows
  exact not_lt_of_ge bound supercritical

noncomputable def minimumGainMass {n : ℕ} (profile : Profile n) (g : People n → ℚ) : ℚ :=
  total ((1 - maskedLoss (normalizedLoss profile) (subcriticalSet (normalizedLoss profile)))⁻¹ *ᵥ
    fun i => g i / marginalGain profile i)

theorem fullSupport_exactScale_iff {n : ℕ} (profile : Profile n)
    (gains : ∀ i, 0 < marginalGain profile i) (boundary : lossRadius (normalizedLoss profile) = 1)
    (g : People n → ℚ) (nonnegative : ∀ i, 0 ≤ g i)
    (feasible : ∃ lottery, ExactWinners profile (winnerSet g) lottery)
    (c : ℚ) (cPos : 0 < c) :
    (∃ lottery : Lottery n, (∀ i, 0 < lottery.probability i) ∧
      ∀ i, advantage profile lottery.probability i = c * g i) ↔
      c * minimumGainMass profile g < 1 := by
  have nn := normalizedLoss_nonnegative profile gains
  obtain ⟨sources, onlySubcritical, hits⟩ :=
    (someFullSupportExactWinners_iff profile gains boundary (winnerSet g)).mp feasible
  have reaches := (reachableFromGains_iff_source_hits _ nn boundary (winnerSet g)).mpr hits
  let s : People n → ℚ := fun i => g i / marginalGain profile i
  have hs (i : People n) : 0 ≤ s i := div_nonneg (nonnegative i) (gains i).le
  have sameWinners : (Finset.univ.filter fun j => 0 < s j) = winnerSet g := by
    ext j
    simp [s, winnerSet, div_pos_iff_of_pos_right (gains j)]
  have sub (i : People n) (hi : 0 < s i) : componentRadius (normalizedLoss profile) i < 1 :=
    onlySubcritical i (sameWinners ▸ Finset.mem_filter.mpr ⟨Finset.mem_univ i, hi⟩)
  rw [minimumGainMass, total_eq_sum]
  rw [← realizesSlack_exactScale_iff _ nn boundary s hs sources sub (sameWinners.symm ▸ reaches) c cPos]
  constructor
  · rintro ⟨lottery, positive, scaled⟩
    refine ⟨lottery.probability, ⟨positive, fun i => ?_⟩, ?_⟩
    · have h := scaled i
      rw [advantage_eq_slack _ _ _ (gains i)] at h
      have hgain : marginalGain profile i ≠ 0 := ne_of_gt (gains i)
      simp only [Pi.smul_apply, smul_eq_mul, s]
      field_simp [hgain]
      linarith
    · rw [← total_eq_sum]
      exact lottery.normalized
  · rintro ⟨x, ⟨positive, slack⟩, sumOne⟩
    let lottery : Lottery n := ⟨x, fun i => (positive i).le, by rw [total_eq_sum]; exact sumOne⟩
    refine ⟨lottery, positive, fun i => ?_⟩
    rw [advantage_eq_slack _ _ _ (gains i)]
    change (x i - (normalizedLoss profile *ᵥ x) i) * marginalGain profile i = c * g i
    rw [slack i]
    simp only [Pi.smul_apply, smul_eq_mul, s]
    have hgain : marginalGain profile i ≠ 0 := ne_of_gt (gains i)
    field_simp [hgain]

def WeakExactWinners {n : ℕ} (profile : Profile n) (W : Finset (People n)) (lottery : Lottery n) : Prop :=
  (∀ i ∈ W, 0 < advantage profile lottery.probability i) ∧
    ∀ i ∉ W, advantage profile lottery.probability i = 0

def WeakRealizesScaledGains {n : ℕ} (profile : Profile n) (g : People n → ℚ) (lottery : Lottery n) : Prop :=
  ∃ c : ℚ, 0 < c ∧ ∀ i, advantage profile lottery.probability i = c * g i

theorem someWeakScaledGains_iff {n : ℕ} (profile : Profile n)
    (gains : ∀ i, 0 < marginalGain profile i)
    (g : People n → ℚ) (nonnegative : ∀ i, 0 ≤ g i) (someGain : ∃ i, 0 < g i) :
    (∃ lottery, WeakRealizesScaledGains profile g lottery) ↔
      ∀ j, 0 < g j → ∀ i, LossReach (normalizedLoss profile) j i →
        componentRadius (normalizedLoss profile) i < 1 := by
  have nn := normalizedLoss_nonnegative profile gains
  let s : People n → ℚ := fun i => g i / marginalGain profile i
  have hs (i : People n) : 0 ≤ s i := div_nonneg (nonnegative i) (gains i).le
  have posIff (j : People n) : 0 < s j ↔ 0 < g j := div_pos_iff_of_pos_right (gains j)
  constructor
  · rintro ⟨lottery, c, cPos, scaled⟩ j hgj i path
    have slack (r : People n) :
        lottery.probability r - (normalizedLoss profile *ᵥ lottery.probability) r = c * s r := by
      have h := scaled r
      rw [advantage_eq_slack _ _ _ (gains r)] at h
      have hgain : marginalGain profile r ≠ 0 := ne_of_gt (gains r)
      dsimp [s]
      field_simp [hgain]
      linarith
    have hcs (r : People n) : 0 ≤ c * s r := mul_nonneg cPos.le (hs r)
    have h := (weakRealizesSlack_iff_reachable_subcritical _ nn (fun r => c * s r) hcs).mp
      ⟨lottery.probability, lottery.nonnegative, slack⟩
    exact h j (mul_pos cPos ((posIff j).mpr hgj)) i path
  · intro sub
    have subS (j : People n) (hsj : 0 < s j) (i : People n) (path : LossReach (normalizedLoss profile) j i) :
        componentRadius (normalizedLoss profile) i < 1 := sub j ((posIff j).mp hsj) i path
    obtain ⟨x, hx, slack⟩ := (weakRealizesSlack_iff_reachable_subcritical _ nn s hs).mpr subS
    obtain ⟨k, hgk⟩ := someGain
    have xkPos : 0 < x k := by
      have hsk : 0 < s k := (posIff k).mpr hgk
      have below : 0 ≤ (normalizedLoss profile *ᵥ x) k :=
        Finset.sum_nonneg fun j _ => mul_nonneg (nn k j) (hx j)
      linarith [slack k]
    have mass : 0 < total x := by
      rw [total_eq_sum]
      exact xkPos.trans_le (Finset.single_le_sum (fun i _ => hx i) (Finset.mem_univ k))
    let lottery := normalizeLottery x hx mass
    refine ⟨lottery, 1 / total x, div_pos one_pos mass, fun i => ?_⟩
    rw [advantage_eq_slack _ _ _ (gains i), mulVec_normalize]
    change (x i / total x - (normalizedLoss profile *ᵥ x) i / total x) * marginalGain profile i =
      1 / total x * g i
    rw [← sub_div, slack i]
    dsimp [s]
    have hgain : marginalGain profile i ≠ 0 := ne_of_gt (gains i)
    have hmass : total x ≠ 0 := ne_of_gt mass
    field_simp [hgain, hmass]

theorem someWeakExactWinners_iff {n : ℕ} (profile : Profile n)
    (gains : ∀ i, 0 < marginalGain profile i)
    (W : Finset (People n)) (nonempty : W.Nonempty) :
    (∃ lottery, WeakExactWinners profile W lottery) ↔
      ∀ j ∈ W, ∀ i, LossReach (normalizedLoss profile) j i →
        componentRadius (normalizedLoss profile) i < 1 := by
  classical
  constructor
  · rintro ⟨lottery, strict, tie⟩ j hj i path
    let g : People n → ℚ := fun r => advantage profile lottery.probability r
    have hnn (r : People n) : 0 ≤ g r := by
      by_cases hr : r ∈ W
      · exact (strict r hr).le
      · exact (tie r hr).ge
    have someGain : ∃ r, 0 < g r := ⟨j, strict j hj⟩
    have realized : ∃ l, WeakRealizesScaledGains profile g l :=
      ⟨lottery, 1, one_pos, fun r => by simp [g]⟩
    exact (someWeakScaledGains_iff profile gains g hnn someGain).mp realized j (strict j hj) i path
  · intro sub
    let g : People n → ℚ := fun r => if r ∈ W then 1 else 0
    have hnn (r : People n) : 0 ≤ g r := by by_cases hr : r ∈ W <;> simp [g, hr]
    obtain ⟨w₀, hw₀⟩ := nonempty
    have someGain : ∃ r, 0 < g r := ⟨w₀, by simp [g, hw₀]⟩
    have subG (j : People n) (hgj : 0 < g j) (i : People n) (path : LossReach (normalizedLoss profile) j i) :
        componentRadius (normalizedLoss profile) i < 1 := by
      apply sub j _ i path
      by_contra h
      simp [g, h] at hgj
    obtain ⟨lottery, c, cPos, scaled⟩ := (someWeakScaledGains_iff profile gains g hnn someGain).mpr subG
    refine ⟨lottery, ?_, ?_⟩
    · intro i hi
      rw [scaled i]
      simpa [g, hi] using mul_pos cPos one_pos
    · intro i hi
      simp [scaled i, g, hi]

def twoSubcriticalPeople : Profile 2 where
  contribution proposer participant :=
    if proposer = 0 then (if participant = 1 then 1 else 0)
    else if proposer = 1 then (if participant = 0 then 2 else 0)
    else 1
  loss proposer participant :=
    if proposer = 0 then (if participant = 1 then 2 else if participant = 2 then 1 else -1)
    else if proposer = 1 then (if participant = 0 ∨ participant = 3 then 1 else -1)
    else 0

def equalFourPersonLottery : Lottery 2 where
  probability _ := 1 / 4
  nonnegative := by decide +kernel
  normalized := by decide +kernel

theorem twoSubcriticalPeople_payoffs : (∀ i, 0 < equalFourPersonLottery.probability i) ∧
    advantage twoSubcriticalPeople equalFourPersonLottery.probability 0 = 0 ∧
    advantage twoSubcriticalPeople equalFourPersonLottery.probability 1 = 0 ∧
    advantage twoSubcriticalPeople equalFourPersonLottery.probability 2 = 1 / 2 ∧
    advantage twoSubcriticalPeople equalFourPersonLottery.probability 3 = 1 / 2 := by decide +kernel

def onlyThirdGainsLottery : Lottery 2 where
  probability i := if i = 3 then 1 / 10 else 3 / 10
  nonnegative := by decide +kernel
  normalized := by decide +kernel

theorem onlyThirdGains : ExactWinners twoSubcriticalPeople {2} onlyThirdGainsLottery := by
  unfold ExactWinners
  decide +kernel

theorem onlyThirdGains_payoffs :
    advantage twoSubcriticalPeople onlyThirdGainsLottery.probability 0 = 0 ∧
    advantage twoSubcriticalPeople onlyThirdGainsLottery.probability 1 = 0 ∧
    advantage twoSubcriticalPeople onlyThirdGainsLottery.probability 2 = 3 / 5 ∧
    advantage twoSubcriticalPeople onlyThirdGainsLottery.probability 3 = 0 := by decide +kernel

def twoToOneGains : People 2 → ℚ :=
  fun i => if i = 2 then 2 else if i = 3 then 1 else 0

def twoToOneLottery : Lottery 2 where
  probability i := if i = 3 then 2 / 11 else 3 / 11
  nonnegative := by decide +kernel
  normalized := by decide +kernel

theorem twoToOneGains_realized :
    RealizesScaledGains twoSubcriticalPeople twoToOneGains twoToOneLottery := by
  refine ⟨by decide +kernel, 3 / 11, by norm_num, ?_⟩
  decide +kernel

theorem twoToOneGains_payoffs :
    advantage twoSubcriticalPeople twoToOneLottery.probability 0 = 0 ∧
    advantage twoSubcriticalPeople twoToOneLottery.probability 1 = 0 ∧
    advantage twoSubcriticalPeople twoToOneLottery.probability 2 = 6 / 11 ∧
    advantage twoSubcriticalPeople twoToOneLottery.probability 3 = 3 / 11 := by decide +kernel

theorem isolatedSubcriticalPerson_must_gain (W : Finset (People 1)) (lottery : Lottery 1)
    (preferred : ExactWinners boundaryWithGain W lottery) : 2 ∈ W := by
  by_contra notWinner
  have noLoss : ∀ j, bypassLoss boundaryWithGain j 2 = 0 := by decide +kernel
  have gain : marginalGain boundaryWithGain 2 = 2 := by decide +kernel
  have h := preferred.2.2 2 notWinner
  simp [advantage, exposure, noLoss, gain, total_eq_sum] at h
  linarith [preferred.1 2]

theorem twoSubcriticalPeople_radius_and_components :
    lossRadius (normalizedLoss twoSubcriticalPeople) = 1 ∧
    componentRadius (normalizedLoss twoSubcriticalPeople) 2 = 0 ∧
    componentRadius (normalizedLoss twoSubcriticalPeople) 3 = 0 ∧
    component (normalizedLoss twoSubcriticalPeople) 2 ≠ component (normalizedLoss twoSubcriticalPeople) 3 := by
  let M := normalizedLoss twoSubcriticalPeople
  let v : People 2 → ℚ := fun i => if i = 0 ∨ i = 1 then 1 else 1 / 3
  have cube : ∀ i j : Fin 4, (M ^ 3) i j = M i j := by
    intro i j
    fin_cases i <;> fin_cases j <;> decide +kernel
  have fixed : ∀ i, (M *ᵥ v) i = v i := by decide +kernel
  have nonzero : v ≠ 0 := by
    intro h
    have atZero := congrFun h 0
    norm_num [v] at atZero
  have zeroTwo : ∀ j, M j 2 = 0 := by decide +kernel
  have zeroThree : ∀ j, M j 3 = 0 := by decide +kernel
  have noOutgoing {i : People 2} (columnZero : ∀ j, M j i = 0) {j : People 2}
      (path : LossReach M i j) : j = i := by
    induction path with
    | refl => rfl
    | tail _ edge ih =>
      rw [ih, columnZero] at edge
      exact (lt_irrefl _ edge).elim
  have zeroRadius {i : People 2} (columnZero : ∀ j, M j i = 0) : componentRadius M i = 0 := by
    have zeroBlock : maskedLoss M (component M i) = 0 := by
      ext r j
      by_cases hj : j ∈ component M i
      · have same := noOutgoing columnZero ((mem_component M i j).mp hj).1
        simp [maskedLoss, same, columnZero]
      · simp [maskedLoss, hj]
    rw [componentRadius, zeroBlock]
    simp [lossRadius]
  refine ⟨radius_one_of_cube_and_fixed M (Matrix.ext cube) v nonzero (funext fixed),
    zeroRadius zeroTwo, zeroRadius zeroThree, ?_⟩
  intro same
  have inTwo : (3 : People 2) ∈ component M 2 := same.symm ▸ component_self M 3
  have impossible := noOutgoing zeroTwo ((mem_component M 2 3).mp inTwo).1
  exact (by decide : (3 : People 2) ≠ 2) impossible

theorem incomingLoss_example_critical_components :
    (∀ i, lossRadius (maskedLoss (normalizedLoss boundaryWithIncomingLoss)
      (component (normalizedLoss boundaryWithIncomingLoss) i)) = 1 →
      NoIncomingLoss (normalizedLoss boundaryWithIncomingLoss) (component (normalizedLoss boundaryWithIncomingLoss) i)) ∧
    ∃ i, lossRadius (maskedLoss (normalizedLoss boundaryWithIncomingLoss)
      (component (normalizedLoss boundaryWithIncomingLoss) i)) < 1 := by
  have gains : ∀ i, 0 < marginalGain boundaryWithIncomingLoss i := by decide +kernel
  obtain ⟨radius, positive, preferred⟩ := incomingLoss_boundary_with_fullSupport
  exact (someFullSupportWithGain_iff_criticalComponents _ gains radius).mp ⟨_, positive, preferred⟩

theorem zeroRequired_example_incoming_critical_component :
    ∃ i, lossRadius (maskedLoss (normalizedLoss boundaryWithZeroRequired)
      (component (normalizedLoss boundaryWithZeroRequired) i)) = 1 ∧
      ¬ NoIncomingLoss (normalizedLoss boundaryWithZeroRequired) (component (normalizedLoss boundaryWithZeroRequired) i) := by
  classical
  let M := normalizedLoss boundaryWithZeroRequired
  have gains : ∀ i, 0 < marginalGain boundaryWithZeroRequired i := by decide +kernel
  have columnZero : ∀ j, M j 3 = 0 := by decide +kernel
  have nowhere {j : People 2} (path : LossReach M 3 j) : j = 3 := by
    induction path with
    | refl => rfl
    | tail _ edge ih =>
      rw [ih, columnZero] at edge
      exact (lt_irrefl _ edge).elim
  have zeroBlock : maskedLoss M (component M 3) = 0 := by
    ext i j
    by_cases hj : j ∈ component M 3
    · have j3 := nowhere ((mem_component M 3 j).mp hj).1
      subst j
      simp [maskedLoss, columnZero]
    · simp [maskedLoss, hj]
  have stable : ∃ i, lossRadius (maskedLoss M (component M i)) < 1 := by
    refine ⟨3, ?_⟩
    rw [zeroBlock]
    simp [lossRadius]
  by_contra h
  have sources (i : People 2) (radius : lossRadius (maskedLoss M (component M i)) = 1) :
      NoIncomingLoss M (component M i) := by
    by_contra edge
    exact h ⟨i, radius, edge⟩
  exact zeroRequired_no_fullSupport
    ((someFullSupportWithGain_iff_criticalComponents _ gains zeroRequired_radius).mpr ⟨sources, stable⟩)

#print axioms someLottery_iff_spectralRadius_lt_one
#print axioms threePerson_spectralRadius_lt_one
#print axioms reciprocalControl_spectralRadius_ge_one
#print axioms weakWithGain_iff_closed_subcritical
#print axioms someUnanimousWithGain_iff_closed_subcritical
#print axioms positiveWeakWithGain_iff_closed_subcritical_and_complement
#print axioms someFullSupportWithGain_iff
#print axioms no_gain_at_radius_one_of_no_closed_proper_set
#print axioms boundary_radii
#print axioms boundary_with_gain
#print axioms boundary_equal_lottery_payoffs
#print axioms reciprocal_tie
#print axioms reciprocalControl_no_weak_gain
#print axioms zeroRequired_radius
#print axioms zeroRequired_has_gain
#print axioms zeroRequired_forces_third_chance_zero
#print axioms boundary_fullSupport_with_gain
#print axioms incomingLoss_boundary_with_fullSupport
#print axioms incomingLoss_boundary_payoffs
#print axioms zeroRequired_no_fullSupport
#print axioms positiveWeakWithGain_iff_criticalComponents
#print axioms someFullSupportWithGain_iff_criticalComponents
#print axioms fullSupport_componentPayoffs_iff
#print axioms critical_person_ties_of_weak_preference
#print axioms gainsExactly_iff_reachability
#print axioms realizesSlack_iff_reachability
#print axioms reachableFromGains_iff_source_hits
#print axioms someFullSupportExactWinners_iff
#print axioms someFullSupportScaledGains_iff_exactWinners
#print axioms someFullSupportScaledGains_iff
#print axioms lossRadius_le_one_of_positive_weak
#print axioms no_fullSupport_weak_of_radius_gt_one
#print axioms realizesSlack_exactScale_iff
#print axioms fullSupport_exactScale_iff
#print axioms weakRealizesSlack_iff_reachable_subcritical
#print axioms someWeakScaledGains_iff
#print axioms someWeakExactWinners_iff
#print axioms onlyThirdGains
#print axioms onlyThirdGains_payoffs
#print axioms twoToOneGains_realized
#print axioms twoToOneGains_payoffs
#print axioms isolatedSubcriticalPerson_must_gain
#print axioms twoSubcriticalPeople_payoffs
#print axioms twoSubcriticalPeople_radius_and_components
#print axioms incomingLoss_example_critical_components
#print axioms zeroRequired_example_incoming_critical_component

end Korsgaard.K2.MultipleParticipants.ProposerDependent
