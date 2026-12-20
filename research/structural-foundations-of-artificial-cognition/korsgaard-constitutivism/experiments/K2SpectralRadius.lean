import K2MultipleParticipants
import Mathlib.Analysis.Matrix.GelfandRadius
import Mathlib.Analysis.Normed.Algebra.GelfandFormula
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

private theorem exists_norm_pow_lt_one {ι : Type*} [Fintype ι] [DecidableEq ι]
    (M : Matrix ι ι ℚ) (stable : gelfandRadius M < 1) : ∃ k : ℕ, 0 < k ∧ ‖M ^ k‖ < 1 := by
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
    have mass : 0 < total x := by
      change 0 < (List.map x (List.finRange (n + 2))).sum
      rw [← List.sum_toFinset _ (List.nodup_finRange _), List.toFinset_finRange]
      exact Finset.sum_pos (fun i _ => positive i) Finset.univ_nonempty
    let p := fun i => x i / total x
    have normal : total p = 1 := by
      change (List.map p (List.finRange (n + 2))).sum = 1
      rw [← List.sum_toFinset _ (List.nodup_finRange _), List.toFinset_finRange]
      change (∑ i, x i / total x) = 1
      rw [← Finset.sum_div]
      have h : (∑ i, x i) = total x := by
        change _ = (List.map x (List.finRange (n + 2))).sum
        rw [← List.sum_toFinset _ (List.nodup_finRange _), List.toFinset_finRange]
      rw [h, div_self (ne_of_gt mass)]
    let lottery : Lottery n := ⟨p, fun i => div_nonneg (hx i) mass.le, normal⟩
    refine ⟨lottery, ?_⟩
    apply (strictUnanimity_iff_coupled profile lottery).mpr
    intro i
    refine ⟨gains i, ?_⟩
    rw [← matrix_exposure]
    change (normalizedLoss profile *ᵥ p) i < p i
    have scaled : (normalizedLoss profile *ᵥ p) i = (normalizedLoss profile *ᵥ x) i / total x := by
      simp only [Matrix.mulVec, dotProduct, p, ← mul_div_assoc, Finset.sum_div]
    rw [scaled]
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

#print axioms someLottery_iff_spectralRadius_lt_one
#print axioms threePerson_spectralRadius_lt_one
#print axioms reciprocalControl_spectralRadius_ge_one

end Korsgaard.K2.MultipleParticipants.ProposerDependent
