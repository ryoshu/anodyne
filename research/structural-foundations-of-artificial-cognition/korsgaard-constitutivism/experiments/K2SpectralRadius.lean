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
  · rintro ⟨S, ⟨i, hi⟩, closed, stable, u, zeroOn, positiveOff, fixed⟩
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
    refine ⟨x, xPositive, fun r => (xPositive r).le, ?_, i, strictOn i hi⟩
    intro r
    by_cases hr : r ∈ S
    · exact (strictOn r hr).le
    · have uFixed : (M *ᵥ u) r = u r := by
        rw [← complement_rows M S u zeroOn hr, fixed]
      have yZero : (M *ᵥ y) r = 0 := mulVec_restrict_out M S z closed hr
      rw [xMul, uFixed, yZero]
      change u r + c * 0 ≤ u r + c * y r
      simp [y, restrict, hr]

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

end Korsgaard.K2.MultipleParticipants.ProposerDependent
