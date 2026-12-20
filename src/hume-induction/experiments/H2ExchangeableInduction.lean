namespace Hume.H2.ExchangeableInduction

/-- An exchangeable prior on `m + 1` binary trials assigns weight `w k` to any sequence
    containing exactly `k` occurrences of `true`. -/
abbrev ExchWeight := Nat → Int

/-- Conditional score of predicting `true` vs `false` after observing `k` successes in `m` trials
    under an exchangeable prior `w`:
    - predicting `true` wins on the continuation with `k + 1` total successes (weight `w (k + 1)`),
    - predicting `false` wins on the continuation with `k` total successes (weight `w k`). -/
theorem exchangeable_prefers_true_iff (w : ExchWeight) (k : Nat) :
    w k < w (k + 1) ↔ w (k + 1) > w k :=
  Iff.rfl

/-- Control 1: The uniform (fair-coin) prior `w k = 1` is exchangeable, yet gives ZERO
    inductive preference for `true` or `false` after any observed count `k`. -/
theorem fair_coin_exchangeable_no_learning (k : Nat) :
    let w : ExchWeight := fun _ => 1
    w (k + 1) = w k := rfl

/-- Exact factorial on `Nat`. -/
def fact : Nat → Nat
  | 0 => 1
  | n + 1 => (n + 1) * fact n

private theorem fact_pos (n : Nat) : 0 < fact n := by
  induction n with
  | zero => decide
  | succ n ih => exact Nat.mul_pos (Nat.succ_pos n) ih

/-- Laplace's exchangeable prior on `m + 1` binary trials, cleared of the common denominator `(m + 2)!`:
    each sequence with `k` successes receives integer weight `k! * (m + 1 - k)!`. -/
def laplaceWeight (m k : Nat) : Int :=
  ((fact k * fact (m + 1 - k) : Nat) : Int)

/-- Laplace's rule of succession: under the Laplace exchangeable prior on `m + 1` trials,
    straight induction (`predict true`) strictly beats counter-induction (`predict false`)
    after observing `k ≤ m` successes **if and only if** `2 * k > m` (strict majority of `true`s). -/
theorem laplace_favors_true_iff_majority (m k : Nat) (hk : k ≤ m) :
    laplaceWeight m k < laplaceWeight m (k + 1) ↔ 2 * k > m := by
  unfold laplaceWeight
  have hsub : m + 1 - k = (m - k) + 1 := by omega
  have hsub2 : m + 1 - (k + 1) = m - k := by omega
  rw [hsub, hsub2]
  simp only [fact]
  -- Left:  fact k * ((m - k + 1) * fact (m - k))
  -- Right: ((k + 1) * fact k) * fact (m - k)
  have hpos : 0 < fact k * fact (m - k) := Nat.mul_pos (fact_pos k) (fact_pos (m - k))
  have hl : fact k * ((m - k + 1) * fact (m - k)) = (m - k + 1) * (fact k * fact (m - k)) := by
    rw [← Nat.mul_assoc, Nat.mul_comm (fact k) (m - k + 1), Nat.mul_assoc]
  have hr : (k + 1) * fact k * fact (m - k) = (k + 1) * (fact k * fact (m - k)) := by
    rw [Nat.mul_assoc]
  rw [hl, hr]
  constructor
  · intro hlt
    have hnat : (m - k + 1) * (fact k * fact (m - k)) < (k + 1) * (fact k * fact (m - k)) := by
      exact Int.ofNat_lt.mp hlt
    have hcmp : m - k + 1 < k + 1 := Nat.lt_of_mul_lt_mul_right hnat
    omega
  · intro hmaj
    have hcmp : m - k + 1 < k + 1 := by omega
    have hnat : (m - k + 1) * (fact k * fact (m - k)) < (k + 1) * (fact k * fact (m - k)) :=
      Nat.mul_lt_mul_of_pos_right hcmp hpos
    exact Int.ofNat_lt.mpr hnat

/-- Control 2: A concave (balanced-urn / sampling-without-replacement) exchangeable prior
    on 4 trials (`w k = if k == 2 then 6 else if k == 1 || k == 3 then 2 else 0`) reverses
    the inductive direction: after observing 2 successes in 3 trials (`2 * 2 > 3`),
    counter-induction (`predict false`, landing on `k = 2`) strictly beats straight induction (`k = 3`). -/
def balancedUrnWeight : ExchWeight :=
  fun k => if k == 2 then 6 else if k == 1 || k == 3 then 2 else 0

theorem concave_exchangeable_favors_counterinduction :
    2 * 2 > 3 ∧ balancedUrnWeight (2 + 1) < balancedUrnWeight 2 := by
  decide

#print axioms fair_coin_exchangeable_no_learning
#print axioms laplace_favors_true_iff_majority
#print axioms concave_exchangeable_favors_counterinduction

end Hume.H2.ExchangeableInduction
