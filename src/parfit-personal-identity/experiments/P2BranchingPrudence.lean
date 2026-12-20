namespace Parfit.P2.BranchingPrudence

/-- Sum of an integer function over `Fin m`. -/
def sumFin : {m : Nat} → (Fin m → Int) → Int
  | 0, _ => 0
  | _ + 1, f => f 0 + sumFin (fun i => f i.succ)

theorem sumFin_congr {m : Nat} {f g : Fin m → Int} (h : ∀ i, f i = g i) :
    sumFin f = sumFin g := by
  induction m with
  | zero => rfl
  | succ m ih =>
    simp only [sumFin, h 0]
    rw [ih (fun i => h i.succ)]

theorem sumFin_mul_left {m : Nat} (c : Int) (f : Fin m → Int) :
    c * sumFin f = sumFin (fun i => c * f i) := by
  induction m with
  | zero => simp [sumFin]
  | succ m ih =>
    simp only [sumFin, Int.mul_add]
    rw [ih]

theorem sumFin_zero {m : Nat} : sumFin (fun _ : Fin m => (0 : Int)) = 0 := by
  induction m with
  | zero => rfl
  | succ m ih => simp [sumFin, ih]

theorem sumFin_single {m : Nat} (k : Fin m) (a : Int) :
    sumFin (fun i : Fin m => if i = k then a else 0) = a := by
  induction m with
  | zero => exact Fin.elim0 k
  | succ m ih =>
    simp only [sumFin]
    cases k using Fin.cases with
    | zero =>
      have hrest : sumFin (fun i : Fin m => if i.succ = (0 : Fin (m + 1)) then a else 0) = 0 := by
        rw [sumFin_congr (g := fun _ => 0)]
        · exact sumFin_zero
        · intro i
          simp [Fin.succ_ne_zero]
      simp [hrest]
    | succ k' =>
      have h0 : (0 : Fin (m + 1)) ≠ k'.succ := (Fin.succ_ne_zero k').symm
      simp only [h0, ↓reduceIte, Int.zero_add]
      have hrest : (fun i : Fin m => if i.succ = k'.succ then a else 0) =
          (fun i : Fin m => if i = k' then a else 0) := by
        funext i
        by_cases h : i = k'
        · subst h; simp
        · have h' : i.succ ≠ k'.succ := fun heq => h (Fin.succ_inj.mp heq)
          simp [h, h']
      rw [hrest, ih k']

theorem sumFin_add {m : Nat} (f g : Fin m → Int) :
    sumFin (fun i => f i + g i) = sumFin f + sumFin g := by
  induction m with
  | zero => rfl
  | succ m ih =>
    simp only [sumFin]
    rw [ih]
    omega

theorem sumFin_two_points {m : Nat} {k1 k2 : Fin m} (hne : k1 ≠ k2) (a1 a2 : Int) :
    sumFin (fun i : Fin m => if i = k1 then a1 else if i = k2 then a2 else 0) = a1 + a2 := by
  have hsplit : (fun i : Fin m => if i = k1 then a1 else if i = k2 then a2 else 0) =
      (fun i : Fin m => (if i = k1 then a1 else 0) + (if i = k2 then a2 else 0)) := by
    funext i
    by_cases h1 : i = k1
    · subst h1; simp [hne]
    · by_cases h2 : i = k2
      · subst h2; simp [h1]
      · simp [h1, h2]
  rw [hsplit, sumFin_add, sumFin_single, sumFin_single]

/-- Weighted evaluation of a local payoff change `Δ` over `m` terminal leaves. -/
def eval {m : Nat} (w Δ : Fin m → Int) : Int :=
  sumFin (fun l => w l * Δ l)

/-- Dynamic consistency: pre-fork weights `wu` and post-fork weights `wv` agree on every
    strict preference over local payoff changes on the downstream leaves. -/
def DynamicallyConsistent {m : Nat} (wu wv : Fin m → Int) : Prop :=
  ∀ Δ : Fin m → Int, 0 < eval wu Δ ↔ 0 < eval wv Δ

/-- Cross-multiplied proportionality of two weight vectors. -/
def Proportional {m : Nat} (wu wv : Fin m → Int) : Prop :=
  ∀ l1 l2 : Fin m, wu l1 * wv l2 = wu l2 * wv l1

/-- Whenever proportionality fails on two leaves, there is an explicit two-leaf trade
    that yields a strict preference reversal: `eval wu Δ > 0` while `eval wv Δ < 0`. -/
theorem strict_reversal_of_not_proportional {m : Nat} (wu wv : Fin m → Int)
    (hu : ∀ l, 0 < wu l) (hv : ∀ l, 0 < wv l)
    (hnp : ¬ Proportional wu wv) :
    ∃ Δ : Fin m → Int, 0 < eval wu Δ ∧ eval wv Δ < 0 := by
  have hex : ∃ l1 l2 : Fin m, wu l1 * wv l2 > wu l2 * wv l1 := by
    by_cases h : ∀ l1 l2 : Fin m, wu l1 * wv l2 = wu l2 * wv l1
    · exact absurd h hnp
    · -- Use classical choice to extract a failing pair.
      have hne : ∃ l1 l2 : Fin m, wu l1 * wv l2 ≠ wu l2 * wv l1 := by
        apply Classical.byContradiction
        intro hall
        apply h
        intro l1 l2
        apply Classical.byContradiction
        intro hdiff
        exact hall ⟨l1, l2, hdiff⟩
      obtain ⟨l1, l2, hdiff⟩ := hne
      by_cases hlt : wu l1 * wv l2 > wu l2 * wv l1
      · exact ⟨l1, l2, hlt⟩
      · exact ⟨l2, l1, by omega⟩
  obtain ⟨l1, l2, hgt⟩ := hex
  have hne : l1 ≠ l2 := by
    intro heq
    subst heq
    omega
  let k : Int := wu l1 + 1
  let Δ : Fin m → Int := fun l =>
    if l = l1 then k * wv l2 - 1
    else if l = l2 then -(k * wv l1)
    else 0
  refine ⟨Δ, ?_, ?_⟩
  · have hfun : (fun l => wu l * Δ l) =
        (fun l => if l = l1 then wu l1 * (k * wv l2 - 1)
          else if l = l2 then wu l2 * (-(k * wv l1)) else 0) := by
      funext l
      by_cases h1 : l = l1
      · subst h1; simp [Δ]
      · by_cases h2 : l = l2
        · subst h2; simp [Δ, h1]
        · simp [Δ, h1, h2]
    rw [eval, hfun, sumFin_two_points hne]
    have h1 : wu l1 * (k * wv l2 - 1) + wu l2 * -(k * wv l1) =
        k * (wu l1 * wv l2 - wu l2 * wv l1) - wu l1 := by
      rw [Int.mul_sub, Int.mul_one, Int.mul_neg]
      have ha : wu l1 * (k * wv l2) = k * (wu l1 * wv l2) := by
        rw [← Int.mul_assoc, Int.mul_comm (wu l1) k, Int.mul_assoc]
      have hb : wu l2 * (k * wv l1) = k * (wu l2 * wv l1) := by
        rw [← Int.mul_assoc, Int.mul_comm (wu l2) k, Int.mul_assoc]
      rw [ha, hb, Int.mul_sub]
      omega
    rw [h1]
    have hk : 0 < k := by dsimp [k]; have := hu l1; omega
    have hdiff : 1 ≤ wu l1 * wv l2 - wu l2 * wv l1 := by omega
    have hmul : k * 1 ≤ k * (wu l1 * wv l2 - wu l2 * wv l1) :=
      Int.mul_le_mul_of_nonneg_left hdiff (by omega)
    dsimp [k] at hmul ⊢
    omega
  · have hfun : (fun l => wv l * Δ l) =
        (fun l => if l = l1 then wv l1 * (k * wv l2 - 1)
          else if l = l2 then wv l2 * (-(k * wv l1)) else 0) := by
      funext l
      by_cases h1 : l = l1
      · subst h1; simp [Δ]
      · by_cases h2 : l = l2
        · subst h2; simp [Δ, h1]
        · simp [Δ, h1, h2]
    rw [eval, hfun, sumFin_two_points hne]
    have h2 : wv l1 * (k * wv l2 - 1) + wv l2 * -(k * wv l1) = -wv l1 := by
      rw [Int.mul_sub, Int.mul_one, Int.mul_neg]
      have ha : wv l1 * (k * wv l2) = k * (wv l1 * wv l2) := by
        rw [← Int.mul_assoc, Int.mul_comm (wv l1) k, Int.mul_assoc]
      have hb : wv l2 * (k * wv l1) = k * (wv l1 * wv l2) := by
        rw [← Int.mul_assoc, Int.mul_comm (wv l2) k, Int.mul_assoc, Int.mul_comm (wv l2) (wv l1)]
      rw [ha, hb]
      omega
    rw [h2]
    have := hv l1
    omega

/-- Exact characterization: for strictly positive leaf weights, dynamic consistency holds
    if and only if pre-fork and post-fork weights are proportional. -/
theorem dynamicallyConsistent_iff_proportional {m : Nat} (wu wv : Fin m → Int)
    (hu : ∀ l, 0 < wu l) (hv : ∀ l, 0 < wv l) :
    DynamicallyConsistent wu wv ↔ Proportional wu wv := by
  constructor
  · intro hdc
    apply Classical.byContradiction
    intro hnp
    obtain ⟨Δ, hpos, hneg⟩ := strict_reversal_of_not_proportional wu wv hu hv hnp
    have hposv := (hdc Δ).mp hpos
    omega
  · intro hprop Δ
    cases m with
    | zero => simp [eval, sumFin]
    | succ m' =>
      let l0 : Fin (m' + 1) := 0
      have hscale : wv l0 * eval wu Δ = wu l0 * eval wv Δ := by
        rw [eval, eval, sumFin_mul_left, sumFin_mul_left]
        apply sumFin_congr
        intro l
        have hp := hprop l l0
        calc
          wv l0 * (wu l * Δ l) = (wu l * wv l0) * Δ l := by
            rw [← Int.mul_assoc, Int.mul_comm (wv l0) (wu l)]
          _ = (wu l0 * wv l) * Δ l := by rw [hp]
          _ = wu l0 * (wv l * Δ l) := by rw [Int.mul_assoc]
      have hu0 : 0 < wu l0 := hu l0
      have hv0 : 0 < wv l0 := hv l0
      constructor
      · intro hpos
        have hmul : 0 < wv l0 * eval wu Δ := Int.mul_pos hv0 hpos
        rw [hscale] at hmul
        exact Int.pos_of_mul_pos_right hmul (by omega)
      · intro hpos
        have hmul : 0 < wu l0 * eval wv Δ := Int.mul_pos hu0 hpos
        rw [← hscale] at hmul
        exact Int.pos_of_mul_pos_right hmul (by omega)

/-- Unnormalized equal-leaf concern (`w = 1`) is always dynamically consistent. -/
theorem unnormalized_always_consistent (m : Nat) :
    DynamicallyConsistent (fun _ : Fin m => (1 : Int)) (fun _ : Fin m => (1 : Int)) := by
  rw [dynamicallyConsistent_iff_proportional _ _ (fun _ => by omega) (fun _ => by omega)]
  intro _ _; rfl

/-- Clone-stuffing vulnerability: under unnormalized equal-leaf concern, splitting branch A
    into 3 identical copies reverses a trade (+1 per copy of A, -2 on B) from -1 < 0 to +1 > 0. -/
theorem unnormalized_clone_stuffing :
    let before := eval (fun _ : Fin 2 => (1 : Int)) (fun i => if i.val == 0 then 1 else -2)
    let after := eval (fun _ : Fin 4 => (1 : Int)) (fun i => if i.val < 3 then 1 else -2)
    before < 0 ∧ 0 < after := by
  decide

/-- Splitting invariance of normalized branch-splitting weights: replacing a leaf of weight `w`
    by `k` copies whose weights sum to `w` leaves the value of any uniform payoff `v` unchanged. -/
theorem normalized_splitting_invariant {k : Nat} (shares : Fin k → Int) (w v : Int)
    (hsum : sumFin shares = w) :
    eval shares (fun _ => v) = w * v := by
  rw [eval]
  have hcomm : sumFin (fun l => shares l * v) = v * sumFin shares := by
    rw [sumFin_mul_left]
    apply sumFin_congr
    intro l
    exact Int.mul_comm _ _
  rw [hcomm, hsum, Int.mul_comm]

/-- Asymmetric reconvergence obstruction: whenever a fork `u → v` has a positive bypass weight `r1 > 0`
    reaching leaf 1 of `v` while no bypass reaches leaf 2 (`r2 = 0`), NO positive branch-splitting
    weights `(p, w1, w2, r1)` can be dynamically consistent, and a strict preference reversal exists. -/
theorem asymmetric_reconvergence_breaks_all_kernels (p w1 w2 r1 : Int)
    (hp : 0 < p) (hw1 : 0 < w1) (hw2 : 0 < w2) (hr1 : 0 < r1) :
    let wu : Fin 2 → Int := fun i => if i.val == 0 then p * w1 + r1 else p * w2
    let wv : Fin 2 → Int := fun i => if i.val == 0 then w1 else w2
    ¬ DynamicallyConsistent wu wv ∧ ∃ Δ : Fin 2 → Int, 0 < eval wu Δ ∧ eval wv Δ < 0 := by
  intro wu wv
  have hu : ∀ l, 0 < wu l := by
    intro l
    match l with
    | ⟨0, _⟩ =>
      have : 0 < p * w1 := Int.mul_pos hp hw1
      simp only [wu, beq_self_eq_true, ↓reduceIte]
      omega
    | ⟨1, _⟩ =>
      simp only [wu, show (1 == 0) = false by rfl, Bool.false_eq_true, ↓reduceIte]
      exact Int.mul_pos hp hw2
  have hv : ∀ l, 0 < wv l := by
    intro l
    match l with
    | ⟨0, _⟩ => simpa [wv] using hw1
    | ⟨1, _⟩ => simpa [wv] using hw2
  have hnp : ¬ Proportional wu wv := by
    intro hprop
    have h01 : (p * w1 + r1) * w2 = p * w2 * w1 := hprop 0 1
    have hmul : (p * w1 + r1) * w2 = p * w1 * w2 + r1 * w2 := Int.add_mul _ _ _
    have hrhs : p * w2 * w1 = p * w1 * w2 := by
      rw [Int.mul_assoc, Int.mul_comm w2 w1, ← Int.mul_assoc]
    have hpos : 0 < r1 * w2 := Int.mul_pos hr1 hw2
    omega
  refine ⟨fun hdc => hnp ((dynamicallyConsistent_iff_proportional wu wv hu hv).mp hdc),
    strict_reversal_of_not_proportional wu wv hu hv hnp⟩

/-- Concrete 5-stage diamond witness (`0 → {1, 2}`, `1 → {3, 4}`, `2 → {3}`):
    under uniform branch splitting, `w(0) = (3/4, 1/4)` (scaled `(3, 1)`) and `w(1) = (1/2, 1/2)`
    (scaled `(1, 1)`). Trade `Δ = (+2, -3)` is strictly preferred before the fork (`+3 > 0`)
    and strictly rejected after the fork (`-1 < 0`). -/
theorem diamond_witness_reversal :
    let wu : Fin 2 → Int := fun i => if i.val == 0 then 3 else 1
    let wv : Fin 2 → Int := fun _ => 1
    let Δ : Fin 2 → Int := fun i => if i.val == 0 then 2 else -3
    0 < eval wu Δ ∧ eval wv Δ < 0 := by
  decide

#print axioms strict_reversal_of_not_proportional
#print axioms dynamicallyConsistent_iff_proportional
#print axioms unnormalized_always_consistent
#print axioms unnormalized_clone_stuffing
#print axioms normalized_splitting_invariant
#print axioms asymmetric_reconvergence_breaks_all_kernels
#print axioms diamond_witness_reversal

end Parfit.P2.BranchingPrudence
