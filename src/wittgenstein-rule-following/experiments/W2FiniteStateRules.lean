namespace Wittgenstein.W2.FiniteStateRules

/-- A deterministic autonomous finite-state continuation machine with `k` states. -/
structure Machine (k : Nat) where
  init : Fin k
  step : Fin k → Fin k
  out : Fin k → Nat

/-- State of machine `M` after `t` steps. -/
def stateAt {k : Nat} (M : Machine k) : Nat → Fin k
  | 0 => M.init
  | t + 1 => M.step (stateAt M t)

/-- Observable output of machine `M` at step `t`. -/
def run {k : Nat} (M : Machine k) (t : Nat) : Nat :=
  M.out (stateAt M t)

private theorem stateAt_add {k : Nat} (M : Machine k) (a b : Nat) :
    stateAt M (a + b) = stateAt { M with init := stateAt M a } b := by
  induction b with
  | zero => rfl
  | succ b ih =>
    change M.step (stateAt M (a + b)) = M.step (stateAt { M with init := stateAt M a } b)
    rw [ih]

private theorem stateAt_repeat {k : Nat} (M : Machine k) {i j : Nat}
    (h : stateAt M i = stateAt M j) (d : Nat) :
    stateAt M (i + d) = stateAt M (j + d) := by
  induction d with
  | zero => exact h
  | succ d ih =>
    change M.step (stateAt M (i + d)) = M.step (stateAt M (j + d))
    rw [ih]

/-- Pigeonhole principle on `Fin m`: any function `f : Fin (m + 1) → Fin m` has a collision. -/
private theorem fin_pigeonhole :
    ∀ {m : Nat} (f : Fin (m + 1) → Fin m), ∃ a b : Fin (m + 1), a.val < b.val ∧ f a = f b
  | 0, f => Fin.elim0 (f 0)
  | m + 1, f => by
    by_cases hex : ∃ i : Fin (m + 1), f i.castSucc = f (Fin.last (m + 1))
    · obtain ⟨i, hi⟩ := hex
      exact ⟨i.castSucc, Fin.last (m + 1), i.isLt, hi⟩
    · -- None of `0..m` hits `f (last)`, so swap `f (last)` with `last` to land in `Fin m`!
      let target := f (Fin.last (m + 1))
      let swap (y : Fin (m + 1)) : Fin (m + 1) :=
        if y == target then Fin.last m
        else if y == Fin.last m then target
        else y
      have hswap_inj : ∀ y1 y2, swap y1 = swap y2 → y1 = y2 := by
        intro y1 y2 h
        dsimp [swap] at h
        by_cases h1 : y1 = target <;> by_cases h2 : y2 = target
        · exact h1.trans h2.symm
        · subst h1
          have hb2 : (y2 == target) = false := beq_false_of_ne h2
          simp only [beq_self_eq_true, ↓reduceIte, hb2, Bool.false_eq_true] at h
          by_cases h2m : y2 = Fin.last m
          · subst h2m
            simp only [beq_self_eq_true, ↓reduceIte] at h
            exact absurd h h2
          · have hb2m : (y2 == Fin.last m) = false := beq_false_of_ne h2m
            simp only [hb2m, Bool.false_eq_true, ↓reduceIte] at h
            exact absurd h.symm h2m
        · subst h2
          have hb1 : (y1 == target) = false := beq_false_of_ne h1
          simp only [beq_self_eq_true, ↓reduceIte, hb1, Bool.false_eq_true] at h
          by_cases h1m : y1 = Fin.last m
          · subst h1m
            simp only [beq_self_eq_true, ↓reduceIte] at h
            exact absurd h.symm h1
          · have hb1m : (y1 == Fin.last m) = false := beq_false_of_ne h1m
            simp only [hb1m, Bool.false_eq_true, ↓reduceIte] at h
            exact absurd h h1m
        · have hb1 : (y1 == target) = false := beq_false_of_ne h1
          have hb2 : (y2 == target) = false := beq_false_of_ne h2
          simp only [hb1, hb2, Bool.false_eq_true, ↓reduceIte] at h
          by_cases h1m : y1 = Fin.last m <;> by_cases h2m : y2 = Fin.last m
          · exact h1m.trans h2m.symm
          · subst h1m
            have hb2m : (y2 == Fin.last m) = false := beq_false_of_ne h2m
            simp only [beq_self_eq_true, ↓reduceIte, hb2m, Bool.false_eq_true] at h
            exact absurd h.symm h2
          · subst h2m
            have hb1m : (y1 == Fin.last m) = false := beq_false_of_ne h1m
            simp only [beq_self_eq_true, ↓reduceIte, hb1m, Bool.false_eq_true] at h
            exact absurd h h1
          · have hb1m : (y1 == Fin.last m) = false := beq_false_of_ne h1m
            have hb2m : (y2 == Fin.last m) = false := beq_false_of_ne h2m
            simp only [hb1m, hb2m, Bool.false_eq_true, ↓reduceIte] at h
            exact h
      have hlt (i : Fin (m + 1)) : (swap (f i.castSucc)).val < m := by
        have hne : f i.castSucc ≠ target := fun h => hex ⟨i, h⟩
        have hne_last : swap (f i.castSucc) ≠ Fin.last m := by
          intro heq
          have : swap (f i.castSucc) = swap target := by
            rw [heq]; simp [swap]
          exact hne (hswap_inj _ _ this)
        have hle := (swap (f i.castSucc)).isLt
        have hval_ne : (swap (f i.castSucc)).val ≠ m := fun hv => hne_last (Fin.ext hv)
        omega
      let g : Fin (m + 1) → Fin m := fun i => ⟨(swap (f i.castSucc)).val, hlt i⟩
      obtain ⟨a, b, hab, hgab⟩ := fin_pigeonhole g
      have hsw : swap (f a.castSucc) = swap (f b.castSucc) :=
        Fin.ext (congrArg (fun x : Fin m => x.val) hgab)
      exact ⟨a.castSucc, b.castSucc, hab, hswap_inj _ _ hsw⟩

/-- Product machine encoding the joint state `(s₁, s₂) ∈ Fin (k₁ * k₂)`. -/
def pairCode {k1 k2 : Nat} (s1 : Fin k1) (s2 : Fin k2) : Fin (k1 * k2) :=
  ⟨s1.val * k2 + s2.val, by
    have h1 := s1.isLt
    have h2 := s2.isLt
    have : (s1.val + 1) * k2 ≤ k1 * k2 := Nat.mul_le_mul_right k2 h1
    rw [Nat.add_mul, Nat.one_mul] at this
    omega⟩

private theorem pairCode_inj {k1 k2 : Nat} {a1 b1 : Fin k1} {a2 b2 : Fin k2}
    (h : pairCode a1 a2 = pairCode b1 b2) : a1 = b1 ∧ a2 = b2 := by
  have hv : a1.val * k2 + a2.val = b1.val * k2 + b2.val := congrArg Fin.val h
  have ha2 := a2.isLt
  have hb2 := b2.isLt
  have hmod : a2.val = b2.val := by
    have h1 := congrArg (fun x => x % k2) hv
    rw [Nat.mul_add_mod_self_right, Nat.mul_add_mod_self_right,
      Nat.mod_eq_of_lt ha2, Nat.mod_eq_of_lt hb2] at h1
    exact h1
  have hk2 : 0 < k2 := Nat.lt_of_le_of_lt (Nat.zero_le _) ha2
  have hdiv : a1.val = b1.val := by
    have hmul : a1.val * k2 = b1.val * k2 := by omega
    exact Nat.eq_of_mul_eq_mul_right hk2 hmul
  exact ⟨Fin.ext hdiv, Fin.ext hmod⟩

/-- Bounded-state prefix forcing: if two deterministic finite-state machines with `k1` and `k2`
    states produce the same output on the first `k1 * k2` steps, they agree on ALL steps forever. -/
theorem bounded_machines_agree_forever_of_prefix {k1 k2 : Nat}
    (M1 : Machine k1) (M2 : Machine k2)
    (hprefix : ∀ t, t < k1 * k2 → run M1 t = run M2 t) :
    ∀ t : Nat, run M1 t = run M2 t := by
  let f : Fin (k1 * k2 + 1) → Fin (k1 * k2) :=
    fun t => pairCode (stateAt M1 t.val) (stateAt M2 t.val)
  obtain ⟨a, b, hab, hfab⟩ := fin_pigeonhole f
  obtain ⟨h1, h2⟩ := pairCode_inj hfab
  have hbLe : b.val ≤ k1 * k2 := Nat.le_of_lt_succ b.isLt
  let p := b.val - a.val
  have hpPos : 0 < p := by omega
  have hstep1 : ∀ t, a.val ≤ t → stateAt M1 (t + p) = stateAt M1 t := by
    intro t ht
    have heq : t = a.val + (t - a.val) := by omega
    have heq2 : t + p = b.val + (t - a.val) := by omega
    rw [heq2, ← stateAt_repeat M1 h1 (t - a.val), ← heq]
  have hstep2 : ∀ t, a.val ≤ t → stateAt M2 (t + p) = stateAt M2 t := by
    intro t ht
    have heq : t = a.val + (t - a.val) := by omega
    have heq2 : t + p = b.val + (t - a.val) := by omega
    rw [heq2, ← stateAt_repeat M2 h2 (t - a.val), ← heq]
  -- Reduce any `t` by strong induction on `t` into `< k1 * k2`.
  suffices ∀ n t, t ≤ n → run M1 t = run M2 t from fun t => this t t (Nat.le_refl _)
  intro n
  induction n with
  | zero =>
    intro t ht
    have ht0 : t = 0 := by omega
    subst ht0
    have hpos : 0 < k1 * k2 := by omega
    exact hprefix 0 hpos
  | succ n ih =>
    intro t ht
    by_cases hlt : t < k1 * k2
    · exact hprefix t hlt
    · have hge : a.val ≤ t - p := by omega
      have hlt' : t - p ≤ n := by omega
      have hre1 : stateAt M1 t = stateAt M1 (t - p) := by
        have h := hstep1 (t - p) hge
        have heq : (t - p) + p = t := by omega
        rwa [heq] at h
      have hre2 : stateAt M2 t = stateAt M2 (t - p) := by
        have h := hstep2 (t - p) hge
        have heq : (t - p) + p = t := by omega
        rwa [heq] at h
      unfold run
      rw [hre1, hre2]
      exact ih (t - p) hlt'

/-! ### Extensional equality with distinct internal state rules -/

/-- A 1-state machine outputting constant `2` forever. -/
def oneStateConst2 : Machine 1 where
  init := 0
  step := fun _ => 0
  out := fun _ => 2

/-- A 2-state alternating machine (`0 ↔ 1`) that also outputs `2` in every state. -/
def twoStateAlternating2 : Machine 2 where
  init := 0
  step := fun s => if s == 0 then 1 else 0
  out := fun _ => 2

/-- Behavioral observations (even infinitely many!) cannot distinguish `oneStateConst2` from
    `twoStateAlternating2`, even though `twoStateAlternating2` alternates between two distinct states. -/
theorem extensionally_identical_distinct_internals :
    (∀ t : Nat, run oneStateConst2 t = run twoStateAlternating2 t) ∧
    stateAt twoStateAlternating2 0 ≠ stateAt twoStateAlternating2 1 := by
  refine ⟨fun _ => rfl, by decide⟩

#print axioms bounded_machines_agree_forever_of_prefix
#print axioms extensionally_identical_distinct_internals

end Wittgenstein.W2.FiniteStateRules
