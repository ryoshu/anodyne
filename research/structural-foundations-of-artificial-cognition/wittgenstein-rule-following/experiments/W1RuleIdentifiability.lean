namespace Wittgenstein.W1.RuleIdentifiability

/-- A continuation rule maps natural-number steps to integer outputs. -/
abbrev Rule := Nat → Int

/-- A finite teaching set `S` uniquely identifies `f` within hypothesis class `C`
    if every rule `g ∈ C` agreeing with `f` on `S` equals `f` everywhere. -/
def IsTeachingSet (C : Rule → Prop) (f : Rule) (S : List Nat) : Prop :=
  C f ∧ ∀ g, C g → (∀ x ∈ S, g x = f x) → ∀ n, g n = f n

/-- A class `C` is bent-closed at `f` if for every finite threshold `N`, there is a rival
    `g ∈ C` agreeing with `f` on all `n < N` yet disagreeing at some `m`. -/
def BentClosedAt (C : Rule → Prop) (f : Rule) : Prop :=
  ∀ N : Nat, ∃ g : Rule, C g ∧ (∀ n, n < N → g n = f n) ∧ ∃ m, g m ≠ f m

private def listMax : List Nat → Nat
  | [] => 0
  | x :: xs => Nat.max x (listMax xs)

private theorem le_listMax {x : Nat} {xs : List Nat} (hx : x ∈ xs) : x ≤ listMax xs := by
  induction xs with
  | nil => cases hx
  | cons y ys ih =>
    cases hx with
    | head => exact Nat.le_max_left x (listMax ys)
    | tail _ h => exact Nat.le_trans (ih h) (Nat.le_max_right y (listMax ys))

/-- Kripkean bent-rule theorem: if `C` is bent-closed at `f`, NO finite observation set
    can uniquely identify `f` within `C`. -/
theorem no_finite_teaching_set_of_bentClosed (C : Rule → Prop) (f : Rule)
    (hbent : BentClosedAt C f) (S : List Nat) : ¬ IsTeachingSet C f S := by
  intro ⟨_, huniq⟩
  obtain ⟨g, hCg, hagree, m, hneq⟩ := hbent (listMax S + 1)
  have hS : ∀ x ∈ S, g x = f x := fun x hx => hagree x (Nat.lt_succ_of_le (le_listMax hx))
  exact hneq (huniq g hCg hS m)

/-- Concrete Kripke witness: threshold-bent versions of `plus2 (n ↦ n + 2)` rule out
    every finite teaching set. -/
def plus2 : Rule := fun n => (n : Int) + 2

def quus2 (N : Nat) : Rule := fun n => if n < N then (n : Int) + 2 else (n : Int) + 4

def BentPlus2Class (g : Rule) : Prop :=
  g = plus2 ∨ ∃ N : Nat, g = quus2 N

theorem bentPlus2_no_teaching_set (S : List Nat) :
    ¬ IsTeachingSet BentPlus2Class plus2 S := by
  apply no_finite_teaching_set_of_bentClosed BentPlus2Class plus2
  intro N
  refine ⟨quus2 N, Or.inr ⟨N, rfl⟩, ?_, N, ?_⟩
  · intro n hn; simp [quus2, plus2, hn]
  · simp [quus2, plus2]

/-! ### Exact finite teaching sets: affine rules -/

/-- Affine rules `n ↦ a * n + b` with integer parameters. -/
def IsAffine (f : Rule) : Prop :=
  ∃ a b : Int, ∀ n : Nat, f n = a * (n : Int) + b

/-- Any single observation fails to identify an affine rule. -/
theorem affine_one_point_ambiguous (a b : Int) (x0 : Nat) :
    ¬ IsTeachingSet IsAffine (fun n => a * (n : Int) + b) [x0] := by
  intro ⟨_, huniq⟩
  let g : Rule := fun n => (a + 1) * (n : Int) + (b - (x0 : Int))
  have hgAff : IsAffine g := ⟨a + 1, b - (x0 : Int), fun _ => rfl⟩
  have hagree : ∀ x ∈ [x0], g x = a * (x : Int) + b := by
    intro x hx
    cases hx with
    | head =>
      dsimp [g]
      rw [Int.add_mul, Int.one_mul]
      omega
    | tail _ h => cases h
  have hdiff := huniq g hgAff hagree (x0 + 1)
  dsimp [g] at hdiff
  rw [Int.add_mul, Int.one_mul] at hdiff
  omega

/-- Any two distinct observations uniquely identify an affine rule across all of `Nat`. -/
theorem affine_two_points_identify (a b : Int) {x0 x1 : Nat} (hne : x0 ≠ x1) :
    IsTeachingSet IsAffine (fun n => a * (n : Int) + b) [x0, x1] := by
  refine ⟨⟨a, b, fun _ => rfl⟩, ?_⟩
  rintro g ⟨a', b', hg⟩ hagree n
  have h0 : a' * (x0 : Int) + b' = a * (x0 : Int) + b := by
    rw [← hg x0]; exact hagree x0 (by simp)
  have h1 : a' * (x1 : Int) + b' = a * (x1 : Int) + b := by
    rw [← hg x1]; exact hagree x1 (by simp)
  have hdiff : (a' - a) * ((x1 : Int) - (x0 : Int)) = 0 := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
    omega
  have hxne : (x1 : Int) - (x0 : Int) ≠ 0 := by omega
  have ha : a' = a := by
    cases Int.mul_eq_zero.mp hdiff with
    | inl h => omega
    | inr h => exact absurd h hxne
  subst ha
  have hb : b' = b := by omega
  subst hb
  exact hg n

/-! ### Exact finite teaching sets: `p`-periodic rules -/

/-- `p`-periodic rules: `f (n + p) = f n` for all `n`. -/
def IsPeriodic (p : Nat) (f : Rule) : Prop :=
  ∀ n : Nat, f (n + p) = f n

private theorem periodic_mod {p : Nat} {f : Rule} (hf : IsPeriodic p f) (n : Nat) :
    f n = f (n % p) := by
  suffices ∀ q r, f (r + q * p) = f r by
    have hdiv : n % p + (n / p) * p = n := by
      have := Nat.mod_add_div n p
      rw [Nat.mul_comm] at this
      exact this
    have hstep := this (n / p) (n % p)
    rwa [hdiv] at hstep
  intro q
  induction q with
  | zero => intro r; simp
  | succ q ih =>
    intro r
    have heq : r + (q + 1) * p = (r + q * p) + p := by
      rw [Nat.add_mul, Nat.one_mul, Nat.add_assoc]
    rw [heq, hf, ih]

/-- For `p > 0`, observing the prefix `[0, 1, ..., p - 1]` uniquely identifies any `p`-periodic rule. -/
theorem periodic_prefix_identifies {p : Nat} (hp : 0 < p) (f : Rule) (hf : IsPeriodic p f) :
    IsTeachingSet (IsPeriodic p) f (List.range p) := by
  refine ⟨hf, ?_⟩
  intro g hg hagree n
  rw [periodic_mod hg n, periodic_mod hf n]
  exact hagree (n % p) (List.mem_range.mpr (Nat.mod_lt n hp))

/-- Omitting any residue class `r < p` leaves every `p`-periodic rule underdetermined. -/
theorem periodic_missing_residue_ambiguous {p : Nat} (f : Rule) (hf : IsPeriodic p f)
    (S : List Nat) (r : Nat) (hr : r < p) (hmiss : ∀ x ∈ S, x % p ≠ r) :
    ¬ IsTeachingSet (IsPeriodic p) f S := by
  intro ⟨_, huniq⟩
  let g : Rule := fun n => if n % p == r then f n + 1 else f n
  have hgPer : IsPeriodic p g := by
    intro n
    dsimp [g]
    rw [Nat.add_mod_right, hf n]
  have hagree : ∀ x ∈ S, g x = f x := by
    intro x hx
    have hne : (x % p == r) = false := beq_false_of_ne (hmiss x hx)
    simp only [g, hne, Bool.false_eq_true, ↓reduceIte]
  have hdiff := huniq g hgPer hagree r
  have hrmod : r % p = r := Nat.mod_eq_of_lt hr
  simp only [g, hrmod, beq_self_eq_true, ↓reduceIte] at hdiff
  omega

#print axioms no_finite_teaching_set_of_bentClosed
#print axioms bentPlus2_no_teaching_set
#print axioms affine_one_point_ambiguous
#print axioms affine_two_points_identify
#print axioms periodic_prefix_identifies
#print axioms periodic_missing_residue_ambiguous

end Wittgenstein.W1.RuleIdentifiability
