namespace Hume.H1.NoFreeLunch

/-- A deterministic predictor maps an observed binary prefix of length `m` to a predicted next bit. -/
abbrev Predictor (m : Nat) := (Fin m → Bool) → Bool

/-- Indicator score (1 if prediction matches the realized next bit, 0 otherwise). -/
def score (pred actual : Bool) : Int :=
  if pred == actual then 1 else 0

/-- A prior assigns a weight to each `(prefix, nextBit)` world. -/
abbrev Prior (m : Nat) := (Fin m → Bool) → Bool → Int

/-- Expected score of predictor `A` conditional on observed prefix `obs` under prior `μ`. -/
def prefixScore {m : Nat} (μ : Prior m) (A : Predictor m) (obs : Fin m → Bool) : Int :=
  μ obs false * score (A obs) false + μ obs true * score (A obs) true

/-- Future-symmetry: for every observed prefix, both next-bit continuations have equal prior weight. -/
def FutureSymmetric {m : Nat} (μ : Prior m) : Prop :=
  ∀ obs : Fin m → Bool, μ obs false = μ obs true

/-- Goodman's grue involution: flipping the unobserved future bit leaves the observed prefix
    unchanged and inverts whether `A` is right. -/
theorem grue_flips_accuracy (pred actual : Bool) :
    score pred actual + score pred (!actual) = 1 := by
  cases pred <;> cases actual <;> decide

/-- Per-prefix No Free Lunch: under any future-symmetric prior `μ`, EVERY predictor `A`
    achieves the exact same conditional score `μ obs true` on every prefix `obs`. -/
theorem prefixScore_of_futureSymmetric {m : Nat} (μ : Prior m) (hsym : FutureSymmetric μ)
    (A : Predictor m) (obs : Fin m → Bool) :
    prefixScore μ A obs = μ obs true := by
  unfold prefixScore
  rw [hsym obs]
  cases A obs <;> simp [score]

/-- No-Free-Lunch theorem: under any future-symmetric prior (in particular the uniform prior),
    NO predictor can outperform any other predictor on any observed prefix. -/
theorem no_advantage_under_futureSymmetric {m : Nat} (μ : Prior m) (hsym : FutureSymmetric μ)
    (A B : Predictor m) (obs : Fin m → Bool) :
    prefixScore μ A obs = prefixScore μ B obs := by
  rw [prefixScore_of_futureSymmetric μ hsym A obs, prefixScore_of_futureSymmetric μ hsym B obs]

/-- Exact characterization of when predictor `A` strictly beats predictor `B` on prefix `obs`:
    they must make opposite predictions AND the prior must strictly favor `A`'s prediction. -/
theorem strict_advantage_iff {m : Nat} (μ : Prior m) (A B : Predictor m) (obs : Fin m → Bool) :
    prefixScore μ B obs < prefixScore μ A obs ↔
      A obs ≠ B obs ∧ μ obs (B obs) < μ obs (A obs) := by
  unfold prefixScore
  cases ha : A obs <;> cases hb : B obs <;> simp [score]

#print axioms grue_flips_accuracy
#print axioms prefixScore_of_futureSymmetric
#print axioms no_advantage_under_futureSymmetric
#print axioms strict_advantage_iff

end Hume.H1.NoFreeLunch
