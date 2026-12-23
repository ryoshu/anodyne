import Lean

namespace KantComposition

/-- A prefix cylinder contains streams agreeing on the first n bits. -/
def cylinder (n : Nat) (center stream : Nat → Bool) : Prop :=
  ∀ i, i < n → stream i = center i

def flipAt (n : Nat) (stream : Nat → Bool) (i : Nat) : Bool :=
  if i = n then !(stream i) else stream i

theorem cylinder_split (n : Nat) (center stream : Nat → Bool) :
    cylinder n center stream ↔
      cylinder (n + 1) center stream ∨ cylinder (n + 1) (flipAt n center) stream := by
  constructor
  · intro h
    by_cases bit : stream n = center n
    · left
      intro i hi
      by_cases eq : i = n
      · simpa [eq] using bit
      · exact h i (by omega)
    · right
      intro i hi
      by_cases eq : i = n
      · subst i
        cases hs : stream n <;> cases hc : center n <;> simp_all [flipAt]
      · simpa [flipAt, eq] using h i (by omega)
  · intro h i hi
    rcases h with h | h
    · exact h i (by omega)
    · simpa [flipAt, show i ≠ n by omega] using h i (by omega)

theorem split_children_disjoint (n : Nat) (center stream : Nat → Bool) :
    ¬ (cylinder (n + 1) center stream ∧
       cylinder (n + 1) (flipAt n center) stream) := by
  intro ⟨a, b⟩
  have ha := a n (by omega)
  have hb := b n (by omega)
  simp [flipAt] at hb
  cases hc : center n <;> simp_all

theorem split_children_inhabited (n : Nat) (center : Nat → Bool) :
    cylinder (n + 1) center center ∧
      cylinder (n + 1) (flipAt n center) (flipAt n center) := by
  exact ⟨fun _ _ => rfl, fun _ _ => rfl⟩

/-- The first child is a proper subcollection of its parent. -/
theorem proper_refinement (n : Nat) (center : Nat → Bool) :
    (∀ stream, cylinder (n + 1) center stream → cylinder n center stream) ∧
    (∃ stream, cylinder n center stream ∧ ¬ cylinder (n + 1) center stream) := by
  constructor
  · intro stream h i hi
    exact h i (by omega)
  · refine ⟨flipAt n center, ?_, ?_⟩
    · intro i hi
      simp [flipAt, show i ≠ n by omega]
    · intro h
      have atBoundary := h n (by omega)
      simp [flipAt] at atBoundary

/-- In a ranked part system, a nonempty collection has a least rank.
    If every non-atomic part has a smaller part, this part is atomic. -/
theorem minimal_rank_atom {α : Type} (rank : α → Nat) (smaller : α → α → Prop)
    (decreases : ∀ a b, smaller b a → rank b < rank a)
    (start : α) : ∃ a, ∀ b, ¬ smaller b a := by
  classical
  have descend : ∀ n, ∀ a, rank a = n → ∃ x, ∀ b, ¬ smaller b x := by
    intro n
    induction n using Nat.strongRecOn with
    | ind n ih =>
      intro a ha
      by_cases next : ∃ b, smaller b a
      · obtain ⟨b, hb⟩ := next
        exact ih (rank b) (ha ▸ decreases a b hb) b rfl
      · exact ⟨a, fun b hb => next ⟨b, hb⟩⟩
  exact descend (rank start) start rfl

#print axioms cylinder_split
#print axioms proper_refinement
#print axioms minimal_rank_atom

end KantComposition
