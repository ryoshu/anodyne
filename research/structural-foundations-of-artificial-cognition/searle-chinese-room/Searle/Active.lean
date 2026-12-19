import Searle.Evidence

namespace Searle.Active

variable {H E O T : Type}

/-- Evidence from every allowed query, as predicted by a realized hypothesis. -/
def AllEvidence (predict : H → E → O) (admissible : H → Prop)
    (allowed : E → Prop) (realized h : H) : Prop :=
  admissible h ∧ ∀ query, allowed query → predict h query = predict realized query

def TargetSeparating (predict : H → E → O) (admissible : H → Prop)
    (allowed : E → Prop) (target : H → T) : Prop :=
  ∀ h k, admissible h → admissible k → target h ≠ target k →
    ∃ query, allowed query ∧ predict h query ≠ predict k query

theorem separating_iff_uniformIdentification (predict : H → E → O)
    (admissible : H → Prop) (allowed : E → Prop) (target : H → T) :
    TargetSeparating predict admissible allowed target ↔
      ∀ realized, admissible realized → Identifies (AllEvidence predict admissible allowed realized) target := by
  classical
  constructor
  · intro separates realized valid
    refine ⟨⟨realized, valid, fun _ _ => rfl⟩, ?_⟩
    intro h k left right
    by_cases same : target h = target k
    · exact same
    · obtain ⟨query, permitted, distinguish⟩ := separates h k left.1 right.1 same
      exact False.elim (distinguish ((left.2 query permitted).trans (right.2 query permitted).symm))
  · intro identify h k validH validK different
    by_cases separates : ∃ query, allowed query ∧ predict h query ≠ predict k query
    · exact separates
    · have agree : AllEvidence predict admissible allowed k h := by
        refine ⟨validH, ?_⟩
        intro query permitted
        by_cases same : predict h query = predict k query
        · exact same
        · exact False.elim (separates ⟨query, permitted, same⟩)
      exact False.elim (different ((identify k validK).2 h k agree ⟨validK, fun _ _ => rfl⟩))

inductive Tree (E T : Type)
  | result (label : T)
  | test (query : E) (ifFalse ifTrue : Tree E T)

namespace Tree

def run (answer : E → Bool) : Tree E T → T
  | .result label => label
  | .test query ifFalse ifTrue => if answer query then ifTrue.run answer else ifFalse.run answer

def depth : Tree E T → Nat
  | .result _ => 0
  | .test _ ifFalse ifTrue => max ifFalse.depth ifTrue.depth + 1

def labels : Tree E T → List T
  | .result label => [label]
  | .test _ ifFalse ifTrue => ifFalse.labels ++ ifTrue.labels

theorem resultInLabels (answer : E → Bool) (tree : Tree E T) :
    tree.run answer ∈ tree.labels := by
  induction tree with
  | result => simp [run, labels]
  | test query _ _ left right =>
    cases result : answer query <;> simp_all [run, labels]

theorem leafBound (tree : Tree E T) : tree.labels.length ≤ 2 ^ tree.depth := by
  induction tree with
  | result => simp [labels, depth]
  | test _ left right leftBound rightBound =>
    simp only [labels, List.length_append, depth, Nat.two_pow_succ]
    exact Nat.add_le_add
      (Nat.le_trans leftBound (Nat.pow_le_pow_right (by decide) (Nat.le_max_left _ _)))
      (Nat.le_trans rightBound (Nat.pow_le_pow_right (by decide) (Nat.le_max_right _ _)))

/-- Every distinct realized target needs a leaf, even if multiple hypotheses share it. -/
theorem targetCountBound (tree : Tree E T) (predict : H → E → Bool) (target : H → T)
    (admissible : H → Prop) (correct : ∀ h, admissible h → tree.run (predict h) = target h)
    (targets : List T) (distinct : targets.Nodup)
    (realized : ∀ label ∈ targets, ∃ h, admissible h ∧ target h = label) :
    targets.length ≤ 2 ^ tree.depth := by
  have included : targets ⊆ tree.labels := by
    intro label member
    obtain ⟨h, valid, rfl⟩ := realized label member
    rw [← correct h valid]
    exact resultInLabels _ _
  exact Nat.le_trans (distinct.length_le_of_subset included) (leafBound tree)

end Tree

end Searle.Active
