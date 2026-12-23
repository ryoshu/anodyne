import Lean

namespace KantAntinomy

/-- Events are indexed backwards from the present. -/
def finiteHistory (length : Nat) (events : Nat → Bool) (index : Nat) : Option Bool :=
  if index < length then some (events index) else none

def infiniteHistory (events : Nat → Bool) (index : Nat) : Option Bool :=
  some (events index)

theorem finite_matches_window (events : Nat → Bool) (length index : Nat)
    (inside : index < length) :
    finiteHistory length events index = infiniteHistory events index := by
  simp [finiteHistory, infiniteHistory, inside]

/-- Every finite collection of backward queries has a strict upper bound. -/
theorem queries_bounded (queries : List Nat) :
    ∃ length, ∀ index ∈ queries, index < length := by
  induction queries with
  | nil => exact ⟨0, by simp⟩
  | cons head tail ih =>
    obtain ⟨length, bound⟩ := ih
    refine ⟨max (head + 1) length, ?_⟩
    intro index member
    simp only [List.mem_cons] at member
    rcases member with equal | inTail
    · subst index
      omega
    · have := bound index inTail
      omega

theorem finite_matches_queries (queries : List Nat) (events : Nat → Bool) :
    ∃ length, ∀ index ∈ queries,
      finiteHistory length events index = infiniteHistory events index := by
  obtain ⟨length, bound⟩ := queries_bounded queries
  exact ⟨length, fun index member =>
    finite_matches_window events length index (bound index member)⟩

/-- A decision based only on a fixed finite set of queries cannot classify
    every finite history and every infinite history correctly. -/
theorem no_finite_query_decider (queries : List Nat)
    (decideFinite : (Nat → Option Bool) → Bool)
    (locality : ∀ a b, (∀ index ∈ queries, a index = b index) →
      decideFinite a = decideFinite b)
    (acceptFinite : ∀ length events, decideFinite (finiteHistory length events) = true)
    (rejectInfinite : ∀ events, decideFinite (infiniteHistory events) = false) :
    False := by
  let events : Nat → Bool := fun _ => false
  obtain ⟨length, matching⟩ := finite_matches_queries queries events
  have same := locality _ _ matching
  rw [acceptFinite, rejectInfinite] at same
  cases same

/-- The boundary itself is observable for every finite history. -/
theorem boundary_distinguishes (length : Nat) (events : Nat → Bool) :
    finiteHistory length events length ≠ infiniteHistory events length := by
  simp [finiteHistory, infiniteHistory]

/-- With a known upper bound on finite lengths, one query suffices. -/
theorem bounded_length_decision (bound length : Nat) (events : Nat → Bool)
    (withinBound : length ≤ bound) :
    finiteHistory length events bound = none ∧
      infiniteHistory events bound ≠ none := by
  have outside : ¬ bound < length := by omega
  simp [finiteHistory, infiniteHistory, outside]

#print axioms no_finite_query_decider
#print axioms bounded_length_decision

end KantAntinomy
