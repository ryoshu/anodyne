import Lean

namespace KantNecessity

def necessarySomething {X W : Type} (existsAt : X → W → Prop) : Prop :=
  ∀ w, ∃ x, existsAt x w

def necessaryIndividual {X W : Type} (existsAt : X → W → Prop) : Prop :=
  ∃ x, ∀ w, existsAt x w

/-- Each world has an individual, but each individual can fail to exist. -/
def boundedIndividual (individual world : Nat) : Prop := world ≤ individual

theorem something_necessary : necessarySomething boundedIndividual :=
  fun world => ⟨world, Nat.le_refl _⟩

theorem no_necessary_individual : ¬ necessaryIndividual boundedIndividual := by
  intro ⟨individual, allWorlds⟩
  have impossible := allWorlds (individual + 1)
  unfold boundedIndividual at impossible
  omega

theorem bounded_worlds_directed :
    ∀ w v, ∃ u, ∀ x, boundedIndividual x u →
      boundedIndividual x w ∧ boundedIndividual x v := by
  intro w v
  refine ⟨max w v, ?_⟩
  intro x hx
  exact ⟨Nat.le_trans (Nat.le_max_left _ _) hx, Nat.le_trans (Nat.le_max_right _ _) hx⟩

/-- Downward directed existence sets and nonempty worlds yield a witness
    for any finite list of worlds, including a specified starting world. -/
theorem finite_common {X W : Type} (e : X → W → Prop)
    (inhabitedWorld : ∀ w, ∃ x, e x w)
    (directed : ∀ w v, ∃ u, ∀ x, e x u → e x w ∧ e x v)
    (worlds : List W) (start : W) :
    ∃ x, e x start ∧ ∀ w ∈ worlds, e x w := by
  induction worlds generalizing start with
  | nil =>
    obtain ⟨x, hx⟩ := inhabitedWorld start
    exact ⟨x, hx, by simp⟩
  | cons head tail ih =>
    obtain ⟨u, hu⟩ := directed start head
    obtain ⟨x, hx, ht⟩ := ih u
    refine ⟨x, (hu x hx).1, ?_⟩
    intro w hw
    rcases List.mem_cons.mp hw with eq | mem
    · subst w
      exact (hu x hx).2
    · exact ht w mem

theorem finite_worlds_common {X W : Type} (e : X → W → Prop)
    (inhabitedWorld : ∀ w, ∃ x, e x w)
    (directed : ∀ w v, ∃ u, ∀ x, e x u → e x w ∧ e x v)
    (start : W) (worlds : List W) (covers : ∀ w, w ∈ worlds) :
    necessaryIndividual e := by
  obtain ⟨x, _, hx⟩ := finite_common e inhabitedWorld directed worlds start
  exact ⟨x, fun w => hx w (covers w)⟩

#print axioms no_necessary_individual
#print axioms finite_worlds_common

end KantNecessity
