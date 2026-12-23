import Lean

namespace KantTransfer

abbrev World := Bool × Bool × Bool × Bool

def worlds : List World :=
  ([false, true] : List Bool).flatMap fun a =>
    [false, true].flatMap fun b =>
      [false, true].flatMap fun c =>
        [false, true].map fun d => (a, b, c, d)

theorem universe_complete (world : World) : world ∈ worlds := by
  rcases world with ⟨a, b, c, d⟩
  cases a <;> cases b <;> cases c <;> cases d <;> decide

def admissible (premise : World → Bool) : List World :=
  worlds.filter premise

def countermodels (premise target : World → Bool) : List World :=
  worlds.filter fun world => premise world && !target world

theorem countermodel_iff (premise target : World → Bool) (world : World) :
    world ∈ countermodels premise target ↔ premise world = true ∧ target world = false := by
  simp [countermodels, universe_complete, Bool.and_eq_true]

theorem inconsistent_iff (premise : World → Bool) :
    admissible premise = [] ↔ ∀ world, premise world = false := by
  constructor
  · intro empty world
    cases h : premise world
    · rfl
    · have mem : world ∈ admissible premise := by simp [admissible, universe_complete, h]
      simp [empty] at mem
  · intro impossible
    simp [admissible, impossible]

theorem preserved_iff (premise target : World → Bool) :
    countermodels premise target = [] ↔ ∀ world, premise world = true → target world = true := by
  constructor
  · intro empty world hp
    cases ht : target world
    · have mem := (countermodel_iff premise target world).mpr ⟨hp, ht⟩
      simp [empty] at mem
    · rfl
  · intro implication
    cases hs : countermodels premise target with
    | nil => rfl
    | cons w rest =>
      have hw : w ∈ countermodels premise target := by simp [hs]
      obtain ⟨hp, ht⟩ := (countermodel_iff premise target w).mp hw
      rw [implication w hp] at ht
      contradiction

#print axioms universe_complete
#print axioms countermodel_iff
#print axioms inconsistent_iff
#print axioms preserved_iff

end KantTransfer
