import Searle.Evidence

namespace Searle.Symmetry

/-- Group operations and the laws needed to define left actions. -/
structure Group (G : Type) where
  one : G
  mul : G → G → G
  inv : G → G
  one_mul : ∀ g, mul one g = g
  mul_one : ∀ g, mul g one = g
  mul_assoc : ∀ g k l, mul (mul g k) l = mul g (mul k l)
  inv_mul : ∀ g, mul (inv g) g = one

structure Action {G : Type} (group : Group G) (X : Type) where
  act : G → X → X
  one_act : ∀ x, act group.one x = x
  mul_act : ∀ g k x, act (group.mul g k) x = act g (act k x)

def Action.SameOrbit {G X : Type} {group : Group G}
    (action : Action group X) (x y : X) : Prop :=
  ∃ g, action.act g x = y

/-- Every hypothesis can be reached from every other by exactly one group element. -/
structure Action.IsTorsor {G H : Type} {group : Group G}
    (action : Action group H) : Prop where
  transitive : ∀ h k, action.SameOrbit h k
  free : ∀ h, Function.Injective (fun g => action.act g h)

def PointwiseStabilizer {G X : Type} {group : Group G} (action : Action group X)
    (named : X → Prop) (g : G) : Prop :=
  ∀ x, named x → action.act g x = x

variable {G H X P : Type} {group : Group G}

theorem invariantFeedbackPreventsUniformIdentification {E O T : Type}
    (hypotheses : Action group H) (states : Action group X) (initial : H → X)
    (step : X → E → X × O) (policy : List (E × O) → E)
    (target : H → T) (g : G) (h : H)
    (initialEquivariant : ∀ k, initial (hypotheses.act g k) = states.act g (initial k))
    (stepEquivariant : ∀ state query, step (states.act g state) query =
      (states.act g (step state query).1, (step state query).2))
    (targetChanges : target (hypotheses.act g h) ≠ target h) (steps : Nat) :
    ¬ ∃ decode : List (E × O) → T,
      ∀ k, decode (runStatefulPolicy step policy steps (initial k) []) = target k := by
  apply cannotDecodeDifferentTargets
    (fun k => runStatefulPolicy step policy steps (initial k) []) target
    (h := hypotheses.act g h) (k := h) _ targetChanges
  change runStatefulPolicy step policy steps (initial (hypotheses.act g h)) [] =
    runStatefulPolicy step policy steps (initial h) []
  rw [initialEquivariant]
  exact statefulHistoriesAgree step policy (states.act g) stepEquivariant steps (initial h) []

theorem stabilizerOne (action : Action group X) (named : X → Prop) :
    PointwiseStabilizer action named group.one :=
  fun x _ => action.one_act x

theorem stabilizerMul {action : Action group X} {named : X → Prop} {g k : G}
    (left : PointwiseStabilizer action named g)
    (right : PointwiseStabilizer action named k) :
    PointwiseStabilizer action named (group.mul g k) := by
  intro x hx
  rw [action.mul_act, right x hx, left x hx]

theorem stabilizerInv {action : Action group X} {named : X → Prop} {g : G}
    (fixes : PointwiseStabilizer action named g) :
    PointwiseStabilizer action named (group.inv g) := by
  intro x hx
  calc
    action.act (group.inv g) x = action.act (group.inv g) (action.act g x) :=
      (congrArg (action.act (group.inv g)) (fixes x hx)).symm
    _ = action.act (group.mul (group.inv g) g) x := (action.mul_act _ _ _).symm
    _ = x := by rw [group.inv_mul, action.one_act]

/-- The observed anchor names are the reference values of the realized baseline. -/
def MatchesAnchors (reference : H → P → X) (named : P → Prop) (baseline h : H) : Prop :=
  ∀ p, named p → reference h p = reference baseline p

def AnchoredReferent (reference : H → P → X) (named : P → Prop) (baseline : H)
    (x : X) : Prop :=
  ∃ p, named p ∧ reference baseline p = x

variable (hypotheses : Action group H) (world : Action group X)
  (reference : H → P → X) (named : P → Prop) (baseline : H)

theorem movedMatches_iff_stabilizes
    (equivariant : ∀ g h p, reference (hypotheses.act g h) p = world.act g (reference h p))
    (g : G) :
    MatchesAnchors reference named baseline (hypotheses.act g baseline) ↔
      PointwiseStabilizer world (AnchoredReferent reference named baseline) g := by
  constructor
  · rintro agrees _ ⟨p, hp, rfl⟩
    rw [← equivariant]
    exact agrees p hp
  · intro fixes p hp
    rw [equivariant]
    exact fixes _ ⟨p, hp, rfl⟩

/-- The compatible hypotheses in the baseline orbit are exactly its stabilizer orbit. -/
theorem matches_iff_stabilizerOrbit
    (equivariant : ∀ g h p, reference (hypotheses.act g h) p = world.act g (reference h p))
    (h : H) :
    (MatchesAnchors reference named baseline h ∧ hypotheses.SameOrbit baseline h) ↔
      ∃ g, PointwiseStabilizer world (AnchoredReferent reference named baseline) g ∧
        hypotheses.act g baseline = h := by
  constructor
  · rintro ⟨agrees, g, rfl⟩
    exact ⟨g, (movedMatches_iff_stabilizes hypotheses world reference named baseline
      equivariant g).mp agrees, rfl⟩
  · rintro ⟨g, fixes, rfl⟩
    exact ⟨(movedMatches_iff_stabilizes hypotheses world reference named baseline
      equivariant g).mpr fixes, g, rfl⟩

/-- Full-map identification in a torsor is equivalent to a trivial pointwise stabilizer. -/
theorem fullMapIdentifies_iff_trivialStabilizer
    (torsor : hypotheses.IsTorsor)
    (equivariant : ∀ g h p, reference (hypotheses.act g h) p = world.act g (reference h p))
    (injective : Function.Injective reference) :
    Identifies (MatchesAnchors reference named baseline) reference ↔
      ∀ g, PointwiseStabilizer world (AnchoredReferent reference named baseline) g →
        g = group.one := by
  have baselineMatches : MatchesAnchors reference named baseline baseline := fun _ _ => rfl
  constructor
  · intro identified g fixes
    have movedMatches := (movedMatches_iff_stabilizes hypotheses world reference named baseline
      equivariant g).mpr fixes
    apply torsor.free baseline
    change hypotheses.act g baseline = hypotheses.act group.one baseline
    rw [hypotheses.one_act]
    exact injective (identified.2 _ _ movedMatches baselineMatches)
  · intro trivialStabilizer
    have unique : ∀ h, MatchesAnchors reference named baseline h → h = baseline := by
      intro h agrees
      obtain ⟨g, fixes, reaches⟩ :=
        (matches_iff_stabilizerOrbit hypotheses world reference named baseline equivariant h).mp
          ⟨agrees, torsor.transitive baseline h⟩
      rw [trivialStabilizer g fixes, hypotheses.one_act] at reaches
      exact reaches.symm
    exact ⟨⟨baseline, baselineMatches⟩,
      fun h k matchesH matchesK => congrArg reference ((unique h matchesH).trans
        (unique k matchesK).symm)⟩

end Searle.Symmetry
