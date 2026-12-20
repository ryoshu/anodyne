import Kant.KroyJointPermissions
import Kant.KroyUnaryModels

namespace Kant.KroyModelSet

abbrev Theory := Formula 0 → Prop

def renameTheory (f : Name → Name) (theory : Theory) : Theory :=
  fun p => ∃ q, theory q ∧ q.rename f = p

private theorem renameTheory_iff (theory : Theory) (f g : Name → Name)
    (rightInverse : ∀ a, f (g a) = a) (leftInverse : ∀ a, g (f a) = a)
    (p : Formula 0) : renameTheory f theory p ↔ theory (p.rename g) := by
  constructor
  · rintro ⟨q, member, rfl⟩
    rwa [q.rename_inverse g f leftInverse]
  · intro member
    exact ⟨p.rename g, member, p.rename_inverse f g rightInverse⟩

namespace ModelSystem

variable {World : Type} (S : ModelSystem World)

/-- Closure in the ambient space of sentence sets, with both membership polarities tested. -/
def InPatternClosure (w : World) (theory : Theory) : Prop :=
  ∀ probes, ∃ v, S.alternative w v ∧ S.AgreesOn v theory probes

theorem alternative_in_patternClosure {w v : World} (access : S.alternative w v) :
    S.InPatternClosure w (S.member v) :=
  fun _ => ⟨v, access, fun _ _ => Iff.rfl⟩

def PatternClosureInvariant : Prop :=
  ∀ w (f : Name → Name), Function.Injective f → Function.Surjective f →
    ∀ T, S.InPatternClosure w (renameTheory f T) ↔ S.InPatternClosure w T

private theorem transport_closure (transport : S.FinitePatternTransport)
    (w : World) (f : Name → Name) (inj : Function.Injective f) (surj : Function.Surjective f)
    (T : Theory) (closed : S.InPatternClosure w T) :
    S.InPatternClosure w (renameTheory f T) := by
  let g : Name → Name := fun a => Classical.choose (surj a)
  have right (a : Name) : f (g a) = a := Classical.choose_spec (surj a)
  have left (a : Name) : g (f a) = a := inj (right (f a))
  intro probes
  obtain ⟨v, access, pullback⟩ := closed (probes.map fun p => p.rename g)
  obtain ⟨u, target, pattern⟩ := transport w v access f inj surj probes
  refine ⟨u, target, fun p hp => ?_⟩
  exact (pattern p hp).trans
    ((renameTheory_iff (S.member v) f g right left p).trans
      ((pullback (p.rename g) (List.mem_map.mpr ⟨p, hp, rfl⟩)).trans
        (renameTheory_iff T f g right left p).symm))

/-- Local transport is precisely membership of each renamed alternative in the closure. -/
theorem finitePatternTransport_iff_renamed_in_closure :
    S.FinitePatternTransport ↔
      ∀ w v, S.alternative w v → ∀ f : Name → Name,
        Function.Injective f → Function.Surjective f →
        S.InPatternClosure w (renameTheory f (S.member v)) :=
  Iff.rfl

theorem finitePatternTransport_iff_closureInvariant :
    S.FinitePatternTransport ↔ S.PatternClosureInvariant := by
  constructor
  · intro transport w f inj surj T
    refine ⟨?_, S.transport_closure transport w f inj surj T⟩
    intro closed
    let g : Name → Name := fun a => Classical.choose (surj a)
    have right (a : Name) : f (g a) = a := Classical.choose_spec (surj a)
    have left (a : Name) : g (f a) = a := inj (right (f a))
    have gInj : Function.Injective g := fun {a b} eq =>
      (right a).symm.trans ((congrArg f eq).trans (right b))
    have gSurj : Function.Surjective g := fun a => ⟨f a, left a⟩
    have roundtrip : renameTheory g (renameTheory f T) = T := by
      funext p
      apply propext
      exact (renameTheory_iff (renameTheory f T) g f left right p).trans
        ((renameTheory_iff T f g right left (p.rename f)).trans
          (by rw [p.rename_inverse g f left]))
    rw [← roundtrip]
    exact S.transport_closure transport w g gInj gSurj (renameTheory f T) closed
  · intro invariant
    apply S.finitePatternTransport_iff_renamed_in_closure.mpr
    intro w v access f inj surj
    exact (invariant w f inj surj _).mpr (S.alternative_in_patternClosure access)

theorem freshPossible_iff_closureInvariant (rules : S.Conditions) (decides : S.AlternativesDecide) :
    S.FreshPossible ↔ S.PatternClosureInvariant := by
  rw [← S.finitePatternTransport_iff_closureInvariant, S.freshPossible_iff_freshJoint_of_deciding rules decides,
    S.freshJoint_iff_jointTransport]
  exact ⟨S.jointTransport_implies_finitePattern_of_deciding rules decides,
    S.finitePatternTransport_implies_joint⟩

theorem I2_iff_closureInvariant_of_patternClosed (closed : S.PatternClosed) :
    S.I2 ↔ S.PatternClosureInvariant :=
  (S.I2_iff_finitePatternTransport closed).trans S.finitePatternTransport_iff_closureInvariant

end ModelSystem
namespace WitnessLimit

/-- At world n, exactly the individual named n satisfies the unary predicate. -/
private def color (chosen a : Name) : Bool := a == chosen

def system : ModelSystem Name := UnaryModels.system color

theorem system_conditions : system.Conditions := UnaryModels.system_conditions color

theorem system_complete : system.AlternativesDecide :=
  fun _ v _ p => UnaryModels.system_decides color v p

private theorem color_swap (a b w x : Name) :
    color (Formula.swapNames a b w) x = color w (Formula.swapNames a b x) := by
  let f := Formula.swapNames a b
  have inv := Formula.swapNames_involutive a b
  change (x == f w) = (f x == w)
  by_cases h : x = f w
  · have other : f x = w := h ▸ inv w
    rw [beq_iff_eq.mpr h, beq_iff_eq.mpr other]
  · have other : f x ≠ w := fun eq => h ((inv x).symm.trans (congrArg f eq))
    rw [beq_eq_false_iff_ne.mpr h, beq_eq_false_iff_ne.mpr other]

theorem system_I2 : system.I2 := by
  apply UnaryModels.symmetry_of_pullbacks color
  intro f injective onto
  let g := fun a => Classical.choose (onto a)
  have right (a : Name) : f (g a) = a := Classical.choose_spec (onto a)
  have left (a : Name) : g (f a) = a := injective (right (f a))
  refine ⟨g, fun a => ⟨f a, left a⟩, fun w a => ?_⟩
  apply Bool.eq_iff_iff.mpr
  simp only [color, beq_iff_eq]
  exact ⟨fun eq => eq ▸ right w, fun eq => (left a).symm.trans (congrArg g eq)⟩

theorem system_fresh : system.FreshPossible := by
  rintro w p a b _ fresh ⟨v, _, hp⟩
  let f := Formula.swapNames a b
  have inv := Formula.swapNames_involutive a b
  refine ⟨f v, trivial, ?_⟩
  rw [← p.rename_swap_eq_replace a b fresh]
  have h := UnaryModels.member_renamed color f inv f inv (color_swap a b) (f v) p
  change system.member (f v) (p.rename f) ↔ system.member (f (f v)) p at h
  apply h.mpr
  have same : f (f v) = v := inv v
  rwa [same]

private theorem member_agrees_above (p : Formula 0) (bound : Nat)
    (bounded : ∀ a, p.mentions a → a < bound) {n m : Name}
    (hn : bound ≤ n) (hm : bound ≤ m) :
    system.member n p ↔ system.member m p := by
  let f := Formula.swapNames n m
  have inv := Formula.swapNames_involutive n m
  have same : p.rename f = p := by
    have agrees : p.rename f = p.rename id := by
      apply p.rename_congr
      intro a ha
      have near := bounded a ha
      have neN := Nat.ne_of_lt (Nat.lt_of_lt_of_le near hn)
      have neM := Nat.ne_of_lt (Nat.lt_of_lt_of_le near hm)
      simp [f, Formula.swapNames, neN, neM]
    simpa only [Formula.rename_id] using agrees
  have atTarget : f n = m := by simp [f, Formula.swapNames]
  have h := UnaryModels.member_renamed color f inv f inv (color_swap n m) n p
  change system.member n (p.rename f) ↔ system.member (f n) p at h
  rwa [same, atTarget] at h

/-- The ambient limit consists of sentences eventually true as the chosen name grows. -/
def limit : Theory := fun p => ∃ cutoff : Nat, ∀ n ≥ cutoff, system.member n p

theorem limit_in_patternClosure (w : Name) : system.InPatternClosure w limit := by
  intro probes
  obtain ⟨cutoff, bounded⟩ := ModelSystem.list_name_bound probes
  refine ⟨cutoff, trivial, fun p hp => ?_⟩
  constructor
  · intro atCutoff
    exact ⟨cutoff, fun n hn =>
      (member_agrees_above p cutoff (bounded p hp) (Nat.le_refl _) hn).mp atCutoff⟩
  · rintro ⟨later, holds⟩
    exact (member_agrees_above p cutoff (bounded p hp) (Nat.le_refl _)
      (Nat.le_max_left cutoff later)).mpr (holds _ (Nat.le_max_right cutoff later))

theorem limit_complete (p : Formula 0) : limit p ∨ limit (.neg p) := by
  obtain ⟨cutoff, bounded⟩ := p.mentions_bound
  cases UnaryModels.system_decides color cutoff p with
  | inl hp =>
    exact Or.inl ⟨cutoff, fun n hn =>
      (member_agrees_above p cutoff bounded (Nat.le_refl _) hn).mp hp⟩
  | inr denied =>
    refine Or.inr ⟨cutoff, fun n hn h => denied ?_⟩
    exact (member_agrees_above p cutoff bounded (Nat.le_refl _) hn).mpr h

theorem limit_consistent (p : Formula 0) : limit p → ¬ limit (.neg p) := by
  rintro ⟨first, holds⟩ ⟨second, denies⟩
  exact denies _ (Nat.le_max_right first second) (holds _ (Nat.le_max_left first second))

def unaryBody : Formula 1 := .atom 1 0 (fun _ => .inr 0)

theorem limit_has_existential : limit (.ex unaryBody) := by
  refine ⟨0, fun n _ => ?_⟩
  change ∃ a : Name, (a == n) = true
  exact ⟨n, by simp⟩

theorem limit_denies_every_instance (a : Name) : limit (.neg (unaryBody.instanceAt a)) := by
  refine ⟨a + 1, fun n hn => ?_⟩
  change ¬ (a == n) = true
  have different := Nat.ne_of_lt (Nat.lt_of_lt_of_le (Nat.lt_succ_self a) hn)
  simp [different]

theorem limit_violates_existential_witness :
    limit (.ex unaryBody) ∧ ¬ ∃ a : Name, limit (unaryBody.instanceAt a) := by
  refine ⟨limit_has_existential, ?_⟩
  rintro ⟨a, cutoff, holds⟩
  obtain ⟨later, denied⟩ := limit_denies_every_instance a
  exact denied _ (Nat.le_max_right cutoff later) (holds _ (Nat.le_max_left cutoff later))

theorem counterexample :
    system.Conditions ∧ system.AlternativesDecide ∧ system.PatternClosureInvariant ∧
      ∃ T : Theory, (∀ w, system.InPatternClosure w T) ∧
        T (.ex unaryBody) ∧ ¬ ∃ a : Name, T (unaryBody.instanceAt a) :=
  ⟨system_conditions, system_complete,
    (system.freshPossible_iff_closureInvariant system_conditions system_complete).mp system_fresh,
    limit, limit_in_patternClosure, limit_violates_existential_witness⟩

end WitnessLimit

end Kant.KroyModelSet
