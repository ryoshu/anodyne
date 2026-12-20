import Searle.Examples.EvidenceRegimes

namespace Searle.Arguments.Grounding

open Square EvidenceRegimes

/-- The actuator can change the detector reading at the fixed north port. -/
def Coupled (h : Alignment) : Prop :=
  ∃ source destination, predict h (.northSensor source) ≠ predict h (.northSensor destination)

theorem couplingWithoutIdentification :
    Coupled baseline ∧ Coupled reflection ∧
    ¬ Identifies (fun h => admissible h = true ∧
      predict h sensor = predict baseline sensor ∧
      ∀ query, relativeProbe h query = relativeProbe baseline query) (fun h => h.referent .p1) := by
  refine ⟨⟨.p0, .p1, by decide⟩, ⟨.p0, .p1, by decide⟩, ?_⟩
  exact notIdentifiedOfDisagreement (h := baseline) (k := reflection)
    ⟨bothAdmissible.1, rfl, fun _ => rfl⟩
    ⟨bothAdmissible.2, rfl, fun query => (relativeWorldProbesAgree query).symm⟩
    (by decide)

/-- A small model of discrimination from perception, with a nuisance feature. -/
def category (stimulus : Bool × Bool) : Bool := stimulus.1

theorem detectorDiscrimination :
    (∀ signal, category (signal, false) = category (signal, true)) ∧
      (∀ detail, category (false, detail) ≠ category (true, detail)) :=
  ⟨fun _ => rfl, fun _ => Bool.noConfusion⟩

/-- An internal relation can constrain an interpretation without specifying its reference. -/
def PreservesRelation {A B : Type} (source : A → A → Bool) (destination : B → B → Bool)
    (interpretation : A → B) : Prop :=
  ∀ a b, source a b = destination (interpretation a) (interpretation b)

inductive RelationChain {A : Type} (role : A → A → Bool) : A → A → Prop
  | step {a b} : role a b = true → RelationChain role a b
  | extend {a b c} : RelationChain role a b → role b c = true → RelationChain role a c

theorem preservesRelationChains {A B : Type} {source : A → A → Bool}
    {destination : B → B → Bool} {interpretation : A → B}
    (preserves : PreservesRelation source destination interpretation) {a b : A}
    (chain : RelationChain source a b) : RelationChain destination (interpretation a) (interpretation b) := by
  induction chain with
  | step edge => exact .step ((preserves _ _).symm.trans edge)
  | extend _ edge earlier => exact .extend earlier ((preserves _ _).symm.trans edge)

theorem relationalRoleWithoutUniqueReference :
    PreservesRelation internalMove worldMove baseline.referent ∧
      PreservesRelation internalMove worldMove reflection.referent ∧
      baseline.referent .p1 ≠ reflection.referent .p1 := by
  exact ⟨fun a b => by cases a <;> cases b <;> rfl,
    fun a b => by cases a <;> cases b <;> rfl,
    by decide⟩

/-- Operational facts can be held fixed while an unconstrained mental predicate varies. -/
theorem operationalFactsUnderdetermineIntentionality {Bearer : Type}
    (operational : Bearer → Prop) (system : Bearer) (observed : operational system) :
    ∃ hasIntent lacksIntent : Bearer → Prop,
      (operational system ∧ hasIntent system) ∧
      (operational system ∧ ¬ lacksIntent system) :=
  ⟨fun _ => True, fun _ => False, ⟨observed, True.intro⟩, ⟨observed, id⟩⟩

end Searle.Arguments.Grounding
