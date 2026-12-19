import Searle.Arguments

namespace Searle.Arguments.Computation

/-- The syntax/content objection needs exclusion at the level of the claimed content. -/
theorem lacksUnderstandingOfMissingContent {Bearer : Type}
    (formal intrinsicContent understands : Bearer → Prop) (system : Bearer)
    (followsRules : formal system)
    (excludesContent : formal system → ¬ intrinsicContent system)
    (requiresContent : understands system → intrinsicContent system) :
    ¬ understands system :=
  fun understanding => excludesContent followsRules (requiresContent understanding)

theorem withoutExclusionTheOtherPremisesAllowUnderstanding :
    ∃ formal content understands : Unit → Prop,
      formal () ∧ (understands () → content ()) ∧ understands () :=
  ⟨fun _ => True, fun _ => True, fun _ => True, trivial, id, trivial⟩

theorem withoutContentRequirementTheOtherPremisesAllowUnderstanding :
    ∃ formal content understands : Unit → Prop,
      formal () ∧ (formal () → ¬ content ()) ∧ understands () :=
  ⟨fun _ => True, fun _ => False, fun _ => True, trivial, fun _ => id, trivial⟩

theorem everyProgramFailsGivenCoverage {Program Realization : Type}
    (implements : Realization → Program → Prop) (understands : Realization → Prop)
    (coverage : ∀ program, ∃ realization, implements realization program ∧ ¬ understands realization) :
    ∀ program, ¬ Sufficient implements understands program := by
  intro program
  obtain ⟨realization, runsProgram, fails⟩ := coverage program
  exact failedRealizationRefutesSufficiency runsProgram fails

/-- A position on causal implementation: a state coding must cover the formal
states and track every counterfactual transition under the same inputs. -/
def Tracks {Physical Formal Input : Type} (physical : Physical → Input → Physical)
    (formal : Formal → Input → Formal) (code : Physical → Formal) : Prop :=
  Function.Surjective code ∧ ∀ state input, code (physical state input) = formal (code state) input

def physicalStep (state : Bool × Bool) (command : Bool) : Bool × Bool :=
  (state.1 != command, !state.2)

def formalStep (state command : Bool) : Bool := state != command

theorem fineGrainedRealization : Tracks physicalStep formalStep Prod.fst := by
  exact ⟨fun state => ⟨(state, false), rfl⟩, fun _ _ => rfl⟩

theorem fineGrainedDistinction :
    (false, false) ≠ (false, true) ∧
      (false, false).1 = (false, true).1 ∧
      physicalStep (false, false) true ≠ physicalStep (false, true) true := by
  decide

def frozenStep (state : Bool × Bool) (_ : Bool) : Bool × Bool := state

theorem sameActualRunNoImplementation :
    (∀ state, (physicalStep state false).1 = (frozenStep state false).1) ∧
    ¬ ∃ code, Tracks frozenStep formalStep code := by
  constructor
  · rintro ⟨state, detail⟩
    cases state <;> rfl
  · rintro ⟨code, _, commutes⟩
    have impossible := commutes (false, false) true
    change code (false, false) = (code (false, false) != true) at impossible
    cases bit : code (false, false) <;> simp [bit] at impossible

end Searle.Arguments.Computation
