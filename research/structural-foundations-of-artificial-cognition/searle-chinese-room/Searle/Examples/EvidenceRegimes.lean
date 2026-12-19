import Searle.Examples.Square

namespace Searle.EvidenceRegimes

namespace Toggle

/-- The command bit requests a toggle. The extended device also has an internal override bit. -/
def simpleStep (visible command : Bool) : Bool := visible != command

def extendedStep (state : Bool × Bool) (command : Bool) : Bool × Bool :=
  (simpleStep state.1 (command != state.2), state.2)

def simpleTrace (visible : Bool) : List Bool → List Bool
  | [] => []
  | command :: commands =>
    let next := simpleStep visible command
    next :: simpleTrace next commands

def extendedTrace (state : Bool × Bool) : List Bool → List Bool
  | [] => []
  | command :: commands =>
    let next := extendedStep state command
    next.1 :: extendedTrace next commands

theorem samePublicBehavior (commands : List Bool) (visible : Bool) :
    simpleTrace visible commands = extendedTrace (visible, false) commands := by
  induction commands generalizing visible with
  | nil => rfl
  | cons command commands ih =>
    cases command <;> simp only [simpleTrace, extendedTrace, extendedStep] <;>
      exact congrArg (List.cons _) (ih _)

theorem hiddenClampChangesCausalResponse :
    (extendedStep (false, false) false).1 ≠ (extendedStep (false, true) false).1 := by
  decide

/-- A protocol requesting the hidden clamp leaves the simple mechanism's visible state alone. -/
theorem samePublicBehaviorDifferentClampResponse :
    (∀ commands, simpleTrace false commands = extendedTrace (false, false) commands) ∧
      simpleTrace false [false] ≠ extendedTrace (false, true) [false] :=
  ⟨fun commands => samePublicBehavior commands false, by decide⟩

end Toggle

open Square

/-- The microstate records a diagnostic bit invisible to the position abstraction. -/
def microMove (state : Position × Bool) (destination : Position) :
    Option (Position × Bool) :=
  (attemptMove Position.index state.1 destination).map fun next => (next, !state.2)

theorem internalAbstractionCommutes (state : Position × Bool) (destination : Position) :
    (microMove state destination).map Prod.fst =
      attemptMove Position.index state.1 destination := by
  unfold microMove
  cases attemptMove Position.index state.1 destination <;> rfl

/-- Complete microstate reads expose the diagnostic bit, without consulting external labels. -/
def internalTrace (_ : Alignment) (query : (Position × Bool) × Position) :
    Option (Position × Bool) :=
  microMove query.1 query.2

theorem exactAbstractionStillLeavesReferenceAmbiguous :
    (∀ state destination, (microMove state destination).map Prod.fst =
      attemptMove Position.index state.1 destination) ∧
    (admissible baseline = true ∧ admissible reflection = true) ∧
    (∀ query, internalTrace baseline query = internalTrace reflection query) ∧
    baseline.referent .p1 ≠ reflection.referent .p1 :=
  ⟨internalAbstractionCommutes, bothAdmissible, fun _ => rfl, by decide⟩

def quarterTurn : Alignment := ⟨.east, .south, .west, .north⟩

theorem northSensorRemovesSomeAmbiguity :
    admissible quarterTurn = true ∧ admissible baseline = true ∧ admissible reflection = true ∧
    (∀ source destination, predict baseline (.internal source destination) =
      predict quarterTurn (.internal source destination)) ∧
    predict baseline sensor ≠ predict quarterTurn sensor ∧
    predict baseline sensor = predict reflection sensor ∧
    baseline.referent .p1 ≠ reflection.referent .p1 := by
  exact ⟨by decide, by decide, by decide, fun _ _ => rfl, by decide, rfl, by decide⟩

/-- The world actuator uses the candidate interface; the sensor reports move success only. -/
def relativeProbe (h : Alignment) (query : Position × Position) : Bool :=
  relativeMove h query.1 query.2

theorem relativeWorldProbesAgree (query : Position × Position) :
    relativeProbe baseline query = relativeProbe reflection query := by
  rcases query with ⟨source, destination⟩
  cases source <;> cases destination <;> rfl

theorem adaptiveRelativeWorldProbesAgree
    (policy : List ((Position × Position) × Bool) → Position × Position) (steps : Nat) :
    runPolicy relativeProbe policy baseline steps [] =
      runPolicy relativeProbe policy reflection steps [] :=
  adaptiveHistoriesAgree relativeProbe policy baseline reflection relativeWorldProbesAgree steps []

theorem symmetricInterfaceDoesNotIdentify :
    ¬ Identifies (fun h => admissible h = true ∧
      ∀ query, relativeProbe h query = relativeProbe baseline query)
      (fun h => h.referent .p1) :=
  notIdentifiedOfDisagreement (h := baseline) (k := reflection)
    ⟨bothAdmissible.1, fun _ => rfl⟩
    ⟨bothAdmissible.2, fun query => (relativeWorldProbesAgree query).symm⟩
    (by decide)

def history := observe [adjacentRecord, oppositeRecord]

theorem historicalRecordsAloneIdentify :
    Identifies (Compatible predict (fun h => admissible h = true) history) id := by
  have onlyBaseline : candidates history = [baseline] := by decide
  constructor
  · refine ⟨baseline, (memCandidates _ _).mp ?_⟩
    simp [onlyBaseline]
  · intro h k left right
    have leftMember := (memCandidates _ _).mpr left
    have rightMember := (memCandidates _ _).mpr right
    rw [onlyBaseline] at leftMember rightMember
    exact (List.mem_singleton.mp leftMember).trans (List.mem_singleton.mp rightMember).symm

end Searle.EvidenceRegimes
