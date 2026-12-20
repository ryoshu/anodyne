import Searle.Evidence

namespace Searle.Square

inductive Position
  | p0 | p1 | p2 | p3
  deriving DecidableEq, Repr

inductive Location
  | north | east | south | west
  deriving DecidableEq, Repr

def positions : List Position := [.p0, .p1, .p2, .p3]
def locations : List Location := [.north, .east, .south, .west]

def Position.index : Position → Nat
  | .p0 => 0
  | .p1 => 1
  | .p2 => 2
  | .p3 => 3

def Location.index : Location → Nat
  | .north => 0
  | .east => 1
  | .south => 2
  | .west => 3

/-- A reset at the source and an attempted move to the destination. -/
def moveSucceeds (source destination : Nat) : Bool :=
  let distance := max source destination - min source destination
  distance == 1 || distance == 3

def attemptMove {State : Type} (index : State → Nat) (source destination : State) :
    Option State :=
  if moveSucceeds (index source) (index destination) then some destination else none

def internalMove (source destination : Position) : Bool :=
  (attemptMove Position.index source destination).isSome

def worldMove (source destination : Location) : Bool :=
  (attemptMove Location.index source destination).isSome

structure Alignment where
  p0 : Location
  p1 : Location
  p2 : Location
  p3 : Location
  deriving DecidableEq, Repr

def Alignment.referent (h : Alignment) : Position → Location
  | .p0 => h.p0
  | .p1 => h.p1
  | .p2 => h.p2
  | .p3 => h.p3

def relativeMove (h : Alignment) (source destination : Position) : Bool :=
  worldMove (h.referent source) (h.referent destination)

def alignments : List Alignment :=
  locations.flatMap fun a =>
    locations.flatMap fun b =>
      locations.flatMap fun c =>
        locations.map fun d => ⟨a, b, c, d⟩

private theorem locationEnumerated (location : Location) : location ∈ locations := by
  cases location <;> decide

theorem alignmentEnumerated (h : Alignment) : h ∈ alignments := by
  cases h with
  | mk a b c d =>
    exact List.mem_flatMap.mpr ⟨a, locationEnumerated a,
      List.mem_flatMap.mpr ⟨b, locationEnumerated b,
        List.mem_flatMap.mpr ⟨c, locationEnumerated c,
          List.mem_map.mpr ⟨d, locationEnumerated d, rfl⟩⟩⟩⟩

set_option maxRecDepth 2048 in
theorem alignmentsNoDuplicates : alignments.Nodup := by
  decide

def admissible (h : Alignment) : Bool :=
  positions.all fun source =>
    positions.all fun destination =>
      (decide (source = destination) == decide (h.referent source = h.referent destination)) &&
      (internalMove source destination == relativeMove h source destination)

/-- The north sensor detects a marker placed at the location of the requested position.
The historical record stores the independently named location observed at commissioning. -/
inductive Experiment
  | internal (source destination : Position)
  | relativeWorld (source destination : Position)
  | northSensor (position : Position)
  | commissioningRecord (position : Position)

inductive Outcome
  | signal (value : Bool)
  | recorded (location : Location)
  deriving DecidableEq

def predict (h : Alignment) : Experiment → Outcome
  | .internal source destination => .signal (internalMove source destination)
  | .relativeWorld source destination => .signal (relativeMove h source destination)
  | .northSensor position => .signal (decide (h.referent position = .north))
  | .commissioningRecord position => .recorded (h.referent position)

def baseline : Alignment := ⟨.north, .east, .south, .west⟩
def reflection : Alignment := ⟨.north, .west, .south, .east⟩

def internalExperiments : List Experiment :=
  positions.flatMap fun source => positions.map fun destination => .internal source destination

def sensor : Experiment := .northSensor .p0
def adjacentRecord : Experiment := .commissioningRecord .p1
def oppositeRecord : Experiment := .commissioningRecord .p2

def observe (experiments : List Experiment) : List (Experiment × Outcome) :=
  experiments.map fun query => (query, predict baseline query)

def supported (data : List (Experiment × Outcome)) (h : Alignment) : Bool :=
  admissible h && data.all (fun observation =>
    decide (predict h observation.1 = observation.2))

def candidates (data : List (Experiment × Outcome)) : List Alignment :=
  alignments.filter (supported data)

theorem memCandidates (data : List (Experiment × Outcome)) (h : Alignment) :
    h ∈ candidates data ↔ Compatible predict (fun k => admissible k = true) data h := by
  simp [candidates, supported, Compatible, alignmentEnumerated, List.all_eq_true]

theorem sameInternalPrediction (h k : Alignment) (source destination : Position) :
    predict h (.internal source destination) = predict k (.internal source destination) := rfl

def predictInternal (h : Alignment) (query : Position × Position) : Outcome :=
  predict h (.internal query.1 query.2)

theorem sameInternalHistory (h k : Alignment)
    (policy : List ((Position × Position) × Outcome) → Position × Position)
    (steps : Nat) :
    runPolicy predictInternal policy h steps [] = runPolicy predictInternal policy k steps [] :=
  adaptiveHistoriesAgree predictInternal policy h k
    (fun query => sameInternalPrediction h k query.1 query.2) steps []

theorem bothAdmissible : admissible baseline = true ∧ admissible reflection = true := by
  decide

theorem internalDoesNotIdentify :
    ¬ Identifies (Compatible predict (fun h => admissible h = true)
      (observe internalExperiments)) id := by
  apply notIdentifiedOfDisagreement (h := baseline) (k := reflection)
  · exact (memCandidates _ _).mp (by decide)
  · exact (memCandidates _ _).mp (by decide)
  · decide

theorem internalCount : (candidates (observe internalExperiments)).length = 8 := by
  decide

theorem sensorCount : (candidates (observe (internalExperiments ++ [sensor]))).length = 2 := by
  decide

theorem recordCount :
    (candidates (observe (internalExperiments ++ [adjacentRecord]))).length = 2 := by
  decide

theorem oppositeCount :
    (candidates (observe (internalExperiments ++ [sensor, oppositeRecord]))).length = 2 := by
  decide

theorem jointCandidates :
    candidates (observe (internalExperiments ++ [sensor, adjacentRecord])) = [baseline] := by
  decide

theorem jointIdentifies :
    Identifies (Compatible predict (fun h => admissible h = true)
      (observe (internalExperiments ++ [sensor, adjacentRecord]))) id := by
  constructor
  · refine ⟨baseline, (memCandidates _ _).mp ?_⟩
    simp [jointCandidates]
  · intro h k left right
    have leftMember := (memCandidates _ _).mpr left
    have rightMember := (memCandidates _ _).mpr right
    rw [jointCandidates] at leftMember rightMember
    have leftEq : h = baseline := List.mem_singleton.mp leftMember
    have rightEq : k = baseline := List.mem_singleton.mp rightMember
    exact leftEq.trans rightEq.symm

def contradictory : List (Experiment × Outcome) :=
  [(sensor, .signal true), (sensor, .signal false)]

theorem contradictoryCandidates : candidates contradictory = [] := by
  decide

theorem contradictionDoesNotIdentify :
    ¬ Identifies (Compatible predict (fun h => admissible h = true) contradictory) id := by
  rintro ⟨⟨h, compatible⟩, _⟩
  have member := (memCandidates _ _).mpr compatible
  simp [contradictoryCandidates] at member

end Searle.Square
