import Searle.Examples.Square

namespace Searle.EvidenceComparison

open Square

def relativeExperiments : List Experiment :=
  positions.flatMap fun source => positions.map fun destination => .relativeWorld source destination

def possibleReferents (remaining : List Alignment) (position : Position) : List Location :=
  locations.filter fun location => remaining.any fun h => decide (h.referent position = location)

theorem memPossibleReferents (data : List (Experiment × Outcome))
    (position : Position) (location : Location) :
    location ∈ possibleReferents (candidates data) position ↔
      ∃ h, Compatible predict (fun k => admissible k = true) data h ∧
        h.referent position = location := by
  have locationListed : location ∈ locations := by cases location <;> decide
  simp [possibleReferents, locationListed, List.any_eq_true, memCandidates]

theorem identifiesIfOneReferent (data : List (Experiment × Outcome))
    (position : Position) (location : Location)
    (only : possibleReferents (candidates data) position = [location]) :
    Identifies (Compatible predict (fun k => admissible k = true) data)
      (fun h => h.referent position) := by
  have known : location ∈ possibleReferents (candidates data) position := by simp [only]
  obtain ⟨realized, compatible, _⟩ := (memPossibleReferents data position location).mp known
  have agrees (h : Alignment) (valid : Compatible predict (fun k => admissible k = true) data h) :
      h.referent position = location := by
    have listed := (memPossibleReferents data position (h.referent position)).mpr ⟨h, valid, rfl⟩
    rw [only] at listed
    exact List.mem_singleton.mp listed
  exact ⟨⟨realized, compatible⟩, fun h k validH validK => (agrees h validH).trans (agrees k validK).symm⟩

def evidenceRegimes : List (String × List Experiment) :=
  [ ("Internal probes", internalExperiments)
  , ("Relative world moves", relativeExperiments)
  , ("North sensor at p0", [sensor])
  , ("East record at p1", [adjacentRecord])
  , ("South record at p2", [oppositeRecord])
  , ("North sensor + east record", [sensor, adjacentRecord])
  , ("North sensor + south record", [sensor, oppositeRecord])
  , ("East and south records", [adjacentRecord, oppositeRecord]) ]

abbrev Profile := Nat × List (List Location)

def profile (queries : List Experiment) : Profile :=
  let remaining := candidates (observe queries)
  (remaining.length, positions.map (possibleReferents remaining))

def results : List (String × Profile) :=
  evidenceRegimes.map fun (label, queries) => (label, profile queries)

private def allLocations : List Location := [.north, .east, .south, .west]
private def adjacentPossibilities : List Location := [.east, .west]
private def oppositePossibilities : List Location := [.north, .south]
private def baselineReferents : List (List Location) := [[.north], [.east], [.south], [.west]]

theorem exactProfiles :
    results.map Prod.snd =
      [(8, [allLocations, allLocations, allLocations, allLocations]),
       (8, [allLocations, allLocations, allLocations, allLocations]),
       (2, [[.north], adjacentPossibilities, [.south], adjacentPossibilities]),
       (2, [oppositePossibilities, [.east], oppositePossibilities, [.west]]),
       (2, [[.north], adjacentPossibilities, [.south], adjacentPossibilities]),
       (1, baselineReferents),
       (2, [[.north], adjacentPossibilities, [.south], adjacentPossibilities]),
       (1, baselineReferents)] := by
  decide

theorem northIdentifiesP0 :
    Identifies (Compatible predict (fun k => admissible k = true) (observe [sensor]))
      (fun h => h.referent .p0) :=
  identifiesIfOneReferent _ _ .north (by decide)

theorem northDoesNotIdentifyP1 :
    ¬ Identifies (Compatible predict (fun k => admissible k = true) (observe [sensor]))
      (fun h => h.referent .p1) :=
  notIdentifiedOfDisagreement (h := baseline) (k := reflection)
    ((memCandidates _ _).mp (by decide)) ((memCandidates _ _).mp (by decide)) (by decide)

theorem eastRecordIdentifiesP1 :
    Identifies (Compatible predict (fun k => admissible k = true) (observe [adjacentRecord]))
      (fun h => h.referent .p1) :=
  identifiesIfOneReferent _ _ .east (by decide)

theorem eastRecordDoesNotIdentifyP0 :
    ¬ Identifies (Compatible predict (fun k => admissible k = true) (observe [adjacentRecord]))
      (fun h => h.referent .p0) := by
  let alternative : Alignment := ⟨.south, .east, .north, .west⟩
  exact notIdentifiedOfDisagreement (h := baseline) (k := alternative)
    ((memCandidates _ _).mp (by decide)) ((memCandidates _ _).mp (by decide)) (by decide)

theorem oppositeRecordIsRedundant :
    candidates (observe [sensor, oppositeRecord]) = candidates (observe [sensor]) := by
  decide

theorem relativeAndInternalHaveSameCandidates :
    candidates (observe relativeExperiments) = candidates (observe internalExperiments) := by
  decide

end Searle.EvidenceComparison
