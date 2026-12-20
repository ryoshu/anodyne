import Searle.Active

namespace Searle.ActiveExample

open Active

inductive Location
  | westNear | westFar | eastNear | eastFar
  deriving DecidableEq

inductive Query
  | eastWing | westFarDetector | eastFarDetector
  deriving DecidableEq

def sites : List Location := [.westNear, .westFar, .eastNear, .eastFar]
def queries : List Query := [.eastWing, .westFarDetector, .eastFarDetector]

/-- One detector covers the east wing; each far detector covers only its own bay. -/
def predict (site : Location) : Query → Bool
  | .eastWing => decide (site = .eastNear ∨ site = .eastFar)
  | .westFarDetector => decide (site = .westFar)
  | .eastFarDetector => decide (site = .eastFar)

def adaptive : Tree Query Location :=
  .test .eastWing
    (.test .westFarDetector (.result .westNear) (.result .westFar))
    (.test .eastFarDetector (.result .eastNear) (.result .eastFar))

theorem adaptiveCorrect (site : Location) : adaptive.run (predict site) = site := by
  cases site <;> rfl

theorem adaptiveMinimum (tree : Tree Query Location)
    (correct : ∀ site, tree.run (predict site) = site) : 2 ≤ tree.depth := by
  have count : 4 ≤ 2 ^ tree.depth :=
    tree.targetCountBound predict id (fun _ => True) (fun site _ => correct site)
      sites (by decide) (fun site _ => ⟨site, trivial, rfl⟩)
  cases treeDepth : tree.depth with
  | zero => simp [treeDepth] at count
  | succ depth =>
    cases depth with
    | zero => simp [treeDepth] at count
    | succ depth => omega

/-- For each detector, this pair agrees at every other detector. -/
def necessaryPair : Query → Location × Location
  | .eastWing => (.westNear, .eastNear)
  | .westFarDetector => (.westNear, .westFar)
  | .eastFarDetector => (.eastNear, .eastFar)

theorem fixedMinimum (suite : List Query)
    (separates : TargetSeparating predict (fun _ => True) (· ∈ suite) id) :
    3 ≤ suite.length := by
  have included : queries ⊆ suite := by
    intro query _
    obtain ⟨used, permitted, distinguishes⟩ :=
      separates (necessaryPair query).1 (necessaryPair query).2 trivial trivial
        (by cases query <;> decide)
    have sameQuery : used = query := by
      cases query <;> cases used <;> simp_all [necessaryPair, predict]
    rwa [sameQuery] at permitted
  exact List.Nodup.length_le_of_subset (show queries.Nodup by decide) included

theorem fullSuiteSeparates :
    TargetSeparating predict (fun _ => True) (· ∈ queries) id := by
  intro left right _ _ different
  cases left <;> cases right <;>
    first | contradiction
          | exact ⟨.eastWing, by decide, by decide⟩
          | exact ⟨.westFarDetector, by decide, by decide⟩
          | exact ⟨.eastFarDetector, by decide, by decide⟩

/-- Exhaustive ordered fixed scripts of the requested length, including repeats. -/
def scripts : Nat → List (List Query)
  | 0 => [[]]
  | depth + 1 => queries.flatMap fun query => (scripts depth).map (query :: ·)

def fixedSearch (depth : Nat) : Bool :=
  (scripts depth).any fun suite => decide ((sites.map fun site => suite.map (predict site)).Nodup)

/-- Enumerate every possible next query on each branch of the compatible sites. -/
def adaptiveSearch : Nat → List Location → Bool
  | 0, consistent => consistent.length ≤ 1
  | depth + 1, consistent =>
    queries.any fun query =>
      adaptiveSearch depth (consistent.filter fun site => !(predict site query)) &&
      adaptiveSearch depth (consistent.filter fun site => predict site query)

theorem enumerationResults :
    [0, 1, 2, 3].map fixedSearch = [false, false, false, true] ∧
    [0, 1, 2].map (fun depth => adaptiveSearch depth sites) = [false, false, true] := by
  decide

end Searle.ActiveExample
