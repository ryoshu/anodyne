import Searle.Symmetry
import Searle.Examples.Square

namespace Searle.MultipleOrbits

open Symmetry
open Square (Location)

private def parity (g k : Bool) : Bool := g != k

def halfTurns : Group Bool where
  one := false
  mul := parity
  inv := id
  one_mul := by intro g; cases g <;> rfl
  mul_one := by intro g; cases g <;> rfl
  mul_assoc := by intro g k l; cases g <;> cases k <;> cases l <;> rfl
  inv_mul := by intro g; cases g <;> rfl

def rotate (g : Bool) (x : Location) : Location :=
  if g then
    match x with
    | .north => .south
    | .east => .west
    | .south => .north
    | .west => .east
  else x

def world : Action halfTurns Location where
  act := rotate
  one_act := fun _ => rfl
  mul_act := by intro g k x; cases g <;> cases k <;> cases x <;> rfl

/-- The first bit selects which neighboring location the wiring uses.
The second bit records the orientation of the installation. -/
abbrev Installation := Bool × Bool

def installations : Action halfTurns Installation where
  act := fun g h => (h.1, halfTurns.mul g h.2)
  one_act := by
    rintro ⟨wiring, orientation⟩
    change (wiring, halfTurns.mul halfTurns.one orientation) = (wiring, orientation)
    rw [halfTurns.one_mul]
  mul_act := by
    rintro g k ⟨wiring, orientation⟩
    change (wiring, halfTurns.mul (halfTurns.mul g k) orientation) =
      (wiring, halfTurns.mul g (halfTurns.mul k orientation))
    rw [halfTurns.mul_assoc]

inductive Probe
  | named | hidden

def homeLocation (wiring : Bool) : Probe → Location
  | .named => .north
  | .hidden => if wiring then .west else .east

def reference (h : Installation) (probe : Probe) : Location :=
  world.act h.2 (homeLocation h.1 probe)

theorem equivariant (g : Bool) (h : Installation) (probe : Probe) :
    reference (installations.act g h) probe = world.act g (reference h probe) :=
  world.mul_act g h.2 (homeLocation h.1 probe)

def named (probe : Probe) : Prop := probe = .named

def baseline : Installation := (false, false)
def other : Installation := (true, false)

theorem anchorMatches_iff (h : Installation) :
    MatchesAnchors reference named baseline h ↔ h.2 = false := by
  constructor
  · intro agrees
    have reading := agrees .named rfl
    simpa [reference, homeLocation, world, rotate, baseline] using reading
  · intro north probe isNamed
    change probe = .named at isNamed
    subst probe
    simp [reference, homeLocation, north, baseline]

theorem exactlyTwoCompatible (h : Installation) :
    MatchesAnchors reference named baseline h ↔ h = baseline ∨ h = other := by
  rw [anchorMatches_iff]
  rcases h with ⟨wiring, orientation⟩
  cases wiring <;> cases orientation <;> decide

theorem actionIsFree (h : Installation) :
    Function.Injective (fun g => installations.act g h) := by
  rintro g k same
  rcases h with ⟨wiring, orientation⟩
  cases g <;> cases k <;> cases orientation <;>
    simp_all [installations, halfTurns, parity]

theorem residualTrivial (g : Bool)
    (fixes : PointwiseStabilizer world (AnchoredReferent reference named baseline) g) :
    g = halfTurns.one := by
  have fixesNorth := fixes .north ⟨.named, rfl, rfl⟩
  cases g <;> simp_all [world, rotate, halfTurns]

theorem sameOrbit_iff_sameWiring (h k : Installation) :
    installations.SameOrbit h k ↔ h.1 = k.1 := by
  constructor
  · rintro ⟨_, same⟩
    have sameWiring := congrArg Prod.fst same
    exact sameWiring
  · rcases h with ⟨wiring, orientation⟩
    rcases k with ⟨otherWiring, destination⟩
    intro same
    change wiring = otherWiring at same
    subst otherWiring
    refine ⟨parity orientation destination, ?_⟩
    cases orientation <;> cases destination <;> rfl

theorem differentOrbits : ¬ installations.SameOrbit baseline other := by
  intro same
  have sameWiring := (sameOrbit_iff_sameWiring baseline other).mp same
  contradiction

theorem distinctReferences : reference baseline ≠ reference other := by
  intro same
  have sameHidden := congrFun same Probe.hidden
  change Location.east = Location.west at sameHidden
  contradiction

theorem anchorDoesNotIdentify :
    ¬ Identifies (MatchesAnchors reference named baseline) reference :=
  notIdentifiedOfDisagreement ((anchorMatches_iff baseline).mpr rfl)
    ((anchorMatches_iff other).mpr rfl) distinctReferences

end Searle.MultipleOrbits
