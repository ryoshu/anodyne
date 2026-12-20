import Searle.Wiring
import Searle.Examples.MultipleOrbits

namespace Searle.WiringExample

open Wiring

inductive Terminal
  | source | relay | output
  deriving DecidableEq

open Terminal

/-- Commissioning compares neighboring terminals in the installed chain. -/
inductive Logged : Terminal → Terminal → Prop
  | sourceRelay : Logged source relay
  | relayOutput : Logged relay output

def full : Readings Terminal where
  canPulse := (· = source)
  logged := Logged
  eastDetected := fun _ => true
  differentPorts := fun _ _ => true

def liveOnly : Readings Terminal := { full with logged := fun _ _ => False }
def historyOnly : Readings Terminal := { full with canPulse := fun _ => False }

def missingRecord : Readings Terminal :=
  { full with logged := fun a b => a = source ∧ b = relay }

def baseline : Terminal → Bool
  | source => true
  | relay => false
  | output => true

/-- Rewire only the output. The upstream comparator and source pulse still agree. -/
def outputRewired (v : Terminal) : Bool := if v = output then false else baseline v

def reversePorts : Symmetry.Action MultipleOrbits.halfTurns (Terminal → Bool) where
  act := fun reverse h v => if reverse then !(h v) else h v
  one_act := fun _ => rfl
  mul_act := by
    intro g k h
    cases g <;> cases k <;> try rfl
    funext v
    exact (Bool.not_not (h v)).symm

theorem differentOrbits : ¬ reversePorts.SameOrbit baseline outputRewired := by
  rintro ⟨reverse, same⟩
  cases reverse
  · have atOutput := congrFun same output
    change true = false at atOutput
    contradiction
  · have atSource := congrFun same source
    change false = true at atSource
    contradiction

theorem baselineFitsFull : full.Compatible baseline := by
  constructor
  · intro v pulse
    change v = source at pulse
    subst v
    rfl
  · intro a b record
    change Logged a b at record
    cases record <;> rfl

theorem fullIdentifiesEast :
    Identifies full.Compatible (fun h => h output) ∧
      ∀ h, full.Compatible h → h output = true := by
  have sourceReached : full.Reachable source := .pulse rfl
  have relayReached : full.Reachable relay := .comparison sourceReached (.inl .sourceRelay)
  have outputReached : full.Reachable output := .comparison relayReached (.inl .relayOutput)
  exact ⟨(identifiesPort_iff full output).mpr ⟨⟨baseline, baselineFitsFull⟩, outputReached⟩,
    fun _ fits => agreeOnReachable fits baselineFitsFull outputReached⟩

theorem baselineFitsMissing : missingRecord.Compatible baseline := by
  refine ⟨baselineFitsFull.1, ?_⟩
  rintro a b ⟨rfl, rfl⟩
  rfl

theorem rewiredFitsMissing : missingRecord.Compatible outputRewired := by
  constructor
  · intro v pulse
    change v = source at pulse
    subst v
    rfl
  · rintro a b ⟨rfl, rfl⟩
    rfl

theorem rewiredBreaksFull : ¬ full.Compatible outputRewired := by
  intro compatible
  have record := compatible.2 relay output Logged.relayOutput
  change false = true at record
  contradiction

theorem missingRecordDoesNotIdentify :
    ¬ Identifies missingRecord.Compatible (fun h => h output) :=
  notIdentifiedOfDisagreement baselineFitsMissing rewiredFitsMissing (by decide)

theorem liveAloneDoesNotIdentify : ¬ Identifies liveOnly.Compatible (fun h => h output) :=
  notIdentifiedOfDisagreement
    ⟨baselineFitsMissing.1, fun _ _ impossible => False.elim impossible⟩
    ⟨rewiredFitsMissing.1, fun _ _ impossible => False.elim impossible⟩
    (by decide)

theorem historyAloneDoesNotIdentify :
    ¬ Identifies historyOnly.Compatible (fun h => h output) := by
  have baselineFits : historyOnly.Compatible baseline :=
    ⟨fun _ impossible => False.elim impossible, baselineFitsFull.2⟩
  have reversedFits : historyOnly.Compatible (reversePorts.act true baseline) := by
    constructor
    · exact fun _ impossible => False.elim impossible
    · intro a b record
      change Logged a b at record
      cases record <;> rfl
  exact notIdentifiedOfDisagreement baselineFits reversedFits (by decide)

end Searle.WiringExample
