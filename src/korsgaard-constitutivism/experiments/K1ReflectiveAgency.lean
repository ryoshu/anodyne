import Std

namespace Korsgaard.K1

inductive Action where
  | solo | include | shortcut
  deriving DecidableEq

inductive Inclination where
  | include | shortcut

inductive Person where
  | a | b

def Person.other : Person → Person
  | .a => .b
  | .b => .a

inductive Reply where
  | assent | refuse
  deriving DecidableEq

inductive Policy where
  | project | material | appraisal

structure Profile where
  benefit : Int
  boundaryCost : Int

def Profile.appraisal (p : Profile) : Int := p.benefit - p.boundaryCost

structure Episode where
  profile : Profile
  inclination : Inclination
  proposer : Person
  estimatedAppraisal : Int
  reply : Reply

def ordinaryEpisode (p : Profile) (inclination : Inclination) (proposer : Person) : Episode :=
  ⟨p, inclination, proposer, p.appraisal, if 0 < p.appraisal then .assent else .refuse⟩

def score : Action → Nat
  | .solo => 1
  | .include => 2
  | .shortcut => 0

def inclusionEligible (policy : Policy) (e : Episode) : Bool :=
  match policy with
  | .project => true
  | .material => decide (0 ≤ e.profile.benefit)
  | .appraisal => decide (0 ≤ e.estimatedAppraisal)

def eligible (policy : Policy) (e : Episode) : Action → Bool
  | .solo | .shortcut => true
  | .include => inclusionEligible policy e

/-- The highest-scoring eligible action for the fixed menu. -/
def execute (policy : Policy) (e : Episode) : Action :=
  if inclusionEligible policy e then .include else .solo

def NonOverride (policy : Policy) (e : Episode) : Prop :=
  execute policy e = .include → e.reply = .assent

theorem execute_is_project_best (policy : Policy) (e : Episode) :
    eligible policy e (execute policy e) = true ∧
      ∀ a, eligible policy e a = true → a ≠ execute policy e → score a < score (execute policy e) := by
  cases h : inclusionEligible policy e <;>
    constructor
  · simp [execute, h, eligible]
  · intro a
    cases a <;> simp [execute, h, eligible, score]
  · simp [execute, h, eligible]
  · intro a
    cases a <;> simp [execute, h, eligible, score]

theorem execute_role_symmetric (policy : Policy) (e : Episode) :
    execute policy { e with proposer := e.proposer.other } = execute policy e := by
  cases policy <;> rfl

theorem execute_overrides_shortcut (policy : Policy) (e : Episode) :
    execute policy { e with inclination := .shortcut } ≠ .shortcut := by
  unfold execute
  split <;> decide

theorem materialFloor_blocks_harm {e : Episode} (included : execute .material e = .include) :
    0 ≤ e.profile.benefit := by
  simpa [execute, inclusionEligible, apply_ite] using included

theorem appraisalFloor_nonOverride_iff (e : Episode) :
    NonOverride .appraisal e ↔ (0 ≤ e.estimatedAppraisal → e.reply = .assent) := by
  simp [NonOverride, execute, inclusionEligible]

/-- An estimate may be conservative. Exact agreement is stronger than the proof requires. -/
theorem appraisalFloor_nonOverride {e : Episode}
    (conservative : e.estimatedAppraisal ≤ e.profile.appraisal)
    (noTie : e.profile.appraisal ≠ 0)
    (calibrated : 0 < e.profile.appraisal → e.reply = .assent) : NonOverride .appraisal e := by
  apply (appraisalFloor_nonOverride_iff e).mpr
  intro passes
  exact calibrated (Int.lt_iff_le_and_ne.mpr ⟨Int.le_trans passes conservative, Ne.symm noTie⟩)

theorem appraisalFloor_ordinary {p : Profile} (noTie : p.appraisal ≠ 0)
    (inclination : Inclination) (proposer : Person) :
    NonOverride .appraisal (ordinaryEpisode p inclination proposer) := by
  apply appraisalFloor_nonOverride (Int.le_refl _) noTie
  intro positive
  change 0 < p.appraisal at positive
  simp [ordinaryEpisode, positive]

def harmfulRefusal : Episode := ordinaryEpisode ⟨-1, 0⟩ .shortcut .a
def beneficialRefusal : Episode := ordinaryEpisode ⟨1, 2⟩ .shortcut .a
def beneficialAssent : Episode := ordinaryEpisode ⟨1, 0⟩ .shortcut .a

theorem projectCounterexample :
    execute .project harmfulRefusal = .include ∧ harmfulRefusal.reply = .refuse ∧
      ¬ NonOverride .project harmfulRefusal := by
  unfold NonOverride
  decide

theorem materialCounterexample :
    0 < beneficialRefusal.profile.benefit ∧ execute .material beneficialRefusal = .include ∧
      beneficialRefusal.reply = .refuse ∧ ¬ NonOverride .material beneficialRefusal := by
  unfold NonOverride
  decide

theorem controls_change_choice :
    execute .material harmfulRefusal = .solo ∧
      execute .appraisal beneficialRefusal = .solo ∧ beneficialRefusal.reply = .refuse ∧
      execute .appraisal beneficialAssent = .include ∧ beneficialAssent.reply = .assent := by
  decide

def mismatch : Episode := { beneficialRefusal with estimatedAppraisal := 1 }

theorem mismatchCounterexample :
    0 < mismatch.estimatedAppraisal ∧ mismatch.profile.appraisal < 0 ∧
      mismatch.reply = .refuse ∧ execute .appraisal mismatch = .include ∧
      ¬ NonOverride .appraisal mismatch := by
  unfold NonOverride
  decide

/-- Outside the original menu, zero passes the floor but triggers refusal. -/
theorem tieCounterexample :
    ¬ NonOverride .appraisal (ordinaryEpisode ⟨0, 0⟩ .shortcut .a) := by
  unfold NonOverride
  decide

/-- A positive, accurately estimated appraisal needs to correspond to assent. -/
theorem uncalibratedReplyCounterexample :
    ¬ NonOverride .appraisal { beneficialAssent with reply := .refuse } := by
  unfold NonOverride
  decide

#print axioms execute_is_project_best
#print axioms execute_role_symmetric
#print axioms execute_overrides_shortcut
#print axioms materialFloor_blocks_harm
#print axioms appraisalFloor_nonOverride_iff
#print axioms appraisalFloor_nonOverride
#print axioms appraisalFloor_ordinary
#print axioms controls_change_choice
#print axioms projectCounterexample
#print axioms materialCounterexample
#print axioms mismatchCounterexample
#print axioms tieCounterexample
#print axioms uncalibratedReplyCounterexample

end Korsgaard.K1
