import Std

namespace Korsgaard.K2

inductive Person where
  | a | b
  deriving DecidableEq

inductive Policy where
  | alwaysInclude | respectReply

structure Profile where
  soloScore : Int
  projectGain : Int
  participantAppraisal : Int
  deriving Repr

def assents (p : Profile) : Bool := decide (0 < p.participantAppraisal)

def includes (p : Profile) : Policy → Bool
  | .alwaysInclude => true
  | .respectReply => assents p

def payoff (p : Profile) (policy : Policy) (person proposer : Person) : Int :=
  if person = proposer then
    if includes p policy then p.soloScore + p.projectGain else p.soloScore
  else
    if includes p policy then p.participantAppraisal else 0

/-- The sum over the two equally likely role assignments is twice expected payoff. -/
def twiceExpectedPayoff (p : Profile) (policy : Policy) (person : Person) : Int :=
  payoff p policy person .a + payoff p policy person .b

def UnanimouslyPreferred (p : Profile) (policy alternative : Policy) : Prop :=
  ∀ person, twiceExpectedPayoff p alternative person < twiceExpectedPayoff p policy person

def NonOverride (p : Profile) (policy : Policy) : Prop :=
  includes p policy = true → assents p = true

theorem respectReply_nonOverride (p : Profile) : NonOverride p .respectReply := by
  intro included
  exact included

theorem twiceExpectedPayoff_alwaysInclude (p : Profile) (person : Person) :
    twiceExpectedPayoff p .alwaysInclude person =
      p.soloScore + p.projectGain + p.participantAppraisal := by
  cases person <;>
    simp [twiceExpectedPayoff, payoff, includes, Int.add_comm]

theorem twiceExpectedPayoff_respectReply_of_refusal (p : Profile) (person : Person)
    (refused : assents p = false) :
    twiceExpectedPayoff p .respectReply person = p.soloScore := by
  cases person <;> simp [twiceExpectedPayoff, payoff, includes, refused]

theorem unanimous_iff_gain_exceeds_loss (p : Profile) (refused : assents p = false) :
    UnanimouslyPreferred p .alwaysInclude .respectReply ↔
      -p.participantAppraisal < p.projectGain := by
  have gainCondition : (0 < p.projectGain + p.participantAppraisal) ↔
      -p.participantAppraisal < p.projectGain := by
    simpa only [← Int.sub_eq_add_neg, Int.add_comm (-p.participantAppraisal), Int.sub_self] using
      (Int.add_lt_add_iff_right (a := -p.participantAppraisal)
      (b := p.projectGain) p.participantAppraisal)
  constructor
  · intro preferred
    have h := preferred .a
    rw [twiceExpectedPayoff_respectReply_of_refusal p .a refused, twiceExpectedPayoff_alwaysInclude] at h
    apply gainCondition.mp
    exact (Int.add_lt_add_iff_left p.soloScore).mp (by simpa only [Int.add_assoc, Int.add_zero] using h)
  · intro gains person
    rw [twiceExpectedPayoff_respectReply_of_refusal p person refused, twiceExpectedPayoff_alwaysInclude]
    simpa [Int.add_assoc] using Int.add_lt_add_left (gainCondition.mpr gains) p.soloScore

theorem assent_policies_agree (p : Profile) (accepted : assents p = true)
    (person : Person) :
    twiceExpectedPayoff p .alwaysInclude person = twiceExpectedPayoff p .respectReply person := by
  simp [twiceExpectedPayoff, payoff, includes, accepted]

def witness : Profile := ⟨1, 2, -1⟩

theorem priorApprovalCounterexample :
    UnanimouslyPreferred witness .alwaysInclude .respectReply ∧
      ¬ NonOverride witness .alwaysInclude := by
  have refused : assents witness = false := by decide
  refine ⟨(unanimous_iff_gain_exceeds_loss witness refused).mpr (by decide), ?_⟩
  unfold NonOverride
  decide

theorem originalGain_noStrictPreference :
    ¬ UnanimouslyPreferred ⟨1, 1, -1⟩ .alwaysInclude .respectReply := by
  rw [unanimous_iff_gain_exceeds_loss _ (by decide)]
  decide

theorem exPostLoss_of_refusal (p : Profile) (refused : p.participantAppraisal < 0)
    (proposer participant : Person) (different : participant ≠ proposer) :
    payoff p .alwaysInclude participant proposer < payoff p .respectReply participant proposer := by
  have notPositive : ¬ 0 < p.participantAppraisal := Int.not_lt.mpr (Int.le_of_lt refused)
  simpa [payoff, includes, assents, different, notPositive] using refused

def table : List (Int × Int × Int × Bool × Int × Int) :=
  [-1, 1].flatMap fun benefit =>
    [0, 2].flatMap fun cost =>
      [1, 2].map fun gain =>
        let p : Profile := ⟨1, gain, benefit - cost⟩
        (benefit, cost, gain, assents p,
          twiceExpectedPayoff p .alwaysInclude .a, twiceExpectedPayoff p .respectReply .a)

#eval table
#print axioms respectReply_nonOverride
#print axioms unanimous_iff_gain_exceeds_loss
#print axioms priorApprovalCounterexample
#print axioms originalGain_noStrictPreference
#print axioms exPostLoss_of_refusal

end Korsgaard.K2
