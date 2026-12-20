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

structure RoleWeights where
  a : Int
  b : Int
  aNonnegative : 0 ≤ a
  bNonnegative : 0 ≤ b
  nonzero : 0 < a + b

/-- Unnormalized expectation. Dividing by the positive total preserves comparisons. -/
def weightedPayoff (p : Profile) (weights : RoleWeights) (policy : Policy) (person : Person) : Int :=
  weights.a * payoff p policy person .a + weights.b * payoff p policy person .b

def UnanimouslyPreferredWith (p : Profile) (weights : RoleWeights) : Prop :=
  ∀ person, weightedPayoff p weights .respectReply person < weightedPayoff p weights .alwaysInclude person

theorem weighted_unanimous_iff (p : Profile) (weights : RoleWeights)
    (refused : assents p = false) :
    UnanimouslyPreferredWith p weights ↔
      weights.b * (-p.participantAppraisal) < weights.a * p.projectGain ∧
      weights.a * (-p.participantAppraisal) < weights.b * p.projectGain := by
  have aCondition : (weightedPayoff p weights .respectReply .a <
      weightedPayoff p weights .alwaysInclude .a) ↔
      weights.b * (-p.participantAppraisal) < weights.a * p.projectGain := by
    simp [weightedPayoff, payoff, includes, refused, Int.mul_add, Int.mul_neg]
    omega
  have bCondition : (weightedPayoff p weights .respectReply .b <
      weightedPayoff p weights .alwaysInclude .b) ↔
      weights.a * (-p.participantAppraisal) < weights.b * p.projectGain := by
    simp [weightedPayoff, payoff, includes, refused, Int.mul_add, Int.mul_neg]
    omega
  constructor
  · intro preferred
    exact ⟨aCondition.mp (preferred .a), bCondition.mp (preferred .b)⟩
  · rintro ⟨aPreferred, bPreferred⟩ person
    cases person
    · exact aCondition.mpr aPreferred
    · exact bCondition.mpr bPreferred

/-- The endpoints `loss / (gain + loss)` and `gain / (gain + loss)`, cross-multiplied.
    The probability interpretation uses positive `gain + loss`. -/
theorem weighted_unanimous_iff_interval (p : Profile) (weights : RoleWeights)
    (refused : assents p = false) :
    UnanimouslyPreferredWith p weights ↔
      (weights.a + weights.b) * (-p.participantAppraisal) <
        weights.a * (p.projectGain - p.participantAppraisal) ∧
      weights.a * (p.projectGain - p.participantAppraisal) <
        (weights.a + weights.b) * p.projectGain := by
  rw [weighted_unanimous_iff p weights refused]
  simp only [Int.add_mul, Int.mul_sub, Int.mul_neg]
  omega

theorem weighted_unanimity_requires_gain_exceeds_loss (p : Profile) (weights : RoleWeights)
    (refused : assents p = false) (preferred : UnanimouslyPreferredWith p weights) :
    -p.participantAppraisal < p.projectGain := by
  obtain ⟨aPrefers, bPrefers⟩ := (weighted_unanimous_iff p weights refused).mp preferred
  apply Int.not_le.mp
  intro insufficient
  have aBound := Int.mul_le_mul_of_nonneg_left insufficient weights.aNonnegative
  have bBound := Int.mul_le_mul_of_nonneg_left insufficient weights.bNonnegative
  exact Int.lt_irrefl _ (Int.lt_of_le_of_lt bBound
    (Int.lt_trans aPrefers (Int.lt_of_le_of_lt aBound bPrefers)))

theorem witness_threshold (weights : RoleWeights) :
    (UnanimouslyPreferredWith witness weights ∧ ¬ NonOverride witness .alwaysInclude) ↔
      weights.a + weights.b < 3 * weights.a ∧
        3 * weights.a < 2 * (weights.a + weights.b) := by
  have refused : assents witness = false := by decide
  have override : ¬ NonOverride witness .alwaysInclude := priorApprovalCounterexample.2
  rw [and_iff_left override, weighted_unanimous_iff_interval witness weights refused]
  simp [witness, Int.mul_comm]

def weightsTwoThree : RoleWeights := ⟨2, 3, by decide, by decide, by decide⟩
def weightsOneTwo : RoleWeights := ⟨1, 2, by decide, by decide, by decide⟩
def weightsTwoOne : RoleWeights := ⟨2, 1, by decide, by decide, by decide⟩
def weightsOneThree : RoleWeights := ⟨1, 3, by decide, by decide, by decide⟩

theorem unequalRoleCounterexample :
    UnanimouslyPreferredWith witness weightsTwoThree ∧ ¬ NonOverride witness .alwaysInclude :=
  (witness_threshold _).mpr (by decide)

theorem unequalRolePayoffGains :
    weightedPayoff witness weightsTwoThree .alwaysInclude .a -
      weightedPayoff witness weightsTwoThree .respectReply .a = 1 ∧
    weightedPayoff witness weightsTwoThree .alwaysInclude .b -
      weightedPayoff witness weightsTwoThree .respectReply .b = 4 := by
  decide

theorem witness_endpoints_no_strict_unanimity :
    ¬ UnanimouslyPreferredWith witness weightsOneTwo ∧
      ¬ UnanimouslyPreferredWith witness weightsTwoOne := by
  rw [weighted_unanimous_iff witness _ (by decide), weighted_unanimous_iff witness _ (by decide)]
  decide

theorem witness_endpoint_indifference :
    weightedPayoff witness weightsOneTwo .alwaysInclude .a =
      weightedPayoff witness weightsOneTwo .respectReply .a ∧
    weightedPayoff witness weightsTwoOne .alwaysInclude .b =
      weightedPayoff witness weightsTwoOne .respectReply .b := by
  decide

theorem witness_outside_interval :
    ¬ UnanimouslyPreferredWith witness weightsOneThree := by
  rw [weighted_unanimous_iff witness _ (by decide)]
  decide

#print axioms weighted_unanimous_iff
#print axioms weighted_unanimous_iff_interval
#print axioms weighted_unanimity_requires_gain_exceeds_loss
#print axioms witness_threshold
#print axioms unequalRoleCounterexample
#print axioms unequalRolePayoffGains
#print axioms witness_endpoints_no_strict_unanimity
#print axioms witness_endpoint_indifference
#print axioms witness_outside_interval

def Person.other : Person → Person
  | .a => .b
  | .b => .a

/-- Each role gets the payoff parameters of the person assigned to it. -/
def assignedProfile (profiles : Person → Profile) (proposer : Person) : Profile :=
  { profiles proposer with participantAppraisal := (profiles proposer.other).participantAppraisal }

def personalWeightedPayoff (profiles : Person → Profile) (weights : RoleWeights)
    (policy : Policy) (person : Person) : Int :=
  weights.a * payoff (assignedProfile profiles .a) policy person .a +
    weights.b * payoff (assignedProfile profiles .b) policy person .b

def PersonalUnanimity (profiles : Person → Profile) (weights : RoleWeights) : Prop :=
  ∀ person, personalWeightedPayoff profiles weights .respectReply person <
    personalWeightedPayoff profiles weights .alwaysInclude person

abbrev gain (profiles : Person → Profile) (person : Person) : Int :=
  (profiles person).projectGain

abbrev loss (profiles : Person → Profile) (person : Person) : Int :=
  -(profiles person).participantAppraisal

theorem personal_unanimity_requires_refusals (profiles : Person → Profile) (weights : RoleWeights)
    (preferred : PersonalUnanimity profiles weights) :
    ∀ person, assents (profiles person) = false := by
  intro person
  cases ha : assents (profiles .a) <;> cases hb : assents (profiles .b)
  · cases person <;> assumption
  · have bAccepts : 0 < (profiles .b).participantAppraisal := by simpa [assents] using hb
    have aRefuses : (profiles .a).participantAppraisal ≤ 0 := by simpa [assents] using ha
    have aPreferred := preferred .a
    have bound := Int.mul_nonpos_of_nonneg_of_nonpos weights.bNonnegative aRefuses
    simp [personalWeightedPayoff, assignedProfile, Person.other, payoff, includes, assents,
      bAccepts, Int.not_lt.mpr aRefuses] at aPreferred
    omega
  · have aAccepts : 0 < (profiles .a).participantAppraisal := by simpa [assents] using ha
    have bRefuses : (profiles .b).participantAppraisal ≤ 0 := by simpa [assents] using hb
    have bPreferred := preferred .b
    have bound := Int.mul_nonpos_of_nonneg_of_nonpos weights.aNonnegative bRefuses
    simp [personalWeightedPayoff, assignedProfile, Person.other, payoff, includes, assents,
      aAccepts, Int.not_lt.mpr bRefuses] at bPreferred
    omega
  · have aAccepts : 0 < (profiles .a).participantAppraisal := by simpa [assents] using ha
    have bAccepts : 0 < (profiles .b).participantAppraisal := by simpa [assents] using hb
    have aPreferred := preferred .a
    simp [personalWeightedPayoff, assignedProfile, Person.other, payoff, includes, assents,
      aAccepts, bAccepts] at aPreferred

theorem personal_unanimity_iff (profiles : Person → Profile) (weights : RoleWeights)
    (refusals : ∀ person, assents (profiles person) = false) :
    PersonalUnanimity profiles weights ↔
      weights.b * loss profiles .a < weights.a * gain profiles .a ∧
      weights.a * loss profiles .b < weights.b * gain profiles .b := by
  have aRefuses : ¬ 0 < (profiles .a).participantAppraisal := by
    simpa [assents] using refusals .a
  have bRefuses : ¬ 0 < (profiles .b).participantAppraisal := by
    simpa [assents] using refusals .b
  have aCondition : (personalWeightedPayoff profiles weights .respectReply .a <
      personalWeightedPayoff profiles weights .alwaysInclude .a) ↔
      weights.b * loss profiles .a < weights.a * gain profiles .a := by
    simp [personalWeightedPayoff, assignedProfile, Person.other, payoff, includes, assents,
      aRefuses, bRefuses, gain, loss, Int.mul_add, Int.mul_neg]
    omega
  have bCondition : (personalWeightedPayoff profiles weights .respectReply .b <
      personalWeightedPayoff profiles weights .alwaysInclude .b) ↔
      weights.a * loss profiles .b < weights.b * gain profiles .b := by
    simp [personalWeightedPayoff, assignedProfile, Person.other, payoff, includes, assents,
      aRefuses, bRefuses, gain, loss, Int.mul_add, Int.mul_neg]
    omega
  constructor
  · intro preferred
    exact ⟨aCondition.mp (preferred .a), bCondition.mp (preferred .b)⟩
  · rintro ⟨aPreferred, bPreferred⟩ person
    cases person
    · exact aCondition.mpr aPreferred
    · exact bCondition.mpr bPreferred

/-- Cross-multiplied bounds for A's proposal probability. -/
theorem personal_unanimity_iff_interval (profiles : Person → Profile) (weights : RoleWeights)
    (refusals : ∀ person, assents (profiles person) = false) :
    PersonalUnanimity profiles weights ↔
      (weights.a + weights.b) * loss profiles .a <
        weights.a * (gain profiles .a + loss profiles .a) ∧
      weights.a * (gain profiles .b + loss profiles .b) <
        (weights.a + weights.b) * gain profiles .b := by
  rw [personal_unanimity_iff profiles weights refusals]
  simp only [Int.add_mul, Int.mul_add]
  omega

theorem personal_unanimity_exists_iff (profiles : Person → Profile)
    (refusals : ∀ person, assents (profiles person) = false)
    (positiveGains : ∀ person, 0 < gain profiles person) :
    (∃ weights, PersonalUnanimity profiles weights) ↔
      loss profiles .a * loss profiles .b < gain profiles .a * gain profiles .b := by
  have nonnegativeLoss (person : Person) : 0 ≤ loss profiles person := by
    have refused := refusals person
    simp [assents] at refused
    exact Int.neg_nonneg_of_nonpos refused
  constructor
  · rintro ⟨weights, preferred⟩
    obtain ⟨aPrefers, bPrefers⟩ := (personal_unanimity_iff profiles weights refusals).mp preferred
    apply Int.not_le.mp
    intro insufficient
    have first := Int.mul_lt_mul_of_pos_right aPrefers (positiveGains .b)
    have second := Int.mul_le_mul_of_nonneg_right (Int.le_of_lt bPrefers) (nonnegativeLoss .a)
    have bound := Int.mul_le_mul_of_nonneg_left insufficient weights.aNonnegative
    simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm] at first second bound
    omega
  · intro product
    let a := loss profiles .a + gain profiles .b
    let b := gain profiles .a + loss profiles .b
    have aPositive : 0 < a := Int.add_pos_of_nonneg_of_pos (nonnegativeLoss .a) (positiveGains .b)
    have bPositive : 0 < b := Int.add_pos_of_pos_of_nonneg (positiveGains .a) (nonnegativeLoss .b)
    let weights : RoleWeights :=
      ⟨a, b, Int.le_of_lt aPositive, Int.le_of_lt bPositive, Int.add_pos aPositive bPositive⟩
    refine ⟨weights, (personal_unanimity_iff profiles weights refusals).mpr ?_⟩
    change b * loss profiles .a < a * gain profiles .a ∧ a * loss profiles .b < b * gain profiles .b
    dsimp [a, b]
    simp only [Int.add_mul, Int.mul_add, Int.mul_comm] at product ⊢
    omega

def asymmetricProfiles : Person → Profile
  | .a => witness
  | .b => ⟨1, 3, -4⟩

theorem asymmetric_refusals (person : Person) : assents (asymmetricProfiles person) = false := by
  cases person <;> decide

theorem asymmetric_threshold (weights : RoleWeights) :
    PersonalUnanimity asymmetricProfiles weights ↔
      weights.a + weights.b < 3 * weights.a ∧ 7 * weights.a < 3 * (weights.a + weights.b) := by
  rw [personal_unanimity_iff_interval asymmetricProfiles weights asymmetric_refusals]
  simp [gain, loss, asymmetricProfiles, witness, Int.mul_comm]

theorem asymmetric_counterexample :
    PersonalUnanimity asymmetricProfiles weightsTwoThree ∧
      ∀ proposer, ¬ NonOverride (assignedProfile asymmetricProfiles proposer) .alwaysInclude := by
  refine ⟨(asymmetric_threshold _).mpr (by decide), ?_⟩
  intro proposer
  cases proposer <;> unfold NonOverride <;> decide

theorem asymmetric_payoff_gains :
    personalWeightedPayoff asymmetricProfiles weightsTwoThree .alwaysInclude .a -
      personalWeightedPayoff asymmetricProfiles weightsTwoThree .respectReply .a = 1 ∧
    personalWeightedPayoff asymmetricProfiles weightsTwoThree .alwaysInclude .b -
      personalWeightedPayoff asymmetricProfiles weightsTwoThree .respectReply .b = 1 := by
  decide

theorem asymmetric_equal_roles_fail :
    ¬ PersonalUnanimity asymmetricProfiles ⟨1, 1, by decide, by decide, by decide⟩ := by
  rw [asymmetric_threshold]
  decide

#print axioms personal_unanimity_iff
#print axioms personal_unanimity_requires_refusals
#print axioms personal_unanimity_iff_interval
#print axioms personal_unanimity_exists_iff
#print axioms asymmetric_counterexample
#print axioms asymmetric_payoff_gains
#print axioms asymmetric_equal_roles_fail

end Korsgaard.K2
