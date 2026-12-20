import Std

namespace Korsgaard.K2.MultipleParticipants

private def sumOn (people : List α) (value : α → Rat) : Rat :=
  (people.map value).sum

private theorem sumOn_add (people : List α) (value extra : α → Rat) :
    sumOn people (fun i => value i + extra i) = sumOn people value + sumOn people extra := by
  induction people with
  | nil => simp [sumOn, Rat.zero_add]
  | cons i rest ih =>
    simp only [sumOn, List.map_cons, List.sum_cons] at ih ⊢
    rw [ih]
    grind

private theorem sumOn_const (people : List α) (value : Rat) :
    sumOn people (fun _ => value) = (people.length : Rat) * value := by
  induction people with
  | nil => simp [sumOn]
  | cons i rest ih =>
    simp only [sumOn, List.map_cons, List.sum_cons, List.length_cons] at ih ⊢
    rw [ih]
    grind

private theorem sumOn_le (people : List α) (low high : α → Rat) (ordered : ∀ i, low i ≤ high i) :
    sumOn people low ≤ sumOn people high := by
  induction people with
  | nil => simp [sumOn]
  | cons i rest ih =>
    have here := ordered i
    simp only [sumOn, List.map_cons, List.sum_cons] at ih ⊢
    grind

private theorem sumOn_lt_at_member {people : List α} {person : α} (member : person ∈ people)
    (low high : α → Rat) (ordered : ∀ i, low i ≤ high i) (strict : low person < high person) :
    sumOn people low < sumOn people high := by
  induction people with
  | nil => simp at member
  | cons i rest ih =>
    simp only [sumOn, List.map_cons, List.sum_cons]
    rcases List.mem_cons.mp member with h | h
    · subst i
      have tail := sumOn_le rest low high ordered
      unfold sumOn at tail
      grind
    · have here := ordered i
      have tail := ih h
      unfold sumOn at tail
      grind

abbrev People (n : Nat) := Fin (n + 2)

def total {n : Nat} (value : People n → Rat) : Rat :=
  sumOn (List.finRange (n + 2)) value

structure Lottery (n : Nat) where
  probability : People n → Rat
  nonnegative : ∀ i, 0 ≤ probability i
  normalized : total probability = 1

private theorem value_le_total_of_nonnegative {n : Nat} (value : People n → Rat)
    (nonnegative : ∀ i, 0 ≤ value i) (person : People n) : value person ≤ total value := by
  have h : ∀ xs : List (People n), person ∈ xs → value person ≤ sumOn xs value := by
    intro xs member
    induction xs with
    | nil => simp at member
    | cons i rest ih =>
      simp only [sumOn, List.map_cons, List.sum_cons]
      have here := nonnegative i
      rcases List.mem_cons.mp member with same | inRest
      · subst i
        have tail := sumOn_le rest (fun _ => 0) value nonnegative
        rw [sumOn_const, Rat.mul_zero] at tail
        unfold sumOn at tail
        grind
      · have tail := ih inRest
        unfold sumOn at tail
        grind
  exact h _ (List.mem_finRange person)

private theorem probability_le_one {n : Nat} (lottery : Lottery n) (person : People n) :
    lottery.probability person ≤ 1 :=
  lottery.normalized ▸ value_le_total_of_nonnegative lottery.probability lottery.nonnegative person

private theorem lottery_above_of_total_lt {n : Nat} (floor : People n → Rat)
    (floorNonnegative : ∀ person, 0 ≤ floor person) (room : total floor < 1) :
    ∃ lottery : Lottery n, ∀ person, floor person < lottery.probability person := by
  let count : Rat := (n + 2 : Nat)
  have countPositive : 0 < count := Rat.natCast_pos.mpr (by omega)
  let extra := (1 - total floor) / count
  have extraPositive : 0 < extra := by
    dsimp [extra]
    rw [Rat.lt_div_iff countPositive]
    grind
  let probability := fun person => floor person + extra
  have nonnegative (person : People n) : 0 ≤ probability person := by
    have lower := floorNonnegative person
    dsimp [probability]
    grind
  have normalized : total probability = 1 := by
    simp only [total, probability, sumOn_add, sumOn_const, List.length_finRange]
    change total floor + count * extra = 1
    rw [Rat.mul_comm count, Rat.div_mul_cancel (Rat.ne_of_gt countPositive)]
    grind
  refine ⟨⟨probability, nonnegative, normalized⟩, ?_⟩
  intro person
  change floor person < floor person + extra
  grind

structure Profile (n : Nat) where
  gain : People n → Rat
  loss : People n → Rat
  gainPositive : ∀ i, 0 < gain i
  lossNonnegative : ∀ i, 0 ≤ loss i

inductive Policy where
  | alwaysInclude | respectReplies

def assents {n : Nat} (profile : Profile n) (person : People n) : Bool :=
  decide (0 < -profile.loss person)

def includes {n : Nat} (profile : Profile n) (proposer : People n) : Policy → Bool
  | .alwaysInclude => true
  | .respectReplies => (List.finRange (n + 2)).all (fun i => i == proposer || assents profile i)

def NonOverride {n : Nat} (profile : Profile n) (policy : Policy) : Prop :=
  ∀ proposer participant, participant ≠ proposer →
    includes profile proposer policy = true → assents profile participant = true

theorem respectReplies_nonOverride {n : Nat} (profile : Profile n) :
    NonOverride profile .respectReplies := by
  intro proposer participant different included
  have checked := List.all_eq_true.mp included participant (List.mem_finRange participant)
  simpa [different] using checked

theorem alwaysInclude_with_refusal {n : Nat} (profile : Profile n) (proposer participant : People n) :
    includes profile proposer .alwaysInclude = true ∧ assents profile participant = false := by
  refine ⟨rfl, ?_⟩
  simp only [assents, decide_eq_false_iff_not, Rat.lt_neg_iff, Rat.neg_zero]
  exact Rat.not_lt.mpr (profile.lossNonnegative participant)

theorem respectReplies_falls_back {n : Nat} (profile : Profile n) (proposer participant : People n)
    (different : participant ≠ proposer) : includes profile proposer .respectReplies = false := by
  cases h : includes profile proposer .respectReplies
  · rfl
  · have accepted := respectReplies_nonOverride profile proposer participant different h
    rw [(alwaysInclude_with_refusal profile proposer participant).2] at accepted
    contradiction

def payoffRelativeToSolo {n : Nat} (profile : Profile n) (policy : Policy)
    (person proposer : People n) : Rat :=
  if includes profile proposer policy then
    if person = proposer then profile.gain person else -profile.loss person
  else 0

theorem realizedAdvantage {n : Nat} (profile : Profile n) (person proposer : People n) :
    payoffRelativeToSolo profile .alwaysInclude person proposer -
      payoffRelativeToSolo profile .respectReplies person proposer =
        if person = proposer then profile.gain person else -profile.loss person := by
  have fallback : includes profile proposer .respectReplies = false := by
    by_cases h : (0 : People n) = proposer
    · exact respectReplies_falls_back profile proposer 1 (by simp [← h])
    · exact respectReplies_falls_back profile proposer 0 h
  rw [payoffRelativeToSolo, payoffRelativeToSolo, fallback]
  simp [includes, Rat.sub_eq_add_neg, Rat.add_zero]

/-- Under all refusals, inclusion changes the payoff by the personal gain in the proposer role
    and the negative personal loss in every participant role. -/
def expectedAdvantage {n : Nat} (profile : Profile n) (lottery : Lottery n) (person : People n) : Rat :=
  lottery.probability person * profile.gain person -
    (1 - lottery.probability person) * profile.loss person

def StrictUnanimity {n : Nat} (profile : Profile n) (lottery : Lottery n) : Prop :=
  ∀ person, 0 < expectedAdvantage profile lottery person

def minimumShare {n : Nat} (profile : Profile n) (person : People n) : Rat :=
  profile.loss person / (profile.gain person + profile.loss person)

private theorem gain_add_loss_positive {n : Nat} (profile : Profile n) (person : People n) :
    0 < profile.gain person + profile.loss person := by
  grind [profile.gainPositive person, profile.lossNonnegative person]

theorem strictUnanimity_iff {n : Nat} (profile : Profile n) (lottery : Lottery n) :
    StrictUnanimity profile lottery ↔ ∀ person, minimumShare profile person < lottery.probability person := by
  unfold StrictUnanimity
  apply forall_congr'
  intro person
  rw [minimumShare, Rat.div_lt_iff (gain_add_loss_positive profile person)]
  simp [expectedAdvantage, Rat.mul_add, Rat.sub_eq_add_neg]
  grind

theorem someLottery_iff {n : Nat} (profile : Profile n) :
    (∃ lottery, StrictUnanimity profile lottery) ↔ total (minimumShare profile) < 1 := by
  constructor
  · rintro ⟨lottery, unanimous⟩
    have strict := (strictUnanimity_iff profile lottery).mp unanimous
    rw [← lottery.normalized]
    exact sumOn_lt_at_member (List.mem_finRange (0 : People n)) _ _
      (fun i => Rat.le_of_lt (strict i)) (strict 0)
  · intro room
    have shareNonnegative (person : People n) : 0 ≤ minimumShare profile person := by
      apply Rat.not_lt.mp
      rw [minimumShare, Rat.div_lt_iff (gain_add_loss_positive profile person), Rat.zero_mul]
      exact Rat.not_lt.mpr (profile.lossNonnegative person)
    obtain ⟨lottery, above⟩ := lottery_above_of_total_lt _ shareNonnegative room
    exact ⟨lottery, (strictUnanimity_iff profile lottery).mpr above⟩

theorem zeroChance_precludes_strictUnanimity {n : Nat} (profile : Profile n) (lottery : Lottery n)
    (person : People n) (noChance : lottery.probability person = 0) : ¬ StrictUnanimity profile lottery := by
  intro unanimous
  have positive := unanimous person
  have loss := profile.lossNonnegative person
  simp [expectedAdvantage, noChance] at positive
  grind

def threePeople : Profile 1 where
  gain i := if i = 0 then 3 else if i = 1 then 2 else 4
  loss _ := 1
  gainPositive := by decide
  lossNonnegative := by decide

def threePersonLottery : Lottery 1 where
  probability i := if i = 1 then 2 / 5 else 3 / 10
  nonnegative := by decide +kernel
  normalized := by decide +kernel

theorem threePerson_counterexample : StrictUnanimity threePeople threePersonLottery ∧
    ∀ proposer participant, participant ≠ proposer →
      includes threePeople proposer .alwaysInclude = true ∧ assents threePeople participant = false := by
  refine ⟨?_, fun proposer participant _ => alwaysInclude_with_refusal threePeople proposer participant⟩
  unfold StrictUnanimity
  decide +kernel

theorem threePerson_advantages :
    expectedAdvantage threePeople threePersonLottery 0 = 1 / 5 ∧
    expectedAdvantage threePeople threePersonLottery 1 = 1 / 5 ∧
    expectedAdvantage threePeople threePersonLottery 2 = 1 / 2 := by decide +kernel

def breakEven : Profile 1 := ⟨fun _ => 2, fun _ => 1, by decide, by decide⟩

theorem breakEven_noLottery : ¬ ∃ lottery, StrictUnanimity breakEven lottery := by
  rw [someLottery_iff]
  decide +kernel

#print axioms strictUnanimity_iff
#print axioms someLottery_iff
#print axioms realizedAdvantage
#print axioms zeroChance_precludes_strictUnanimity
#print axioms threePerson_counterexample
#print axioms threePerson_advantages
#print axioms breakEven_noLottery

namespace MixedReplies

structure Profile (n : Nat) where
  gain : People n → Rat
  loss : People n → Rat
  gainPositive : ∀ i, 0 < gain i

/-- A negative loss is a strictly positive participant appraisal and gives assent. -/
abbrev Refuses {n : Nat} (profile : Profile n) (person : People n) : Prop := 0 ≤ profile.loss person

def blocked {n : Nat} (profile : Profile n) (proposer : People n) : Bool :=
  (List.finRange (n + 2)).any fun i => i != proposer && decide (Refuses profile i)

def includes {n : Nat} (profile : Profile n) (proposer : People n) : Policy → Bool
  | .alwaysInclude => true
  | .respectReplies => !blocked profile proposer

def TwoRefusers {n : Nat} (profile : Profile n) : Prop :=
  ∃ a b, a ≠ b ∧ Refuses profile a ∧ Refuses profile b

theorem blocked_iff {n : Nat} (profile : Profile n) (proposer : People n) :
    blocked profile proposer = true ↔ ∃ i, i ≠ proposer ∧ Refuses profile i := by
  simp [blocked, List.any_eq_true, List.mem_finRange]

theorem allAssignmentsBlocked {n : Nat} {profile : Profile n} (two : TwoRefusers profile) :
    ∀ proposer, blocked profile proposer = true := by
  rintro proposer
  obtain ⟨a, b, distinct, aRefuses, bRefuses⟩ := two
  apply (blocked_iff profile proposer).mpr
  by_cases h : a = proposer
  · exact ⟨b, h ▸ Ne.symm distinct, bRefuses⟩
  · exact ⟨a, h, aRefuses⟩

def blockedWeight {n : Nat} (profile : Profile n) (lottery : Lottery n) (person : People n) : Rat :=
  if blocked profile person then lottery.probability person else 0

/-- The policies agree on unblocked draws. Among blocked draws, the weighted gain comes
    from the person's own proposer draw, and the weighted loss comes from all other draws. -/
def expectedAdvantage {n : Nat} (profile : Profile n) (lottery : Lottery n) (person : People n) : Rat :=
  blockedWeight profile lottery person * profile.gain person -
    (total (blockedWeight profile lottery) - blockedWeight profile lottery person) * profile.loss person

def StrictUnanimity {n : Nat} (profile : Profile n) (lottery : Lottery n) : Prop :=
  ∀ person, 0 < expectedAdvantage profile lottery person

private theorem totalBlockedNonnegative {n : Nat} (profile : Profile n) (lottery : Lottery n) :
    0 ≤ total (blockedWeight profile lottery) := by
  have bound := sumOn_le (List.finRange (n + 2)) (fun _ => 0) (blockedWeight profile lottery) (by
    intro i
    unfold blockedWeight
    split
    · exact lottery.nonnegative i
    · exact Rat.le_refl)
  simpa [sumOn_const, Rat.mul_zero, total] using bound

theorem unanimity_requires_two {n : Nat} {profile : Profile n} {lottery : Lottery n}
    (unanimous : StrictUnanimity profile lottery) : TwoRefusers profile := by
  by_cases existsRefuser : ∃ i, Refuses profile i
  · obtain ⟨i, refused⟩ := existsRefuser
    cases h : blocked profile i
    · have positive := unanimous i
      have nonpos := Rat.mul_nonneg (totalBlockedNonnegative profile lottery) refused
      simp [expectedAdvantage, blockedWeight, h, Rat.sub_eq_add_neg, Rat.zero_add] at positive
      grind
    · obtain ⟨j, distinct, jRefuses⟩ := (blocked_iff profile i).mp h
      exact ⟨j, i, distinct, jRefuses, refused⟩
  · have none (proposer : People n) : blocked profile proposer = false := by
      cases h : blocked profile proposer
      · rfl
      · obtain ⟨i, _, hRefuses⟩ := (blocked_iff profile proposer).mp h
        exact False.elim (existsRefuser ⟨i, hRefuses⟩)
    have positive := unanimous 0
    have weightsZero : blockedWeight profile lottery = fun _ => 0 := by
      funext i
      simp [blockedWeight, none]
    simp [expectedAdvantage, weightsZero, total, sumOn_const, Rat.mul_zero, Rat.sub_eq_add_neg,
      Rat.zero_add] at positive

theorem advantage_of_two {n : Nat} (profile : Profile n) (lottery : Lottery n)
    (two : TwoRefusers profile) (person : People n) :
    expectedAdvantage profile lottery person = lottery.probability person * profile.gain person -
      (1 - lottery.probability person) * profile.loss person := by
  have weightsAgree : blockedWeight profile lottery = lottery.probability := by
    funext i
    simp [blockedWeight, allAssignmentsBlocked two]
  simp [expectedAdvantage, weightsAgree, lottery.normalized]

def requiredShare {n : Nat} (profile : Profile n) (person : People n) : Rat :=
  if Refuses profile person then profile.loss person / (profile.gain person + profile.loss person) else 0

private theorem requiredShare_nonnegative {n : Nat} (profile : Profile n) (person : People n) :
    0 ≤ requiredShare profile person := by
  unfold requiredShare
  split
  · rename_i refuses
    have gainPositive := profile.gainPositive person
    have denom : 0 < profile.gain person + profile.loss person := by grind
    apply Rat.not_lt.mp
    rw [Rat.div_lt_iff denom, Rat.zero_mul]
    exact Rat.not_lt.mpr refuses
  · exact Rat.le_refl

private theorem refuser_preference_iff {n : Nat} (profile : Profile n) (lottery : Lottery n)
    (two : TwoRefusers profile) (person : People n) (refuses : Refuses profile person) :
    0 < expectedAdvantage profile lottery person ↔ requiredShare profile person < lottery.probability person := by
  have gainPositive := profile.gainPositive person
  have denom : 0 < profile.gain person + profile.loss person := by grind
  rw [advantage_of_two profile lottery two, requiredShare, ite_eq_left refuses, Rat.div_lt_iff denom]
  simp [Rat.mul_add, Rat.sub_eq_add_neg]
  grind

private theorem assenter_prefers {n : Nat} (profile : Profile n) (lottery : Lottery n)
    (two : TwoRefusers profile) (person : People n) (assents : ¬ Refuses profile person) :
    0 < expectedAdvantage profile lottery person := by
  have benefit : 0 < -profile.loss person := by
    rw [Rat.lt_neg_iff, Rat.neg_zero]
    exact Rat.not_le.mp assents
  have remaining : 0 ≤ 1 - lottery.probability person := by
    have bound := probability_le_one lottery person
    grind
  rw [advantage_of_two profile lottery two, Rat.sub_eq_add_neg, ← Rat.mul_neg]
  by_cases chance : lottery.probability person = 0
  · simpa [chance, Rat.sub_eq_add_neg, Rat.zero_add, Rat.add_zero] using benefit
  · have chancePositive := Rat.lt_of_le_of_ne (lottery.nonnegative person) (Ne.symm chance)
    have proposerTerm := Rat.mul_pos chancePositive (profile.gainPositive person)
    have participantTerm := Rat.mul_nonneg remaining (Rat.le_of_lt benefit)
    grind

theorem strictUnanimity_iff {n : Nat} (profile : Profile n) (lottery : Lottery n) :
    StrictUnanimity profile lottery ↔ TwoRefusers profile ∧
      ∀ person, Refuses profile person → requiredShare profile person < lottery.probability person := by
  constructor
  · intro unanimous
    have two := unanimity_requires_two unanimous
    exact ⟨two, fun i refuses => (refuser_preference_iff profile lottery two i refuses).mp (unanimous i)⟩
  · rintro ⟨two, above⟩ person
    by_cases refuses : Refuses profile person
    · exact (refuser_preference_iff profile lottery two person refuses).mpr (above person refuses)
    · exact assenter_prefers profile lottery two person refuses

theorem someLottery_iff {n : Nat} (profile : Profile n) :
    (∃ lottery, StrictUnanimity profile lottery) ↔
      TwoRefusers profile ∧ total (requiredShare profile) < 1 := by
  constructor
  · rintro ⟨lottery, unanimous⟩
    obtain ⟨two, above⟩ := (strictUnanimity_iff profile lottery).mp unanimous
    refine ⟨two, ?_⟩
    obtain ⟨person, _, _, refuses, _⟩ := two
    have ordered (i : People n) : requiredShare profile i ≤ lottery.probability i := by
      by_cases h : Refuses profile i
      · exact Rat.le_of_lt (above i h)
      · simpa [requiredShare, h] using lottery.nonnegative i
    rw [← lottery.normalized]
    exact sumOn_lt_at_member (List.mem_finRange person) _ _ ordered (above person refuses)
  · rintro ⟨two, room⟩
    obtain ⟨lottery, above⟩ := lottery_above_of_total_lt _ (requiredShare_nonnegative profile) room
    exact ⟨lottery, (strictUnanimity_iff profile lottery).mpr ⟨two, fun i _ => above i⟩⟩

def threePeople : Profile 1 where
  gain i := if i = 0 then 3 else if i = 1 then 2 else 4
  loss i := if i = 2 then -1 else 1
  gainPositive := by decide

theorem threePerson_counterexample : StrictUnanimity threePeople threePersonLottery ∧
    (∀ proposer, includes threePeople proposer .alwaysInclude = true ∧
      includes threePeople proposer .respectReplies = false ∧
      ∃ participant, participant ≠ proposer ∧ Refuses threePeople participant) ∧
    ¬ Refuses threePeople 2 := by
  refine ⟨?_, ?_, by decide +kernel⟩
  · unfold StrictUnanimity
    decide +kernel
  · intro proposer
    have allBlocked : ∀ i, blocked threePeople i = true := by decide +kernel
    exact ⟨rfl, by simp [includes, allBlocked], (blocked_iff threePeople proposer).mp (allBlocked proposer)⟩

theorem threePerson_advantages :
    expectedAdvantage threePeople threePersonLottery 0 = 1 / 5 ∧
    expectedAdvantage threePeople threePersonLottery 1 = 1 / 5 ∧
    expectedAdvantage threePeople threePersonLottery 2 = 19 / 10 := by decide +kernel

def refusersOnlyLottery : Lottery 1 where
  probability i := if i = 0 then 2 / 5 else if i = 1 then 3 / 5 else 0
  nonnegative := by decide +kernel
  normalized := by decide +kernel

theorem assentWithZeroProposerChance : StrictUnanimity threePeople refusersOnlyLottery ∧
    refusersOnlyLottery.probability 2 = 0 := by
  unfold StrictUnanimity
  decide +kernel

#print axioms strictUnanimity_iff
#print axioms someLottery_iff
#print axioms threePerson_counterexample
#print axioms threePerson_advantages
#print axioms assentWithZeroProposerChance

end MixedReplies

namespace IndividualInclusion

structure Profile (n : Nat) where
  contribution : People n → People n → Rat
  loss : People n → Rat

abbrev Refuses {n : Nat} (profile : Profile n) (person : People n) : Prop := 0 ≤ profile.loss person

def includes {n : Nat} (profile : Profile n) (policy : Policy) (proposer participant : People n) : Bool :=
  match policy with
  | .alwaysInclude => decide (participant ≠ proposer)
  | .respectReplies => decide (participant ≠ proposer ∧ ¬ Refuses profile participant)

def extraContribution {n : Nat} (profile : Profile n) (proposer participant : People n) : Rat :=
  if participant ≠ proposer ∧ Refuses profile participant then profile.contribution proposer participant else 0

def marginalGain {n : Nat} (profile : Profile n) (proposer : People n) : Rat :=
  total (extraContribution profile proposer)

def proposerPayoff {n : Nat} (profile : Profile n) (policy : Policy) (proposer : People n) : Rat :=
  total fun participant =>
    if includes profile policy proposer participant then profile.contribution proposer participant else 0

theorem proposerPayoff_difference {n : Nat} (profile : Profile n) (proposer : People n) :
    proposerPayoff profile .alwaysInclude proposer =
      proposerPayoff profile .respectReplies proposer + marginalGain profile proposer := by
  unfold proposerPayoff marginalGain total
  rw [← sumOn_add]
  congr 1
  funext participant
  by_cases different : participant ≠ proposer <;> by_cases refuses : Refuses profile participant <;>
    simp [includes, extraContribution, different, refuses, Rat.zero_add, Rat.add_zero]

def bypassLoss {n : Nat} (profile : Profile n) (person : People n) : Rat :=
  if Refuses profile person then profile.loss person else 0

def participantPayoff {n : Nat} (profile : Profile n) (policy : Policy)
    (proposer participant : People n) : Rat :=
  if includes profile policy proposer participant then -profile.loss participant else 0

theorem participantPayoff_difference {n : Nat} (profile : Profile n) (proposer participant : People n)
    (different : participant ≠ proposer) :
    participantPayoff profile .alwaysInclude proposer participant =
      participantPayoff profile .respectReplies proposer participant - bypassLoss profile participant := by
  by_cases refuses : Refuses profile participant <;>
    simp [participantPayoff, includes, bypassLoss, different, refuses, Rat.sub_eq_add_neg,
      Rat.zero_add, Rat.add_zero]

def expectedAdvantage {n : Nat} (profile : Profile n) (lottery : Lottery n) (person : People n) : Rat :=
  lottery.probability person * marginalGain profile person -
    (1 - lottery.probability person) * bypassLoss profile person

def StrictUnanimity {n : Nat} (profile : Profile n) (lottery : Lottery n) : Prop :=
  ∀ person, 0 < expectedAdvantage profile lottery person

def requiredShare {n : Nat} (profile : Profile n) (person : People n) : Rat :=
  bypassLoss profile person / (marginalGain profile person + bypassLoss profile person)

private theorem bypassLoss_nonnegative {n : Nat} (profile : Profile n) (person : People n) :
    0 ≤ bypassLoss profile person := by
  by_cases h : Refuses profile person <;> simp [bypassLoss, h]

private theorem positiveAdvantage_requires_gain {n : Nat} (profile : Profile n) (lottery : Lottery n)
    (person : People n) (advantage : 0 < expectedAdvantage profile lottery person) :
    0 < marginalGain profile person := by
  apply Rat.not_le.mp
  intro gainNonpositive
  have lossNonnegative := bypassLoss_nonnegative profile person
  have probabilityNonnegative := lottery.nonnegative person
  have probabilityBound := probability_le_one lottery person
  have gainNegated : 0 ≤ -marginalGain profile person := by
    simpa [Rat.neg_zero] using Rat.neg_le_neg gainNonpositive
  have proposerTerm := Rat.mul_nonneg probabilityNonnegative gainNegated
  have participantTerm : 0 ≤ (1 - lottery.probability person) * bypassLoss profile person :=
    Rat.mul_nonneg (by grind) lossNonnegative
  simp only [Rat.mul_neg] at proposerTerm
  unfold expectedAdvantage at advantage
  grind

private theorem preference_iff_share {n : Nat} (profile : Profile n) (lottery : Lottery n)
    (person : People n) (gainPositive : 0 < marginalGain profile person) :
    0 < expectedAdvantage profile lottery person ↔ requiredShare profile person < lottery.probability person := by
  have lossNonnegative := bypassLoss_nonnegative profile person
  have denom : 0 < marginalGain profile person + bypassLoss profile person := by grind
  rw [requiredShare, Rat.div_lt_iff denom]
  simp [expectedAdvantage, Rat.mul_add, Rat.sub_eq_add_neg]
  grind

theorem strictUnanimity_iff {n : Nat} (profile : Profile n) (lottery : Lottery n) :
    StrictUnanimity profile lottery ↔ ∀ person,
      0 < marginalGain profile person ∧ requiredShare profile person < lottery.probability person := by
  constructor
  · intro unanimous person
    have gainPositive := positiveAdvantage_requires_gain profile lottery person (unanimous person)
    exact ⟨gainPositive, (preference_iff_share profile lottery person gainPositive).mp (unanimous person)⟩
  · intro thresholds person
    exact (preference_iff_share profile lottery person (thresholds person).1).mpr (thresholds person).2

private theorem positiveGain_requires_other_refuser {n : Nat} (profile : Profile n) (proposer : People n)
    (gainPositive : 0 < marginalGain profile proposer) : ∃ i, i ≠ proposer ∧ Refuses profile i := by
  by_cases h : ∃ i, i ≠ proposer ∧ Refuses profile i
  · exact h
  · have nothingExtra : extraContribution profile proposer = fun _ => 0 := by
      funext i
      have ineligible : ¬ (i ≠ proposer ∧ Refuses profile i) := fun hi => h ⟨i, hi⟩
      simp [extraContribution, ineligible]
    have zero : marginalGain profile proposer = 0 := by
      simp [marginalGain, nothingExtra, total, sumOn_const, Rat.mul_zero]
    simp [zero] at gainPositive

theorem unanimity_requires_two {n : Nat} (profile : Profile n) (lottery : Lottery n)
    (unanimous : StrictUnanimity profile lottery) : ∃ a b, a ≠ b ∧ Refuses profile a ∧ Refuses profile b := by
  have thresholds := (strictUnanimity_iff profile lottery).mp unanimous
  obtain ⟨a, _, refusesA⟩ := positiveGain_requires_other_refuser profile 0 (thresholds 0).1
  obtain ⟨b, different, refusesB⟩ := positiveGain_requires_other_refuser profile a (thresholds a).1
  exact ⟨b, a, different, refusesB, refusesA⟩

theorem someLottery_iff {n : Nat} (profile : Profile n) :
    (∃ lottery, StrictUnanimity profile lottery) ↔
      (∀ person, 0 < marginalGain profile person) ∧ total (requiredShare profile) < 1 := by
  constructor
  · rintro ⟨lottery, unanimous⟩
    have thresholds := (strictUnanimity_iff profile lottery).mp unanimous
    refine ⟨fun i => (thresholds i).1, ?_⟩
    rw [← lottery.normalized]
    exact sumOn_lt_at_member (List.mem_finRange (0 : People n)) _ _
      (fun i => Rat.le_of_lt (thresholds i).2) (thresholds 0).2
  · rintro ⟨gains, room⟩
    have shares (person : People n) : 0 ≤ requiredShare profile person := by
      have positive := gains person
      have nonnegative := bypassLoss_nonnegative profile person
      have denom : 0 < marginalGain profile person + bypassLoss profile person := by grind
      apply Rat.not_lt.mp
      rw [requiredShare, Rat.div_lt_iff denom, Rat.zero_mul]
      exact Rat.not_lt.mpr nonnegative
    obtain ⟨lottery, above⟩ := lottery_above_of_total_lt _ shares room
    exact ⟨lottery, (strictUnanimity_iff profile lottery).mpr (fun i => ⟨gains i, above i⟩)⟩

theorem zeroChance_precludes_strictUnanimity {n : Nat} (profile : Profile n) (lottery : Lottery n)
    (person : People n) (zeroChance : lottery.probability person = 0) : ¬ StrictUnanimity profile lottery := by
  intro unanimous
  have positive := unanimous person
  have loss := bypassLoss_nonnegative profile person
  simp [expectedAdvantage, zeroChance, Rat.sub_eq_add_neg, Rat.add_zero, Rat.zero_add] at positive
  grind

def threePeople : Profile 1 where
  contribution proposer _ := if proposer = 0 then 3 else 2
  loss i := if i = 2 then -1 else 1

theorem threePerson_counterexample : StrictUnanimity threePeople threePersonLottery ∧
    includes threePeople .alwaysInclude 0 1 = true ∧ includes threePeople .respectReplies 0 1 = false ∧
    includes threePeople .respectReplies 0 2 = true := by
  unfold StrictUnanimity
  decide +kernel

theorem threePerson_advantages :
    expectedAdvantage threePeople threePersonLottery 0 = 1 / 5 ∧
    expectedAdvantage threePeople threePersonLottery 1 = 1 / 5 ∧
    expectedAdvantage threePeople threePersonLottery 2 = 6 / 5 := by decide +kernel

theorem assentWithZeroProposerChance_fails : ¬ StrictUnanimity threePeople MixedReplies.refusersOnlyLottery :=
  zeroChance_precludes_strictUnanimity threePeople _ 2 (by decide +kernel)

def breakEven : Profile 1 := ⟨fun _ _ => 1, threePeople.loss⟩

theorem breakEven_noLottery : ¬ ∃ lottery, StrictUnanimity breakEven lottery := by
  rw [someLottery_iff]
  decide +kernel

#print axioms proposerPayoff_difference
#print axioms participantPayoff_difference
#print axioms strictUnanimity_iff
#print axioms unanimity_requires_two
#print axioms someLottery_iff
#print axioms threePerson_counterexample
#print axioms threePerson_advantages
#print axioms assentWithZeroProposerChance_fails
#print axioms breakEven_noLottery

end IndividualInclusion

namespace ProposerDependent

structure Profile (n : Nat) where
  contribution : People n → People n → Rat
  loss : People n → People n → Rat

/-- Positive participant appraisal gives assent, with the loss evaluated for the actual proposer. -/
def atProposer {n : Nat} (profile : Profile n) (proposer : People n) : IndividualInclusion.Profile n :=
  ⟨profile.contribution, profile.loss proposer⟩

def marginalGain {n : Nat} (profile : Profile n) (proposer : People n) : Rat :=
  IndividualInclusion.marginalGain (atProposer profile proposer) proposer

def bypassLoss {n : Nat} (profile : Profile n) (proposer participant : People n) : Rat :=
  if participant = proposer then 0 else IndividualInclusion.bypassLoss (atProposer profile proposer) participant

theorem proposerPayoff_difference {n : Nat} (profile : Profile n) (proposer : People n) :
    IndividualInclusion.proposerPayoff (atProposer profile proposer) .alwaysInclude proposer =
      IndividualInclusion.proposerPayoff (atProposer profile proposer) .respectReplies proposer +
        marginalGain profile proposer :=
  IndividualInclusion.proposerPayoff_difference (atProposer profile proposer) proposer

theorem participantPayoff_difference {n : Nat} (profile : Profile n) (proposer participant : People n)
    (different : participant ≠ proposer) :
    IndividualInclusion.participantPayoff (atProposer profile proposer) .alwaysInclude proposer participant =
      IndividualInclusion.participantPayoff (atProposer profile proposer) .respectReplies proposer participant -
        bypassLoss profile proposer participant := by
  simpa [bypassLoss, different] using
    IndividualInclusion.participantPayoff_difference (atProposer profile proposer) proposer participant different

def exposure {n : Nat} (profile : Profile n) (weights : People n → Rat) (person : People n) : Rat :=
  total fun proposer => weights proposer * bypassLoss profile proposer person

def advantage {n : Nat} (profile : Profile n) (weights : People n → Rat) (person : People n) : Rat :=
  weights person * marginalGain profile person - exposure profile weights person

def StrictUnanimity {n : Nat} (profile : Profile n) (lottery : Lottery n) : Prop :=
  ∀ person, 0 < advantage profile lottery.probability person

private theorem bypassLoss_nonnegative {n : Nat} (profile : Profile n) (proposer participant : People n) :
    0 ≤ bypassLoss profile proposer participant := by
  simp only [bypassLoss]
  split
  · exact Rat.le_refl
  · exact IndividualInclusion.bypassLoss_nonnegative _ _

private theorem exposure_nonnegative {n : Nat} (profile : Profile n) (weights : People n → Rat)
    (nonnegative : ∀ i, 0 ≤ weights i) (person : People n) : 0 ≤ exposure profile weights person := by
  have ordered (i : People n) : 0 ≤ weights i * bypassLoss profile i person :=
    Rat.mul_nonneg (nonnegative i) (bypassLoss_nonnegative profile i person)
  have h := sumOn_le (List.finRange (n + 2)) (fun _ => 0) _ ordered
  simpa [sumOn_const, Rat.mul_zero, exposure, total] using h

theorem strictUnanimity_iff {n : Nat} (profile : Profile n) (lottery : Lottery n) :
    StrictUnanimity profile lottery ↔ ∀ person,
      exposure profile lottery.probability person < lottery.probability person * marginalGain profile person := by
  simp [StrictUnanimity, advantage, ← Rat.lt_iff_sub_pos]

theorem positiveGain_and_chance {n : Nat} (profile : Profile n) (lottery : Lottery n)
    (unanimous : StrictUnanimity profile lottery) (person : People n) :
    0 < marginalGain profile person ∧ 0 < lottery.probability person := by
  have comparison := (strictUnanimity_iff profile lottery).mp unanimous person
  have exposed := exposure_nonnegative profile _ lottery.nonnegative person
  have product : 0 < lottery.probability person * marginalGain profile person := by grind
  have chance : 0 < lottery.probability person := by
    apply Rat.lt_of_le_of_ne (lottery.nonnegative person)
    intro h
    simp [← h] at product
  exact ⟨(Rat.mul_pos_iff_of_pos_left chance).mp product, chance⟩

theorem strictUnanimity_iff_coupled {n : Nat} (profile : Profile n) (lottery : Lottery n) :
    StrictUnanimity profile lottery ↔ ∀ person, 0 < marginalGain profile person ∧
      exposure profile lottery.probability person / marginalGain profile person < lottery.probability person := by
  constructor
  · intro unanimous person
    have gainPositive := (positiveGain_and_chance profile lottery unanimous person).1
    exact ⟨gainPositive, (Rat.div_lt_iff gainPositive).mpr ((strictUnanimity_iff profile lottery).mp unanimous person)⟩
  · intro conditions
    apply (strictUnanimity_iff profile lottery).mpr
    intro person
    obtain ⟨gainPositive, threshold⟩ := conditions person
    exact (Rat.div_lt_iff gainPositive).mp threshold

private theorem sumOn_scale (people : List α) (value : α → Rat) (scale : Rat) :
    sumOn people (fun i => scale * value i) = scale * sumOn people value := by
  induction people with
  | nil => simp [sumOn, Rat.mul_zero]
  | cons i rest ih =>
    simp only [sumOn, List.map_cons, List.sum_cons] at ih ⊢
    rw [ih, Rat.mul_add]

private theorem advantage_scale {n : Nat} (profile : Profile n) (weights : People n → Rat)
    (scale : Rat) (person : People n) :
    advantage profile (fun i => scale * weights i) person = scale * advantage profile weights person := by
  have scaledExposure : exposure profile (fun i => scale * weights i) person =
      scale * exposure profile weights person := by
    simp only [exposure, total, Rat.mul_assoc, sumOn_scale]
  rw [advantage, scaledExposure]
  simp [advantage, Rat.sub_eq_add_neg, Rat.mul_add, Rat.mul_assoc, Rat.mul_neg]

/-- The homogeneous strict inequalities can be solved with nonnegative, unnormalized
    weights and unit slack. All coefficients are rational. -/
theorem someLottery_iff_unitSlack {n : Nat} (profile : Profile n) :
    (∃ lottery, StrictUnanimity profile lottery) ↔
      ∃ weights : People n → Rat, (∀ i, 0 ≤ weights i) ∧ ∀ i, 1 ≤ advantage profile weights i := by
  constructor
  · rintro ⟨lottery, unanimous⟩
    let reciprocals := fun i => (advantage profile lottery.probability i)⁻¹
    have positive (i : People n) : 0 < reciprocals i := Rat.inv_pos.mpr (unanimous i)
    have nonnegative (i : People n) : 0 ≤ reciprocals i := Rat.le_of_lt (positive i)
    let scale := total reciprocals
    have scaleNonnegative : 0 ≤ scale := by
      have h := value_le_total_of_nonnegative reciprocals nonnegative 0
      have h0 := nonnegative 0
      dsimp [scale]
      grind
    refine ⟨fun i => scale * lottery.probability i,
      fun i => Rat.mul_nonneg scaleNonnegative (lottery.nonnegative i), ?_⟩
    intro i
    rw [advantage_scale]
    have bound := Rat.mul_le_mul_of_nonneg_right
      (value_le_total_of_nonnegative reciprocals nonnegative i) (Rat.le_of_lt (unanimous i))
    rwa [Rat.inv_mul_cancel _ (Rat.ne_of_gt (unanimous i))] at bound
  · rintro ⟨weights, nonnegative, slack⟩
    let mass := total weights
    have positive : 0 < mass := by
      have unit := slack 0
      have exposed := exposure_nonnegative profile weights nonnegative 0
      have weight0 := nonnegative 0
      have bound := value_le_total_of_nonnegative weights nonnegative 0
      have nonzero : weights 0 ≠ 0 := by
        intro zero
        simp [advantage, zero, Rat.sub_eq_add_neg, Rat.zero_add] at unit
        grind
      have weightPositive := Rat.lt_of_le_of_ne weight0 (Ne.symm nonzero)
      dsimp [mass]
      grind
    let probability := fun i => mass⁻¹ * weights i
    have normalized : total probability = 1 := by
      simp only [total, probability, sumOn_scale]
      exact Rat.inv_mul_cancel mass (Rat.ne_of_gt positive)
    have invPositive := Rat.inv_pos.mpr positive
    refine ⟨⟨probability, fun i => Rat.mul_nonneg (Rat.le_of_lt invPositive) (nonnegative i), normalized⟩, ?_⟩
    intro i
    change 0 < advantage profile (fun j => mass⁻¹ * weights j) i
    rw [advantage_scale]
    exact Rat.mul_pos invPositive (by have unit := slack i; grind)

def threePeople : Profile 1 where
  contribution proposer _ := if proposer = 0 then 5 else if proposer = 1 then 2 else 3
  loss proposer participant :=
    if proposer = 0 then (if participant = 1 then 1 else -1)
    else if proposer = 1 then (if participant = 0 then 2 else 1)
    else if participant = 0 then 1 else -1

theorem threePerson_counterexample : StrictUnanimity threePeople threePersonLottery ∧
    IndividualInclusion.includes (atProposer threePeople 0) .alwaysInclude 0 1 = true ∧
    IndividualInclusion.includes (atProposer threePeople 0) .respectReplies 0 1 = false ∧
    IndividualInclusion.includes (atProposer threePeople 2) .respectReplies 2 1 = true := by
  unfold StrictUnanimity
  decide +kernel

theorem threePerson_advantages :
    advantage threePeople threePersonLottery.probability 0 = 2 / 5 ∧
    advantage threePeople threePersonLottery.probability 1 = 13 / 10 ∧
    advantage threePeople threePersonLottery.probability 2 = 1 / 2 := by decide +kernel

def reciprocalControl : Profile 1 where
  contribution proposer _ := if proposer = 1 then 2 else 1
  loss proposer participant :=
    if proposer = 0 then (if participant = 1 then 2 else -1)
    else if participant = 0 then 1 else -1

theorem reciprocalControl_positiveGains : ∀ i, 0 < marginalGain reciprocalControl i := by decide +kernel

theorem reciprocalControl_noLottery : ¬ ∃ lottery, StrictUnanimity reciprocalControl lottery := by
  rintro ⟨lottery, unanimous⟩
  let p := lottery.probability
  have first := (strictUnanimity_iff reciprocalControl lottery).mp unanimous 0
  have second := (strictUnanimity_iff reciprocalControl lottery).mp unanimous 1
  have order : List.finRange 3 = [0, 1, 2] := by decide +kernel
  simp only [exposure, total, order, sumOn, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil] at first second
  rw [show bypassLoss reciprocalControl 0 0 = 0 from by decide +kernel,
    show bypassLoss reciprocalControl 1 0 = 1 from by decide +kernel,
    show bypassLoss reciprocalControl 2 0 = 1 from by decide +kernel,
    show marginalGain reciprocalControl 0 = 1 from by decide +kernel] at first
  rw [show bypassLoss reciprocalControl 0 1 = 2 from by decide +kernel,
    show bypassLoss reciprocalControl 1 1 = 0 from by decide +kernel,
    show bypassLoss reciprocalControl 2 1 = 0 from by decide +kernel,
    show marginalGain reciprocalControl 1 = 2 from by decide +kernel] at second
  change p 0 * 0 + (p 1 * 1 + (p 2 * 1 + 0)) < p 0 * 1 at first
  change p 0 * 2 + (p 1 * 0 + (p 2 * 0 + 0)) < p 1 * 2 at second
  have p2Nonnegative := lottery.nonnegative 2
  change 0 ≤ p 2 at p2Nonnegative
  simp [Rat.mul_one, Rat.mul_zero, Rat.zero_add, Rat.add_zero] at first second
  grind

#print axioms proposerPayoff_difference
#print axioms participantPayoff_difference
#print axioms strictUnanimity_iff
#print axioms strictUnanimity_iff_coupled
#print axioms positiveGain_and_chance
#print axioms someLottery_iff_unitSlack
#print axioms threePerson_counterexample
#print axioms threePerson_advantages
#print axioms reciprocalControl_noLottery

end ProposerDependent
end Korsgaard.K2.MultipleParticipants
