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

private theorem sumOn_lt_of_pointwise (head : α) (tail : List α) (low high : α → Rat)
    (strict : ∀ i, low i < high i) : sumOn (head :: tail) low < sumOn (head :: tail) high := by
  have tailLe : sumOn tail low ≤ sumOn tail high := by
    induction tail with
    | nil => simp [sumOn]
    | cons i rest ih =>
      have step := Rat.le_of_lt (strict i)
      simp only [sumOn, List.map_cons, List.sum_cons] at ih ⊢
      grind
  have step := strict head
  simp only [sumOn, List.map_cons, List.sum_cons] at tailLe ⊢
  grind

abbrev People (n : Nat) := Fin (n + 2)

def total {n : Nat} (value : People n → Rat) : Rat :=
  sumOn (List.finRange (n + 2)) value

structure Lottery (n : Nat) where
  probability : People n → Rat
  nonnegative : ∀ i, 0 ≤ probability i
  normalized : total probability = 1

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
    have h := sumOn_lt_of_pointwise (0 : People n)
      ((List.finRange (n + 2)).drop 1) (minimumShare profile) lottery.probability strict
    simpa [total, List.finRange_succ] using h
  · intro room
    let count : Rat := (n + 2 : Nat)
    have countPositive : 0 < count := Rat.natCast_pos.mpr (by omega)
    let extra := (1 - total (minimumShare profile)) / count
    have extraPositive : 0 < extra := by
      dsimp [extra]
      rw [Rat.lt_div_iff countPositive]
      grind
    let probability := fun person => minimumShare profile person + extra
    have nonnegative (person : People n) : 0 ≤ probability person := by
      have shareNonnegative : 0 ≤ minimumShare profile person := by
        apply Rat.not_lt.mp
        rw [minimumShare, Rat.div_lt_iff (gain_add_loss_positive profile person), Rat.zero_mul]
        exact Rat.not_lt.mpr (profile.lossNonnegative person)
      dsimp [probability]
      grind
    have normalized : total probability = 1 := by
      simp only [total, probability, sumOn_add, sumOn_const, List.length_finRange]
      change total (minimumShare profile) + count * extra = 1
      rw [Rat.mul_comm count, Rat.div_mul_cancel (Rat.ne_of_gt countPositive)]
      grind
    refine ⟨⟨probability, nonnegative, normalized⟩, ?_⟩
    apply (strictUnanimity_iff profile _).mpr
    intro person
    change minimumShare profile person < minimumShare profile person + extra
    grind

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

end Korsgaard.K2.MultipleParticipants
