import Searle.Evidence

namespace Searle.Wiring

/-- A permitted pulse detects the fixed east port. A commissioning comparator
records whether two ports differed, without naming either port. -/
structure Readings (Terminal : Type) where
  canPulse : Terminal → Prop
  logged : Terminal → Terminal → Prop
  eastDetected : Terminal → Bool
  differentPorts : Terminal → Terminal → Bool

variable {Terminal : Type}

def Readings.Compatible (readings : Readings Terminal) (referent : Terminal → Bool) : Prop :=
  (∀ v, readings.canPulse v → referent v = readings.eastDetected v) ∧
    ∀ a b, readings.logged a b →
      (referent a != referent b) = readings.differentPorts a b

/-- Comparison records are directional as data but transmit a constraint both ways. -/
inductive Readings.Reachable (readings : Readings Terminal) : Terminal → Prop
  | pulse {v} : readings.canPulse v → Reachable readings v
  | comparison {a b} : Reachable readings a →
      (readings.logged a b ∨ readings.logged b a) → Reachable readings b

private theorem samePortOfSameDifference (a b c d : Bool)
    (known : a = c) (observation : (a != b) = (c != d)) : b = d := by
  subst c
  cases a <;> cases b <;> cases d <;> simp_all

private theorem differenceComm (a b : Bool) : (a != b) = (b != a) := by
  cases a <;> cases b <;> rfl

theorem agreeOnReachable {readings : Readings Terminal} {h k : Terminal → Bool}
    (left : readings.Compatible h) (right : readings.Compatible k) {v : Terminal}
    (reachable : readings.Reachable v) : h v = k v := by
  induction reachable with
  | pulse allowed => exact (left.1 _ allowed).trans (right.1 _ allowed).symm
  | @comparison a b _ logged agree =>
    rcases logged with forward | backward
    · exact samePortOfSameDifference _ _ _ _ agree
        ((left.2 _ _ forward).trans (right.2 _ _ forward).symm)
    · have difference := (left.2 _ _ backward).trans (right.2 _ _ backward).symm
      rw [differenceComm (h b), differenceComm (k b)] at difference
      exact samePortOfSameDifference _ _ _ _ agree difference

private theorem bothPortsFlipped (a b : Bool) : (!a != !b) = (a != b) := by
  cases a <;> cases b <;> rfl

theorem alternativeWhenUnreachable {readings : Readings Terminal} {h : Terminal → Bool}
    (compatible : readings.Compatible h) {target : Terminal}
    (unreachable : ¬ readings.Reachable target) :
    ∃ k, readings.Compatible k ∧ k target = !(h target) := by
  classical
  let alternate (v : Terminal) := if readings.Reachable v then h v else !(h v)
  refine ⟨alternate, ⟨?_, ?_⟩, ite_eq_right unreachable⟩
  · intro v allowed
    simpa [alternate, Readings.Reachable.pulse allowed] using compatible.1 v allowed
  · intro a b logged
    by_cases reachedA : readings.Reachable a
    · have reachedB : readings.Reachable b := .comparison reachedA (.inl logged)
      simpa [alternate, reachedA, reachedB] using compatible.2 a b logged
    · have notReachedB : ¬ readings.Reachable b :=
        fun reachedB => reachedA (.comparison reachedB (.inr logged))
      simpa [alternate, reachedA, notReachedB, bothPortsFlipped] using compatible.2 a b logged

/-- Identifiability is decided by graph reachability once the readings are realizable. -/
theorem identifiesPort_iff (readings : Readings Terminal) (target : Terminal) :
    Identifies readings.Compatible (fun h => h target) ↔
      (∃ h, readings.Compatible h) ∧ readings.Reachable target := by
  constructor
  · intro identified
    refine ⟨identified.1, ?_⟩
    classical
    by_cases reachable : readings.Reachable target
    · exact reachable
    · obtain ⟨baseline, compatible⟩ := identified.1
      obtain ⟨alternate, alsoCompatible, flipped⟩ :=
        alternativeWhenUnreachable compatible reachable
      have impossible :=
        (identified.2 alternate baseline alsoCompatible compatible).symm.trans flipped
      cases value : baseline target <;> simp [value] at impossible
  · rintro ⟨realizable, reachable⟩
    exact ⟨realizable, fun _ _ left right => agreeOnReachable left right reachable⟩

end Searle.Wiring
