import Kant.KroyPatternClosure
import Kant.KroySentenceEnumeration

namespace Kant.KroyModelSet.ModelSystem

variable {W : Type} (S : ModelSystem W)

def UniformWitness (w : W) : Prop :=
  ∀ p : Formula 1, ∃ names : List Name, ∀ v, S.alternative w v →
    S.member v (.ex p) → ∃ a ∈ names, S.member v (p.instanceAt a)

def ClosureCE (w : W) : Prop :=
  ∀ T, S.InPatternClosure w T → ∀ p : Formula 1, T (.ex p) → ∃ a, T (p.instanceAt a)

theorem uniformWitness_implies_closureCE {w : W} (uniform : S.UniformWitness w) :
    S.ClosureCE w := by
  intro T inClosure p existsInT
  obtain ⟨names, witnesses⟩ := uniform p
  obtain ⟨v, access, agrees⟩ := inClosure (Formula.ex p :: names.map p.instanceAt)
  obtain ⟨a, selected, witness⟩ := witnesses v access
    ((agrees (.ex p) List.mem_cons_self).mpr existsInT)
  exact ⟨a, (agrees _ (List.mem_cons_of_mem _ (List.mem_map.mpr ⟨a, selected, rfl⟩))).mp witness⟩

/-- Joint compactness suffices with decisions of witness instances and the model-set rules. -/
theorem jointCompact_implies_uniformWitness (rules : S.Conditions)
    (compact : S.JointlyCompact) (decides : S.AlternativesDecide) (w : W) :
    S.UniformWitness w := by
  classical
  intro p
  apply Classical.byContradiction
  intro noUniform
  have avoids (names : List Name) :
      ∃ v, S.alternative w v ∧ S.member v (.ex p) ∧
        ∀ a ∈ names, ¬ S.member v (p.instanceAt a) := by
    apply Classical.byContradiction
    intro none
    apply noUniform
    refine ⟨names, fun v access existsHere => Classical.byContradiction fun noWitness => ?_⟩
    exact none ⟨v, access, existsHere, fun a ha member => noWitness ⟨a, ha, member⟩⟩
  let constraints : Theory := fun q => q = .ex p ∨ ∃ a, q = .neg (p.instanceAt a)
  have selectNames (claims : List (Formula 0)) (included : ∀ q ∈ claims, constraints q) :
      ∃ names : List Name, ∀ v, S.alternative w v → S.member v (.ex p) →
        (∀ a ∈ names, ¬ S.member v (p.instanceAt a)) → ∀ q ∈ claims, S.member v q := by
    induction claims with
    | nil => exact ⟨[], fun _ _ _ _ _ h => (List.not_mem_nil h).elim⟩
    | cons q qs ih =>
      obtain ⟨names, tail⟩ := ih (fun r hr => included r (List.mem_cons_of_mem _ hr))
      rcases included q List.mem_cons_self with eq | ⟨a, eq⟩
      · exact ⟨names, fun v access e absent r hr =>
          (List.mem_cons.mp hr).elim (fun same => (same.trans eq).symm ▸ e)
            (tail v access e absent r)⟩
      · refine ⟨a :: names, fun v access e absent r hr => ?_⟩
        rcases List.mem_cons.mp hr with rfl | rest
        · rw [eq]
          exact (decides w v access _).resolve_left (absent a List.mem_cons_self)
        · exact tail v access e (fun b hb => absent b (List.mem_cons_of_mem _ hb)) r rest
  have finitely : ∀ claims, (∀ q ∈ claims, constraints q) → S.JointlyPossible w claims := by
    intro claims included
    obtain ⟨names, covers⟩ := selectNames claims included
    obtain ⟨v, access, e, absent⟩ := avoids names
    exact ⟨v, access, covers v access e absent⟩
  obtain ⟨v, _, member⟩ := compact w constraints finitely
  obtain ⟨a, witness⟩ := rules.existentialWitness v p (member (.ex p) (Or.inl rfl))
  exact rules.consistent v (p.instanceAt a) witness
    (member (.neg (p.instanceAt a)) (Or.inr ⟨a, rfl⟩))

theorem singletonFamily_not_uniformWitness (w : Name) :
    ¬ WitnessLimit.system.UniformWitness w := by
  intro uniform
  exact WitnessLimit.limit_violates_existential_witness.2
    (WitnessLimit.system.uniformWitness_implies_closureCE uniform WitnessLimit.limit
      (WitnessLimit.limit_in_patternClosure w) WitnessLimit.unaryBody
      WitnessLimit.limit_has_existential)

private structure Pool where
  keep : Nat → Prop
  unbounded : ∀ cutoff, ∃ n ≥ cutoff, keep n

private theorem refinePool (sequence : Nat → Theory) (probes : List (Formula 0)) (pool : Pool) :
    ∃ next : Pool, (∀ n, next.keep n → pool.keep n) ∧
      ∀ p ∈ probes, ∀ n m, next.keep n → next.keep m → (sequence n p ↔ sequence m p) := by
  classical
  induction probes generalizing pool with
  | nil => exact ⟨pool, fun _ hn => hn, fun _ h => (List.not_mem_nil h).elim⟩
  | cons p rest ih =>
    by_cases yes : ∀ cutoff, ∃ n ≥ cutoff, pool.keep n ∧ sequence n p
    · let selected : Pool := ⟨fun n => pool.keep n ∧ sequence n p, yes⟩
      obtain ⟨next, inside, agreed⟩ := ih selected
      refine ⟨next, fun n hn => (inside n hn).1, fun q h n m hn hm => ?_⟩
      rcases List.mem_cons.mp h with rfl | tail
      · exact ⟨fun _ => (inside m hm).2, fun _ => (inside n hn).2⟩
      · exact agreed q tail n m hn hm
    · have no : ∀ cutoff, ∃ n ≥ cutoff, pool.keep n ∧ ¬ sequence n p := by
        have bounded := Classical.not_forall.mp yes
        obtain ⟨upper, none⟩ := bounded
        intro cutoff
        obtain ⟨n, high, hn⟩ := pool.unbounded (max cutoff upper)
        exact ⟨n, Nat.le_trans (Nat.le_max_left _ _) high, hn, fun hp =>
          none ⟨n, Nat.le_trans (Nat.le_max_right _ _) high, hn, hp⟩⟩
      let selected : Pool := ⟨fun n => pool.keep n ∧ ¬ sequence n p, no⟩
      obtain ⟨next, inside, agreed⟩ := ih selected
      refine ⟨next, fun n hn => (inside n hn).1, fun q h n m hn hm => ?_⟩
      rcases List.mem_cons.mp h with rfl | tail
      · exact ⟨fun hp => ((inside n hn).2 hp).elim, fun hp => ((inside m hm).2 hp).elim⟩
      · exact agreed q tail n m hn hm

/-- Countable diagonal compactness for the actual finitary sentence type. -/
theorem exists_patternLimit_of_sequence (w : W) (v : Nat → W)
    (access : ∀ n, S.alternative w (v n)) :
    ∃ T, S.InPatternClosure w T ∧
      (∀ p k, (∀ n ≥ k, S.member (v n) p) → T p) ∧
      (∀ p k, (∀ n ≥ k, ¬ S.member (v n) p) → ¬ T p) := by
  classical
  let seq := fun n => S.member (v n)
  let pools : Nat → Pool := fun n => Nat.rec
    ⟨fun _ => True, fun cutoff => ⟨cutoff, Nat.le_refl _, trivial⟩⟩
    (fun stage prev => Classical.choose (refinePool seq (sentenceBatch stage) prev)) n
  have step (k : Nat) := Classical.choose_spec (refinePool seq (sentenceBatch k) (pools k))
  have nested {i j : Nat} (le : i ≤ j) (n : Nat) :
      (pools j).keep n → (pools i).keep n := by
    induction le with
    | refl => exact id
    | @step j le ih => exact fun h => ih ((step j).1 n h)
  let T : Theory := fun p => ∃ k, ∀ n, (pools k).keep n → seq n p
  have stable (p : Formula 0) :
      ∃ k, ∀ n m, (pools k).keep n → (pools k).keep m → (seq n p ↔ seq m p) := by
    obtain ⟨k, hp⟩ := mem_some_sentenceBatch p
    exact ⟨k + 1, (step k).2 p hp⟩
  have uniform (probes : List (Formula 0)) :
      ∃ k, ∀ p ∈ probes, ∀ n m, (pools k).keep n → (pools k).keep m → (seq n p ↔ seq m p) := by
    induction probes with
    | nil => exact ⟨0, fun _ h => (List.not_mem_nil h).elim⟩
    | cons p rest ih =>
      obtain ⟨a, ha⟩ := stable p
      obtain ⟨b, hb⟩ := ih
      refine ⟨max a b, fun q h n m hn hm => ?_⟩
      rcases List.mem_cons.mp h with rfl | tail
      · exact ha n m (nested (Nat.le_max_left _ _) n hn) (nested (Nat.le_max_left _ _) m hm)
      · exact hb q tail n m (nested (Nat.le_max_right _ _) n hn) (nested (Nat.le_max_right _ _) m hm)
  refine ⟨T, ?_, ?_, ?_⟩
  · intro probes
    obtain ⟨k, h⟩ := uniform probes
    obtain ⟨n, _, hn⟩ := (pools k).unbounded 0
    refine ⟨v n, access n, fun p hp => ?_⟩
    constructor
    · intro member
      exact ⟨k, fun m hm => (h p hp n m hn hm).mp member⟩
    · rintro ⟨j, member⟩
      obtain ⟨m, _, hm⟩ := (pools (max k j)).unbounded 0
      exact (h p hp n m hn (nested (Nat.le_max_left _ _) m hm)).mpr
        (member m (nested (Nat.le_max_right _ _) m hm))
  · intro p k positive
    obtain ⟨j, h⟩ := stable p
    obtain ⟨n, high, hn⟩ := (pools j).unbounded k
    exact ⟨j, fun m hm => (h n m hn hm).mp (positive n high)⟩
  · rintro p k negative ⟨j, member⟩
    obtain ⟨n, high, hn⟩ := (pools j).unbounded k
    exact negative n high (member n hn)

theorem closureCE_implies_uniformWitness {w : W} (closure : S.ClosureCE w) :
    S.UniformWitness w := by
  classical
  intro p
  apply Classical.byContradiction
  intro noUniform
  have avoidance (bound : Nat) :
      ∃ v, S.alternative w v ∧ S.member v (.ex p) ∧
        ∀ a < bound, ¬ S.member v (p.instanceAt a) := by
    apply Classical.byContradiction
    intro none
    apply noUniform
    refine ⟨List.range bound, fun v access existsHere => Classical.byContradiction fun noWitness => ?_⟩
    exact none ⟨v, access, existsHere, fun a ha member =>
      noWitness ⟨a, List.mem_range.mpr ha, member⟩⟩
  let v := fun n => Classical.choose (avoidance n)
  have props (n : Nat) := Classical.choose_spec (avoidance n)
  obtain ⟨T, closed, positives, negatives⟩ :=
    S.exists_patternLimit_of_sequence w v (fun n => (props n).1)
  obtain ⟨a, instanceInLimit⟩ := closure T closed p (positives (.ex p) 0 (fun n _ => (props n).2.1))
  exact negatives (p.instanceAt a) (a + 1)
    (fun n high => (props n).2.2 a (Nat.lt_of_succ_le high)) instanceInLimit

theorem uniformWitness_iff_closureCE (w : W) :
    S.UniformWitness w ↔ S.ClosureCE w :=
  ⟨S.uniformWitness_implies_closureCE, S.closureCE_implies_uniformWitness⟩

end Kant.KroyModelSet.ModelSystem
