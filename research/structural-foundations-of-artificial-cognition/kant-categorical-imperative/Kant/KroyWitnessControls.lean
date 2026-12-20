import Kant.KroyIndiscernibility
import Kant.KroyCompleteAlternatives

namespace Kant.KroyModelSet.ModelSystem

variable {W : Type} (S : ModelSystem W)

theorem jointCompact_of_finite_alternatives
    (finite : ∀ w, ∃ alternatives : List W, ∀ v, v ∈ alternatives ↔ S.alternative w v) :
    S.JointlyCompact := by
  classical
  intro w theory finitely
  apply Classical.byContradiction
  intro none
  obtain ⟨alternatives, covers⟩ := finite w
  have missing (v : W) (access : S.alternative w v) :
      ∃ p, theory p ∧ ¬ S.member v p := by
    apply Classical.byContradiction
    intro noMissing
    exact none ⟨v, access, fun p hp => Classical.byContradiction fun no =>
      noMissing ⟨p, hp, no⟩⟩
  have collect (vs : List W) (accessible : ∀ v ∈ vs, S.alternative w v) :
      ∃ ps : List (Formula 0), (∀ p ∈ ps, theory p) ∧
        ∀ v ∈ vs, ∃ p ∈ ps, ¬ S.member v p := by
    induction vs with
    | nil => exact ⟨[], fun _ h => (List.not_mem_nil h).elim, fun _ h => (List.not_mem_nil h).elim⟩
    | cons v vs ih =>
      obtain ⟨p, hp, absent⟩ := missing v (accessible v List.mem_cons_self)
      obtain ⟨ps, includes, excluded⟩ := ih (fun u hu => accessible u (List.mem_cons_of_mem _ hu))
      refine ⟨p :: ps, fun q hq => (List.mem_cons.mp hq).elim (fun eq => eq ▸ hp) (includes q), ?_⟩
      intro u hu
      rcases List.mem_cons.mp hu with rfl | tail
      · exact ⟨p, List.mem_cons_self, absent⟩
      · obtain ⟨q, hq, no⟩ := excluded u tail
        exact ⟨q, List.mem_cons_of_mem _ hq, no⟩
  obtain ⟨ps, included, excluded⟩ := collect alternatives (fun v hv => (covers v).mp hv)
  obtain ⟨u, access, all⟩ := finitely ps included
  obtain ⟨p, hp, no⟩ := excluded u ((covers u).mpr access)
  exact no (all p hp)

theorem uniformWitness_empty {w : W} (empty : ∀ v, ¬ S.alternative w v) :
    S.UniformWitness w :=
  fun _ => ⟨[], fun v access _ => (empty v access).elim⟩

theorem patternClosed_of_jointCompact_deciding (rules : S.Conditions)
    (compact : S.JointlyCompact) (decides : S.AlternativesDecide) : S.PatternClosed := by
  intro w theory closed
  obtain ⟨u, access, contains⟩ := compact w theory (by
    intro claims included
    obtain ⟨v, edge, agrees⟩ := closed claims
    exact ⟨v, edge, fun p hp => (agrees p hp).mpr (included p hp)⟩)
  refine ⟨u, access, fun p => ⟨?_, contains p⟩⟩
  intro hp
  obtain ⟨v, edge, agrees⟩ := closed [p, p.neg]
  rcases decides w v edge p with yes | no
  · exact (agrees p (by simp)).mp yes
  · exact (rules.consistent u p hp (contains p.neg ((agrees p.neg (by simp)).mp no))).elim

end ModelSystem

namespace WitnessControls

open ModelSystem

private def r : Formula 1 := .atom 1 0 (fun _ => .inr 0)

private theorem r_name_free (a : Name) : ¬ r.mentions a := by
  rintro ⟨_, h⟩
  contradiction

private def pureColor (_ : Unit) (_ : Name) : Bool := false
def pureEquality : ModelSystem Unit := UnaryModels.system pureColor

private theorem unit_compact (color : Unit → Name → Bool) : (UnaryModels.system color).JointlyCompact :=
  (UnaryModels.system color).jointCompact_of_finite_alternatives
    (fun _ => ⟨[()], fun v => by cases v; simp [UnaryModels.system]⟩)

private theorem uniformColorSymmetry {W : Type} (color : W → Name → Bool)
    (constant : ∀ w a b, color w a = color w b) : (UnaryModels.system color).I2 :=
  UnaryModels.symmetry_of_pullbacks color
    (fun f _ _ => ⟨id, fun w => ⟨w, rfl⟩, fun w a => constant w a (f a)⟩)

/-- Pure equality over distinct natural numbers meets all hypotheses and remains nontrivial. -/
theorem unaryHomogeneous_not_individualityCollapse :
    pureEquality.Conditions ∧ pureEquality.AlternativesDecide ∧ pureEquality.I2 ∧
      pureEquality.JointlyCompact ∧ (∀ w, pureEquality.UniformWitness w) ∧
      (∀ w, pureEquality.ClosureCE w) ∧ pureEquality.UnaryHomogeneous ∧
      pureEquality.member () (.neg (.equal (.inl 0) (.inl 1))) := by
  have rules := UnaryModels.system_conditions pureColor
  have decisions : pureEquality.AlternativesDecide := fun _ w _ p =>
    UnaryModels.system_decides pureColor w p
  have symmetry := uniformColorSymmetry pureColor (fun _ _ _ => rfl)
  have compact := unit_compact pureColor
  have ufw := pureEquality.jointCompact_implies_uniformWitness rules compact decisions
  exact ⟨rules, decisions, symmetry, compact, ufw,
    fun w => (pureEquality.uniformWitness_iff_closureCE w).mp (ufw w),
    pureEquality.jointCompact_symmetry_implies_unaryHomogeneous rules decisions symmetry compact,
    Nat.zero_ne_one⟩

private def asymmetricColor (_ : Unit) (a : Name) : Bool := a == 0
def asymmetric : ModelSystem Unit := UnaryModels.system asymmetricColor

theorem asymmetric_control :
    asymmetric.Conditions ∧ asymmetric.AlternativesDecide ∧ asymmetric.JointlyCompact ∧
      (∀ w, asymmetric.UniformWitness w) ∧ (∀ w, asymmetric.ClosureCE w) ∧
      ¬ asymmetric.UnaryHomogeneous ∧ ¬ asymmetric.I2 := by
  have rules := UnaryModels.system_conditions asymmetricColor
  have decisions : asymmetric.AlternativesDecide := fun _ v _ p =>
    UnaryModels.system_decides asymmetricColor v p
  have compact := unit_compact asymmetricColor
  have mixed : ¬ asymmetric.UnaryHomogeneous :=
    fun h => h () () trivial r r_name_free 0 1 rfl Bool.noConfusion
  have uniform := asymmetric.jointCompact_implies_uniformWitness rules compact decisions
  exact ⟨rules, decisions, compact, uniform,
    fun w => asymmetric.uniformWitness_implies_closureCE (uniform w),
    mixed, fun sym => mixed
      (asymmetric.jointCompact_symmetry_implies_unaryHomogeneous rules decisions sym compact)⟩

theorem singleton_family_independence :
    WitnessLimit.system.I2 ∧ ¬ WitnessLimit.system.JointlyCompact ∧
      ¬ WitnessLimit.system.UnaryHomogeneous :=
  ⟨WitnessLimit.system_I2,
    fun compact => singletonFamily_not_uniformWitness 0
      (WitnessLimit.system.jointCompact_implies_uniformWitness
        WitnessLimit.system_conditions compact WitnessLimit.system_complete 0),
    fun h => h 0 0 trivial r r_name_free 0 1 rfl Bool.noConfusion⟩

private def allOrNoneColor (w : Bool) (_ : Name) : Bool := w
def allOrNone : ModelSystem Bool := UnaryModels.system allOrNoneColor

theorem allOrNone_control :
    allOrNone.Conditions ∧ allOrNone.AlternativesDecide ∧ allOrNone.I2 ∧
      allOrNone.JointlyCompact ∧ (∀ w, allOrNone.UniformWitness w) ∧
      (∀ w, allOrNone.ClosureCE w) ∧ allOrNone.UnaryHomogeneous ∧
      allOrNone.member true (r.instanceAt 0) ∧ allOrNone.member false (.neg (r.instanceAt 0)) := by
  have rules := UnaryModels.system_conditions allOrNoneColor
  have decisions : allOrNone.AlternativesDecide := fun _ w _ p =>
    UnaryModels.system_decides allOrNoneColor w p
  have symmetry := uniformColorSymmetry allOrNoneColor (fun _ _ _ => rfl)
  have compact : allOrNone.JointlyCompact := allOrNone.jointCompact_of_finite_alternatives
    (fun _ => ⟨[false, true], fun v => by cases v <;> simp [allOrNone, UnaryModels.system]⟩)
  have ufw := allOrNone.jointCompact_implies_uniformWitness rules compact decisions
  exact ⟨rules, decisions, symmetry, compact, ufw,
    fun w => allOrNone.uniformWitness_implies_closureCE (ufw w),
    allOrNone.jointCompact_symmetry_implies_unaryHomogeneous rules decisions symmetry compact,
    rfl, Bool.noConfusion⟩

/-- The pure equality control is homogeneous only for parameter-free templates. -/
theorem named_parameter_control :
    let p : Formula 1 := .equal (.inr 0) (.inl 0)
    pureEquality.member () (p.instanceAt 0) ∧ pureEquality.member () (.neg (p.instanceAt 1)) :=
  ⟨rfl, Nat.one_ne_zero⟩

private theorem name_le_fold {a : Name} {names : List Name} (h : a ∈ names) :
    a ≤ names.foldr Nat.max 0 := by
  induction names with
  | nil => exact (List.not_mem_nil h).elim
  | cons b bs ih =>
    rcases List.mem_cons.mp h with rfl | tail
    · exact Nat.le_max_left _ _
    · exact Nat.le_trans (ih tail) (Nat.le_max_right _ _)

/-- The parity family fails uniform witnessing already for the atomic template. -/
theorem parity_atomic_not_uniform (w : CompleteAlternatives.World) :
    ¬ ∃ names : List Name, ∀ v, CompleteAlternatives.system.alternative w v →
      CompleteAlternatives.system.member v (.ex r) →
      ∃ a ∈ names, CompleteAlternatives.system.member v (r.instanceAt a) := by
  classical
  rintro ⟨names, witnesses⟩
  let cut := names.foldr Nat.max 0 + 1
  let v : CompleteAlternatives.World := {
    color := fun a => if a ∈ names then false else a % 2 == 0
    eventuallyParity := ⟨cut, fun a high => by
      have absent : a ∉ names := fun h =>
        (Nat.not_le_of_lt (Nat.lt_of_lt_of_le (Nat.lt_succ_self _) high)) (name_le_fold h)
      exact ite_eq_right absent⟩ }
  have existsR : CompleteAlternatives.system.member v (.ex r) := by
    change ∃ a : Name, v.color a = true
    let a : Name := 2 * cut
    have above : cut ≤ a := by
      change cut ≤ 2 * cut
      rw [Nat.two_mul]
      exact Nat.le_add_right _ _
    have absent : a ∉ names := fun h =>
      (Nat.not_le_of_lt (Nat.lt_of_lt_of_le (Nat.lt_succ_self _) above)) (name_le_fold h)
    have even : a % 2 = 0 := Nat.mul_mod_right 2 cut
    exact ⟨a, by simp [v, absent, even]⟩
  obtain ⟨a, selected, hasR⟩ := witnesses v trivial existsR
  change v.color a = true at hasR
  simp [v, selected] at hasR

private def rOrExists : Formula 1 :=
  .disj r (.ex (.atom 1 0 (fun _ => .inr 0)))

/-- A quantified disjunct gives a contrasting template with a fixed witness. -/
theorem parity_quantified_disjunction_uniform (w : CompleteAlternatives.World) :
    ∃ names : List Name, ∀ v, CompleteAlternatives.system.alternative w v →
      CompleteAlternatives.system.member v (.ex rOrExists) →
      ∃ a ∈ names, CompleteAlternatives.system.member v (rOrExists.instanceAt a) := by
  refine ⟨[0], fun v _ _ => ⟨0, by simp, Or.inr ?_⟩⟩
  change ∃ a : Name, v.color a = true
  obtain ⟨cut, agrees⟩ := v.eventuallyParity
  let a : Name := 2 * cut
  have above : cut ≤ a := by
    change cut ≤ 2 * cut
    rw [Nat.two_mul]
    exact Nat.le_add_right _ _
  refine ⟨a, ?_⟩
  rw [agrees a above]
  change (a % 2 == 0) = true
  have even : a % 2 = 0 := Nat.mul_mod_right 2 cut
  simp [even]

/-- Free semantic witnesses can be unnamed if the named witness rule is dropped. -/
theorem unnamed_free_witness_control :
    ∃ (denotes : Name → Bool) (predicate : Bool → Prop),
      (∃ individual, predicate individual) ∧
      (∀ a, ¬ predicate (denotes a)) ∧ (∃ individual, ¬ predicate individual) :=
  ⟨fun _ => false, (· = true), ⟨true, rfl⟩, fun _ => Bool.noConfusion, ⟨false, Bool.noConfusion⟩⟩

namespace FiniteNames

-- An independent truth-semantic control with exactly two names and two individuals.
abbrev Sentence := Bool → Prop
private def truth (w : Bool) (s : Sentence) : Prop := s w
private def R (a : Bool) : Sentence := fun w => a = w
private def image (f : Bool → Bool) (s : Sentence) : Sentence :=
  fun w => ∃ v, f v = w ∧ truth v s

theorem compact :
    ∀ T : Sentence → Prop,
      (∀ probes : List Sentence, (∀ p ∈ probes, T p) → ∃ w, ∀ p ∈ probes, truth w p) →
      ∃ w, ∀ p, T p → truth w p := by
  classical
  intro T finite
  apply Classical.byContradiction
  intro none
  have missing (w : Bool) : ∃ p, T p ∧ ¬ truth w p := by
    apply Classical.byContradiction
    intro no
    exact none ⟨w, fun p hp => Classical.byContradiction fun absent => no ⟨p, hp, absent⟩⟩
  obtain ⟨p, hp, absentP⟩ := missing false
  obtain ⟨q, hq, absentQ⟩ := missing true
  obtain ⟨w, holds⟩ := finite [p, q] (by
    intro s hs
    rcases List.mem_cons.mp hs with rfl | rest
    · exact hp
    · exact (List.mem_singleton.mp rest).symm ▸ hq)
  cases w
  · exact absentP (holds _ (by simp))
  · exact absentQ (holds _ (by simp))

theorem finite_name_control :
    (∀ w s, truth w s ∨ ¬ truth w s) ∧
    (∀ w (p : Bool → Sentence), (∃ a, truth w (p a)) →
      ∃ a ∈ ([false, true] : List Bool), truth w (p a)) ∧
    (∀ (f : Bool → Bool), Function.Injective f → Function.Surjective f → ∀ v,
      ∃ w, ∀ s, truth w (image f s) ↔ truth v s) ∧
    truth false (R false) ∧ ¬ truth false (R true) := by
  refine ⟨fun _ _ => Classical.em _, ?_, ?_, rfl, Bool.noConfusion⟩
  · rintro w p ⟨a, holds⟩
    exact ⟨a, by cases a <;> simp, holds⟩
  · intro f inj _ v
    refine ⟨f v, fun s => ?_⟩
    constructor
    · rintro ⟨u, eq, holds⟩
      exact inj eq ▸ holds
    · intro holds
      exact ⟨v, rfl, holds⟩

theorem closure_preserves_witnesses (T : Sentence → Prop)
    (closed : ∀ probes : List Sentence, ∃ v, ∀ p ∈ probes, truth v p ↔ T p)
    (p : Bool → Sentence)
    (existential : T (fun v => ∃ b, truth v (p b))) :
    ∃ b, T (p b) := by
  let existsP : Sentence := fun v => ∃ b, truth v (p b)
  obtain ⟨v, agrees⟩ := closed [existsP, p false, p true]
  obtain ⟨b, holds⟩ := (agrees existsP (by simp)).mpr existential
  exact ⟨b, (agrees (p b) (by cases b <;> simp)).mp holds⟩

end FiniteNames

end WitnessControls
end Kant.KroyModelSet
