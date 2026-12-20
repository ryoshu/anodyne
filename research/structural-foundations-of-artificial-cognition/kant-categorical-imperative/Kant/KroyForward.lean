import Kant.KroyIndividuality
import Kant.KroyJointPermissions

namespace Kant.KroyModelSet.Forward

private def atom (a : Name) : Formula 0 := .atom 1 0 (fun _ => .inl a)

private def marker (a : Name) : Formula 0 := .atom 1 1 (fun _ => .inl a)

private def universalPermission : Formula 0 :=
  .all ((Formula.atom 1 0 (fun _ => .inr 0)).permission)

inductive World where
  | root
  | allAtoms
  | pair
  | renamedPair

private inductive Member (enabled : Bool) : World → Formula 0 → Prop where
  | permit (a : Name) : enabled = true → Member enabled .root (atom a).permission
  | generalized : enabled = true → Member enabled .root universalPermission
  | all (a : Name) : Member enabled .allAtoms (atom a)
  | pair (a : Name) : a = 0 ∨ a = 1 → Member enabled .pair (atom a)
  | marker : Member enabled .pair (marker 2)
  | renamedPair (a : Name) : a = 0 ∨ a = 2 → Member enabled .renamedPair (atom a)
  | renamedMarker : Member enabled .renamedPair (marker 1)

def partialSystem (enabled : Bool) : ModelSystem World where
  member := Member enabled
  alternative
    | .root, .allAtoms | .root, .pair => True
    | _, _ => False

theorem partial_conditions (enabled : Bool) : (partialSystem enabled).Conditions := by
  constructor
  · intro w p hp denied
    cases denied
  · intro w p h
    cases h
  · intro w p q h
    cases h
  · intro w p q h
    cases h
  · intro w p q h
    cases h
  · intro w p q h
    cases h
  · intro w v p h access
    cases h
  · intro w p h
    cases h
  · intro w p h
    cases h with
    | permit a on => exact ⟨.allAtoms, trivial, .all a⟩
  · intro w p h
    cases h
  · intro w v p h access
    cases h
  · intro w v p h access
    cases h
  · intro w p a h
    cases h with
    | generalized on => exact .permit a on
  · intro w p h
    cases h
  · intro w p h
    cases h
  · intro w p h
    cases h
  · intro w a b p q h same hp
    cases h
  · intro w a h
    cases h

theorem partial_I1 (enabled : Bool) : (partialSystem enabled).I1 := by
  intro w p name occurs h
  cases h with
  | permit a on =>
    obtain ⟨_, same⟩ := occurs
    have eq : a = name := Sum.inl.inj same
    subst name
    have generalizes : Formula.all ((atom a).abstract a).permission = universalPermission := by
      simp [atom, universalPermission, Formula.abstract, Formula.mapTerms]
    rw [generalizes]
    exact .generalized on

private theorem atom_injective : Function.Injective atom := by
  intro a b h
  have same : (fun _ : Fin 1 => (Sum.inl a : Term 0)) = fun _ => Sum.inl b :=
    eq_of_heq (Formula.atom.inj h).2.2
  exact Sum.inl.inj (congrFun same 0)

private abbrev swap := Formula.swapNames 1 2

private theorem swap_injective : Function.Injective swap := fun {a b} same =>
  (Formula.swapNames_involutive 1 2 a).symm.trans
    ((congrArg swap same).trans (Formula.swapNames_involutive 1 2 b))

private theorem swap_surjective : Function.Surjective swap :=
  fun a => ⟨swap a, Formula.swapNames_involutive 1 2 a⟩

/-- The renamed candidate is present as a model set, with no incoming edge from the root. -/
theorem partial_image_present (enabled : Bool) (p : Formula 0) :
    (partialSystem enabled).member .renamedPair p ↔ (partialSystem enabled).Renamed .pair swap p := by
  constructor
  · intro hp
    cases hp with
    | renamedPair a present =>
      rcases present with rfl | rfl
      · exact ⟨atom 0, .pair 0 (Or.inl rfl), rfl⟩
      · exact ⟨atom 1, .pair 1 (Or.inr rfl), rfl⟩
    | renamedMarker => exact ⟨marker 2, .marker, rfl⟩
  · rintro ⟨q, hq, rfl⟩
    cases hq with
    | pair a present =>
      rcases present with rfl | rfl
      · exact .renamedPair 0 (Or.inl rfl)
      · exact .renamedPair 2 (Or.inr rfl)
    | marker => exact .renamedMarker

private theorem pair_members {enabled : Bool} {p : Formula 0}
    (h : (partialSystem enabled).member .pair p) :
    (∃ a, p = atom a ∧ (a = 0 ∨ a = 1)) ∨ p = marker 2 := by
  cases h with
  | pair a present => exact Or.inl ⟨a, rfl, present⟩
  | marker => exact Or.inr rfl

theorem swap_within_pair_support (enabled : Bool) :
    (∃ p, (partialSystem enabled).member .pair p ∧ p.mentions 1) ∧
      (∃ p, (partialSystem enabled).member .pair p ∧ p.mentions 2) :=
  ⟨⟨atom 1, .pair 1 (Or.inr rfl), ⟨0, rfl⟩⟩, ⟨marker 2, .marker, ⟨0, rfl⟩⟩⟩

theorem partial_not_I2 (enabled : Bool) : ¬ (partialSystem enabled).I2 := by
  intro closed
  obtain ⟨v, access, image⟩ := closed .root .pair trivial swap swap_injective swap_surjective
  have second : (partialSystem enabled).member v (atom 2) :=
    (image (atom 2)).mpr ⟨atom 1, .pair 1 (Or.inr rfl), rfl⟩
  cases v with
  | root | renamedPair => exact access.elim
  | pair =>
    rcases pair_members second with ⟨a, same, present⟩ | impossible
    · have eq : a = 2 := (atom_injective same).symm
      subst a
      exact present.elim (by decide) (by decide)
    · exact Nat.zero_ne_one (Formula.atom.inj impossible).2.1
  | allAtoms =>
    obtain ⟨q, hq, same⟩ := (image (atom 1)).mp (.all 1)
    cases hq with
    | pair a present =>
      rcases present with rfl | rfl
      · exact (by decide : (0 : Name) ≠ 1) (atom_injective same)
      · exact (by decide : (2 : Name) ≠ 1) (atom_injective same)
    | marker => exact Nat.one_ne_zero (Formula.atom.inj same).2.1

theorem vacuous_counterexample :
    (partialSystem false).Conditions ∧ (partialSystem false).I1 ∧ ¬ (partialSystem false).I2 ∧
      (∀ w p, ¬ (partialSystem false).member w (Formula.permission p)) := by
  refine ⟨partial_conditions false, partial_I1 false, partial_not_I2 false, ?_⟩
  intro w p h
  cases h with
  | permit _ on => contradiction

theorem nonvacuous_counterexample :
    (partialSystem true).Conditions ∧ (partialSystem true).I1 ∧ ¬ (partialSystem true).I2 ∧
      ∃ p : Formula 0, p.mentions 0 ∧ (partialSystem true).member .root p.permission :=
  ⟨partial_conditions true, partial_I1 true, partial_not_I2 true,
    atom 0, ⟨0, rfl⟩, .permit 0 rfl⟩

/-- The candidate meets all three obligation checks from pp. 219–220. -/
theorem obligation_checks_without_edge (enabled : Bool) :
    (∀ p, (partialSystem enabled).member .root (Formula.obligation p) →
      (partialSystem enabled).member .renamedPair (Formula.obligation p) ∧
      (partialSystem enabled).member .renamedPair p) ∧
    (∀ p, (partialSystem enabled).member .renamedPair (Formula.obligation p) →
      (partialSystem enabled).member .renamedPair p) ∧
    ¬ (partialSystem enabled).alternative .root .renamedPair := by
  refine ⟨?_, ?_, id⟩
  · intro p h
    cases h
  · intro p h
    cases h

def nameEquality (a b : Name) : Formula 0 := .equal (.inl a) (.inl b)

section Complete

variable {W : Type} (S : ModelSystem W)

def DecidesInequalityPermission (v : W) (a b : Name) : Prop :=
  S.member v (Individuality.unequal a b).permission ∨
    S.member v (.neg (Individuality.unequal a b).permission)

/-- A decision at either endpoint of an edge is enough to force equality at the target. -/
theorem accessible_equality (rules : S.Conditions) (i1 : S.I1)
    {w v : W} (access : S.alternative w v) (a b : Name)
    (decision : DecidesInequalityPermission S w a b ∨
      DecidesInequalityPermission S v a b) :
    S.member v (nameEquality a b) := by
  apply rules.doubleNegation v (nameEquality a b)
  cases decision with
  | inl decides =>
    have denied := Individuality.denies_inequality_of_decision S rules i1 w a b decides
    exact rules.obligationAtAlternative w v (Individuality.unequal a b).neg
      (rules.negPermission w (Individuality.unequal a b) denied) access
  | inr decides =>
    have denied := Individuality.denies_inequality_of_decision S rules i1 v a b decides
    exact rules.obligationFulfilled v w (Individuality.unequal a b).neg
      (rules.negPermission v (Individuality.unequal a b) denied) access

private theorem replace_idempotent (p : Formula 0) (a b : Name) :
    (p.replace a b).replace a b = p.replace a b := by
  unfold Formula.replace
  rw [Formula.rename_comp]
  apply congrArg p.rename
  funext x
  by_cases h : x = a
  · subst x
    by_cases eq : b = a <;> simp [eq]
  · simp [h]

private theorem rename_preserves_membership (rules : S.Conditions) (v : W)
    (identities : ∀ a b, S.member v (nameEquality a b)) (p : Formula 0)
    (f : Name → Name) (injective : Function.Injective f) (member : S.member v p) :
    S.member v (p.rename f) := by
  let single : ModelSystem Unit :=
    { member := fun _ q => S.member v q, alternative := fun _ _ => True }
  have fresh : single.FreshJointPermissionTransport := by
    rintro _ claims a b _ ⟨_, _, holds⟩
    refine ⟨(), trivial, ?_⟩
    intro q hq
    obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hq
    exact rules.identitySubstitution v a b r (r.replace a b) (identities a b)
      (replace_idempotent r a b).symm (holds r hr)
  obtain ⟨_, _, holds⟩ := single.freshJoint_transports_renaming fresh () [p] f injective
    ⟨(), trivial, fun q hq => (List.mem_singleton.mp hq).symm ▸ member⟩
  exact holds (p.rename f) (by simp)

theorem I1_implies_I2_of_permission_decisions (rules : S.Conditions) (i1 : S.I1)
    (decides : ∀ w v, S.alternative w v → ∀ a b,
      DecidesInequalityPermission S w a b ∨ DecidesInequalityPermission S v a b) : S.I2 := by
  intro w v access f inj surj
  have equalities (a b : Name) := accessible_equality S rules i1 access a b
    (decides w v access a b)
  let inverse : Name → Name := fun a => Classical.choose (surj a)
  have rightInverse (a : Name) : f (inverse a) = a := Classical.choose_spec (surj a)
  have inverseInj : Function.Injective inverse := fun {a b} h =>
    (rightInverse a).symm.trans ((congrArg f h).trans (rightInverse b))
  refine ⟨v, access, fun p => ?_⟩
  constructor
  · intro hp
    exact ⟨p.rename inverse, rename_preserves_membership S rules v equalities p inverse inverseInj hp,
      p.rename_inverse f inverse rightInverse⟩
  · rintro ⟨p, hp, rfl⟩
    exact rename_preserves_membership S rules v equalities p f inj hp

theorem I1_implies_I2_of_complete_alternatives (rules : S.Conditions) (i1 : S.I1)
    (decides : S.AlternativesDecide) : S.I2 :=
  I1_implies_I2_of_permission_decisions S rules i1
    (fun w v access a b => Or.inr (decides w v access (Individuality.unequal a b).permission))

theorem I1_implies_I2_of_complete_sources (rules : S.Conditions) (i1 : S.I1)
    (decides : ∀ w v, S.alternative w v → ∀ p, S.member w p ∨ S.member w (.neg p)) : S.I2 :=
  I1_implies_I2_of_permission_decisions S rules i1
    (fun w v access a b => Or.inl (decides w v access (Individuality.unequal a b).permission))

end Complete

end Kant.KroyModelSet.Forward
