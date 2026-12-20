import Kant.KroyJointPermissions

namespace Kant.KroyModelSet.Freshness

inductive World where
  | root
  | single (name : Name)
  | pair

private def atomAt (name : Name) : Formula 0 :=
  .atom 1 0 (fun _ => .inl name)

private def atomMember (allowed : Name → Prop) : Formula 0 → Prop
  | .atom 1 0 args => ∃ name, args 0 = .inl name ∧ allowed name
  | _ => False

private theorem atomAt_member (allowed : Name → Prop) (name : Name) :
    atomMember allowed (atomAt name) ↔ allowed name := by
  change (∃ a, Sum.inl name = (Sum.inl a : Term 0) ∧ allowed a) ↔ allowed name
  simp

private theorem atomMember_iff (allowed : Name → Prop) (p : Formula 0) :
    atomMember allowed p ↔ ∃ a, p = atomAt a ∧ allowed a := by
  constructor
  · intro h
    cases p <;> try exact h.elim
    case atom arity symbol args =>
      cases arity with
      | zero => exact h.elim
      | succ arity =>
        cases arity with
        | succ _ => exact h.elim
        | zero =>
          cases symbol with
          | succ _ => exact h.elim
          | zero =>
            obtain ⟨a, same, ha⟩ := h
            refine ⟨a, ?_, ha⟩
            have allArgs : args = fun _ => (Sum.inl a : Term 0) := by
              funext i
              have : i = (0 : Fin 1) := by apply Fin.ext; omega
              exact this ▸ same
            rw [allArgs]
            rfl
  · rintro ⟨a, rfl, ha⟩
    exact (atomAt_member allowed a).mpr ha

private def advertisedPermission (allowed : Name → Prop) : Formula 0 → Prop
  | .diamond .deontic p => atomMember allowed p
  | _ => False

private def system (advertised : Name → Prop) (includePair : Bool) : ModelSystem World where
  member
    | .root, p => advertisedPermission advertised p
    | .single a, p => atomMember (· = a) p
    | .pair, p => atomMember (fun a => a = 0 ∨ a = 1) p
  alternative
    | .root, .single _ => True
    | .root, .pair => includePair = true
    | _, _ => False

private theorem atomAt_injective : Function.Injective atomAt := by
  intro a b same
  have h := (atomAt_member (· = a) a).mpr rfl
  rw [same] at h
  exact ((atomAt_member (· = a) b).mp h).symm

private theorem sparse_conditions {W : Type} (S : ModelSystem W)
    (onlyAtoms : ∀ w p, S.member w p →
      (∃ a, p = atomAt a) ∨ (∃ a, p = (atomAt a).permission))
    (witness : ∀ w (p : Formula 0), S.member w p.permission → S.Possible w p) :
    S.Conditions where
  consistent w _ _ h := by rcases onlyAtoms w _ h with ⟨_, ⟨⟩⟩ | ⟨_, ⟨⟩⟩
  doubleNegation w _ h := by rcases onlyAtoms w _ h with ⟨_, ⟨⟩⟩ | ⟨_, ⟨⟩⟩
  disjunction w _ _ h := by rcases onlyAtoms w _ h with ⟨_, ⟨⟩⟩ | ⟨_, ⟨⟩⟩
  negDisjunction w _ _ h := by rcases onlyAtoms w _ h with ⟨_, ⟨⟩⟩ | ⟨_, ⟨⟩⟩
  conjunction w _ _ h := by rcases onlyAtoms w _ h with ⟨_, ⟨⟩⟩ | ⟨_, ⟨⟩⟩
  negConjunction w _ _ h := by rcases onlyAtoms w _ h with ⟨_, ⟨⟩⟩ | ⟨_, ⟨⟩⟩
  obligationAtAlternative w _ _ h _ := by rcases onlyAtoms w _ h with ⟨_, ⟨⟩⟩ | ⟨_, ⟨⟩⟩
  negObligation w _ h := by rcases onlyAtoms w _ h with ⟨_, ⟨⟩⟩ | ⟨_, ⟨⟩⟩
  permissionWitness := witness
  negPermission w _ h := by rcases onlyAtoms w _ h with ⟨_, ⟨⟩⟩ | ⟨_, ⟨⟩⟩
  obligationPersists w _ _ h _ := by rcases onlyAtoms w _ h with ⟨_, ⟨⟩⟩ | ⟨_, ⟨⟩⟩
  obligationFulfilled w _ _ h _ := by rcases onlyAtoms w _ h with ⟨_, ⟨⟩⟩ | ⟨_, ⟨⟩⟩
  universalInstance w _ _ h := by rcases onlyAtoms w _ h with ⟨_, ⟨⟩⟩ | ⟨_, ⟨⟩⟩
  negUniversal w _ h := by rcases onlyAtoms w _ h with ⟨_, ⟨⟩⟩ | ⟨_, ⟨⟩⟩
  existentialWitness w _ h := by rcases onlyAtoms w _ h with ⟨_, ⟨⟩⟩ | ⟨_, ⟨⟩⟩
  negExistential w _ h := by rcases onlyAtoms w _ h with ⟨_, ⟨⟩⟩ | ⟨_, ⟨⟩⟩
  identitySubstitution w _ _ _ _ h _ _ := by rcases onlyAtoms w _ h with ⟨_, ⟨⟩⟩ | ⟨_, ⟨⟩⟩
  selfIdentity w _ h := by rcases onlyAtoms w _ h with ⟨_, ⟨⟩⟩ | ⟨_, ⟨⟩⟩

private theorem advertisedPermission_iff (allowed : Name → Prop) (p : Formula 0) :
    advertisedPermission allowed p ↔ ∃ a, p = (atomAt a).permission ∧ allowed a := by
  constructor
  · intro h
    cases p <;> try exact h.elim
    case diamond modality p =>
      cases modality <;> try exact h.elim
      obtain ⟨a, rfl, ha⟩ := (atomMember_iff allowed p).mp h
      exact ⟨a, rfl, ha⟩
  · rintro ⟨a, rfl, ha⟩
    exact (atomAt_member allowed a).mpr ha

private theorem system_conditions (advertised : Name → Prop) (includePair : Bool) :
    (system advertised includePair).Conditions := by
  apply sparse_conditions
  · intro w p h
    cases w with
    | root =>
      obtain ⟨a, eq, _⟩ := (advertisedPermission_iff advertised p).mp h
      exact Or.inr ⟨a, eq⟩
    | single name =>
      obtain ⟨a, eq, _⟩ := (atomMember_iff (· = name) p).mp h
      exact Or.inl ⟨a, eq⟩
    | pair =>
      obtain ⟨a, eq, _⟩ := (atomMember_iff (fun a => a = 0 ∨ a = 1) p).mp h
      exact Or.inl ⟨a, eq⟩
  · intro w p h
    cases w with
    | root =>
      obtain ⟨name, rfl, _⟩ := (atomMember_iff advertised p).mp h
      exact ⟨.single name, trivial, (atomAt_member (· = name) name).mpr rfl⟩
    | single _ | pair => exact h.elim

private theorem atomAt_rename (f : Name → Name) (a : Name) :
    (atomAt a).rename f = atomAt (f a) := rfl

private theorem everyAtom_freshI1 (includePair : Bool) :
    (system (fun _ => True) includePair).FreshI1 := by
  intro w p a b _ _ h
  cases w with
  | root =>
    change atomMember (fun _ => True) p at h
    obtain ⟨name, rfl, _⟩ := (atomMember_iff _ p).mp h
    change atomMember (fun _ => True) ((atomAt name).replace a b)
    rw [Formula.replace, atomAt_rename]
    exact (atomAt_member _ _).mpr trivial
  | single _ | pair => exact h.elim

private theorem everyAtom_freshPossible :
    (system (fun _ => True) true).FreshPossible := by
  rintro w p a b _ _ ⟨v, access, hp⟩
  cases w with
  | root =>
    have atom : ∃ name, p = atomAt name := by
      cases v with
      | root => exact access.elim
      | single name =>
        obtain ⟨a, eq, _⟩ := (atomMember_iff (· = name) p).mp hp
        exact ⟨a, eq⟩
      | pair =>
        obtain ⟨a, eq, _⟩ := (atomMember_iff (fun a => a = 0 ∨ a = 1) p).mp hp
        exact ⟨a, eq⟩
    obtain ⟨name, rfl⟩ := atom
    let target := if name = a then b else name
    refine ⟨.single target, trivial, ?_⟩
    change atomMember (· = target) ((atomAt name).replace a b)
    rw [Formula.replace, atomAt_rename]
    exact (atomAt_member _ _).mpr rfl
  | single _ | pair => exact access.elim

private theorem everyAtomPair_not_I2 :
    ¬ (system (fun _ => True) true).I2 := by
  intro closed
  let swap := Formula.swapNames 1 2
  have inv : ∀ x, swap (swap x) = x := Formula.swapNames_involutive 1 2
  have injective : Function.Injective swap :=
    fun {x y} same => (inv x).symm.trans ((congrArg swap same).trans (inv y))
  obtain ⟨u, access, image⟩ := closed .root .pair rfl swap injective (fun x => ⟨swap x, inv x⟩)
  have zero := (image (atomAt 0)).mpr ⟨atomAt 0, ⟨0, rfl, Or.inl rfl⟩, rfl⟩
  have two := (image (atomAt 2)).mpr ⟨atomAt 1, ⟨1, rfl, Or.inr rfl⟩, rfl⟩
  cases u with
  | root => exact access.elim
  | single name =>
    have h0 := (atomAt_member (· = name) 0).mp zero
    have h2 := (atomAt_member (· = name) 2).mp two
    exact (by decide : (0 : Name) ≠ 2) (h0.trans h2.symm)
  | pair =>
    have h := (atomAt_member (fun a => a = 0 ∨ a = 1) 2).mp two
    exact h.elim (by decide : (2 : Name) ≠ 0) (by decide : (2 : Name) ≠ 1)

/-- Both fresh transport principles can hold even though an entire alternative has no renamed image. -/
theorem freshTransport_does_not_imply_I2 :
    ∃ S : ModelSystem World, S.Conditions ∧ S.FreshPossible ∧ S.FreshI1 ∧ ¬ S.I2 :=
  ⟨system (fun _ => True) true, system_conditions _ _, everyAtom_freshPossible,
    everyAtom_freshI1 true, everyAtomPair_not_I2⟩

private theorem singles_I2 (advertised : Name → Prop) : (system advertised false).I2 := by
  intro w v access f _ _
  cases w with
  | root =>
    cases v with
    | root => exact access.elim
    | pair => contradiction
    | single a =>
      refine ⟨.single (f a), trivial, fun p => ?_⟩
      change atomMember (· = f a) p ↔ ∃ q, atomMember (· = a) q ∧ q.rename f = p
      constructor
      · intro h
        obtain ⟨b, same, eq⟩ := (atomMember_iff _ p).mp h
        subst b
        exact ⟨atomAt a, (atomAt_member _ _).mpr rfl, (atomAt_rename f a).trans same.symm⟩
      · rintro ⟨q, hq, rfl⟩
        obtain ⟨b, rfl, rfl⟩ := (atomMember_iff _ q).mp hq
        rw [atomAt_rename]
        exact (atomAt_member _ _).mpr rfl
  | single _ | pair => exact access.elim

/-- The printed conditions only require witnesses for permissions that are already members. -/
theorem I2_does_not_imply_membership_freshI1 :
    ∃ S : ModelSystem World, S.Conditions ∧ S.I2 ∧ ¬ S.FreshI1 := by
  let S := system (· = 0) false
  refine ⟨S, system_conditions _ _, singles_I2 _, ?_⟩
  intro freshI1
  have occurs : (atomAt 0).mentions 0 := ⟨0, rfl⟩
  have fresh : ¬ (atomAt 0).mentions 1 := by
    rintro ⟨_, h⟩
    cases h
  have original : S.member .root (atomAt 0).permission := ⟨0, rfl, rfl⟩
  have result := freshI1 .root (atomAt 0) 0 1 occurs fresh original
  exact (by decide : (1 : Name) ≠ 0) ((atomAt_member (· = 0) 1).mp result)

inductive LimitWorld where
  | root
  | bounded (cutoff : Nat) (profile : Name → Prop)
  | even
  | allAtoms

private def evenName (name : Name) : Prop := ∃ k, name = 2 * k

private theorem one_not_even : ¬ evenName 1 := by
  rintro ⟨k, hk⟩
  cases k with
  | zero => exact Nat.one_ne_zero hk
  | succ k =>
    change 1 = 2 * (k + 1) at hk
    rw [Nat.mul_succ] at hk
    omega

/-- All finite sets of unary atoms, the even-name set, and the all-atoms set. -/
private def atomicAlternatives : ModelSystem LimitWorld where
  member
    | .root, p => advertisedPermission (fun _ => True) p
    | .bounded cutoff profile, p => atomMember (fun a => a < cutoff ∧ profile a) p
    | .even, p => atomMember evenName p
    | .allAtoms, p => atomMember (fun _ => True) p
  alternative
    | .root, .bounded _ _ | .root, .even | .root, .allAtoms => True
    | _, _ => False

private theorem atomicAlternatives_conditions : atomicAlternatives.Conditions := by
  apply sparse_conditions
  · intro w p h
    cases w with
    | root =>
      obtain ⟨a, eq, _⟩ := (advertisedPermission_iff (fun _ => True) p).mp h
      exact Or.inr ⟨a, eq⟩
    | bounded cutoff profile =>
      obtain ⟨a, eq, _⟩ := (atomMember_iff (fun a => a < cutoff ∧ profile a) p).mp h
      exact Or.inl ⟨a, eq⟩
    | even =>
      obtain ⟨a, eq, _⟩ := (atomMember_iff evenName p).mp h
      exact Or.inl ⟨a, eq⟩
    | allAtoms =>
      obtain ⟨a, eq, _⟩ := (atomMember_iff (fun _ => True) p).mp h
      exact Or.inl ⟨a, eq⟩
  · intro w p h
    cases w with
    | root =>
      obtain ⟨a, rfl, _⟩ := (atomMember_iff (fun _ => True) p).mp h
      refine ⟨.bounded (a + 1) (· = a), trivial, ?_⟩
      exact (atomAt_member (fun b => b < a + 1 ∧ b = a) a).mpr ⟨Nat.lt_succ_self a, rfl⟩
    | bounded _ _ | even | allAtoms => exact h.elim

private theorem probes_bounded (probes : List (Formula 0)) :
    ∃ cutoff, ∀ a, atomAt a ∈ probes → a < cutoff := by
  classical
  induction probes with
  | nil => exact ⟨0, fun _ h => (List.not_mem_nil h).elim⟩
  | cons p ps ih =>
    obtain ⟨cutoff, bounded⟩ := ih
    by_cases h : ∃ a, p = atomAt a
    · obtain ⟨a, rfl⟩ := h
      refine ⟨max (a + 1) cutoff, fun b hb => ?_⟩
      rcases List.mem_cons.mp hb with eq | tail
      · rw [atomAt_injective eq]
        exact Nat.lt_of_lt_of_le (Nat.lt_succ_self a) (Nat.le_max_left _ _)
      · exact Nat.lt_of_lt_of_le (bounded b tail) (Nat.le_max_right _ _)
    · refine ⟨cutoff, fun b hb => bounded b ?_⟩
      exact (List.mem_cons.mp hb).resolve_left (fun eq => h ⟨b, eq.symm⟩)

private theorem accessible_members_are_atoms {w v : LimitWorld}
    (access : atomicAlternatives.alternative w v) {p : Formula 0}
    (hp : atomicAlternatives.member v p) : ∃ a, p = atomAt a := by
  cases w with
  | root =>
    cases v with
    | root => exact access.elim
    | bounded cutoff profile =>
      obtain ⟨a, eq, _⟩ := (atomMember_iff (fun a => a < cutoff ∧ profile a) p).mp hp
      exact ⟨a, eq⟩
    | even =>
      obtain ⟨a, eq, _⟩ := (atomMember_iff evenName p).mp hp
      exact ⟨a, eq⟩
    | allAtoms =>
      obtain ⟨a, eq, _⟩ := (atomMember_iff (fun _ => True) p).mp hp
      exact ⟨a, eq⟩
  | bounded _ _ | even | allAtoms => exact access.elim

private theorem atomicAlternatives_compact : atomicAlternatives.JointlyCompact := by
  intro w theory finitelyPossible
  have nonempty := finitelyPossible [] (by simp)
  cases w with
  | root =>
    refine ⟨.allAtoms, trivial, fun p hp => ?_⟩
    obtain ⟨v, access, holds⟩ := finitelyPossible [p] (by
      intro q hq
      simpa [List.mem_singleton.mp hq] using hp)
    obtain ⟨a, rfl⟩ := accessible_members_are_atoms access (holds p (by simp))
    exact (atomAt_member (fun _ => True) a).mpr trivial
  | bounded _ _ | even | allAtoms =>
    obtain ⟨_, access, _⟩ := nonempty
    exact access.elim

private theorem atomicAlternatives_patterns : atomicAlternatives.FinitePatternTransport := by
  intro w v access f _ _ probes
  cases w with
  | root =>
    obtain ⟨cutoff, bounded⟩ := probes_bounded probes
    let profile := fun a => atomicAlternatives.Renamed v f (atomAt a)
    refine ⟨.bounded cutoff profile, trivial, fun p hp => ?_⟩
    change atomMember (fun a => a < cutoff ∧ profile a) p ↔ atomicAlternatives.Renamed v f p
    constructor
    · intro h
      obtain ⟨a, rfl, _, included⟩ := (atomMember_iff _ p).mp h
      exact included
    · rintro ⟨q, hq, rfl⟩
      obtain ⟨a, rfl⟩ := accessible_members_are_atoms access hq
      rw [atomAt_rename] at hp ⊢
      exact (atomAt_member _ _).mpr ⟨bounded (f a) hp, ⟨atomAt a, hq, rfl⟩⟩
  | bounded _ _ | even | allAtoms => exact access.elim

private theorem atomicAlternatives_not_I2 : ¬ atomicAlternatives.I2 := by
  intro closed
  let swap := Formula.swapNames 0 1
  have inv : ∀ x, swap (swap x) = x := Formula.swapNames_involutive 0 1
  have injective : Function.Injective swap :=
    fun {x y} same => (inv x).symm.trans ((congrArg swap same).trans (inv y))
  obtain ⟨u, access, image⟩ := closed .root .even trivial swap injective
    (fun x => ⟨swap x, inv x⟩)
  cases u with
  | root => exact access.elim
  | even =>
    have one : atomMember evenName (atomAt 1) := (image (atomAt 1)).mpr
      ⟨atomAt 0, (atomAt_member evenName 0).mpr ⟨0, rfl⟩, rfl⟩
    exact one_not_even ((atomAt_member evenName 1).mp one)
  | allAtoms =>
    have zero : atomicAlternatives.member .allAtoms (atomAt 0) :=
      (atomAt_member (fun _ => True) 0).mpr trivial
    obtain ⟨q, hq, renamed⟩ := (image (atomAt 0)).mp zero
    obtain ⟨a, rfl, even⟩ := (atomMember_iff evenName q).mp hq
    rw [atomAt_rename] at renamed
    have eq : swap a = 0 := atomAt_injective renamed
    have one : a = 1 := (inv a).symm.trans (congrArg swap eq)
    exact one_not_even (one ▸ even)
  | bounded cutoff profile =>
    let a := 2 * (cutoff + 1)
    have h0 : a ≠ 0 := by dsimp [a]; omega
    have h1 : a ≠ 1 := by dsimp [a]; omega
    have fixed : (atomAt a).rename swap = atomAt a := by
      rw [atomAt_rename]
      simp [swap, Formula.swapNames, h0, h1]
    have ha : atomMember (fun n => n < cutoff ∧ profile n) (atomAt a) :=
      (image (atomAt a)).mpr ⟨atomAt a, (atomAt_member evenName a).mpr ⟨cutoff + 1, rfl⟩, fixed⟩
    have lt := ((atomAt_member (fun n => n < cutoff ∧ profile n) a).mp ha).1
    change 2 * (cutoff + 1) < cutoff at lt
    omega

/-- Even exact finite patterns and positive compactness cannot force an exact renamed alternative. -/
theorem finite_patterns_do_not_imply_I2 :
    ∃ S : ModelSystem LimitWorld, S.Conditions ∧ S.FinitePatternTransport ∧
      S.JointPermissionTransport ∧ S.FreshJointPermissionTransport ∧ S.JointlyCompact ∧ ¬ S.I2 := by
  have joint := atomicAlternatives.finitePatternTransport_implies_joint atomicAlternatives_patterns
  exact ⟨atomicAlternatives, atomicAlternatives_conditions, atomicAlternatives_patterns, joint,
    atomicAlternatives.jointTransport_implies_freshJoint joint, atomicAlternatives_compact,
    atomicAlternatives_not_I2⟩

end Kant.KroyModelSet.Freshness
