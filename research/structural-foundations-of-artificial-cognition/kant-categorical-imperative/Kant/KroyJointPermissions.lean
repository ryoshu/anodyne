import Kant.KroyModelSet

namespace Kant.KroyModelSet.ModelSystem

variable {World : Type} (S : ModelSystem World)

def Renamed (v : World) (f : Name → Name) (p : Formula 0) : Prop :=
  ∃ q, S.member v q ∧ q.rename f = p

def JointlyPossible (w : World) (claims : List (Formula 0)) : Prop :=
  ∃ u, S.alternative w u ∧ ∀ p ∈ claims, S.member u p

/-- Every finite collection from a renamed alternative has a common witness. -/
def JointPermissionTransport : Prop :=
  ∀ w v, S.alternative w v → ∀ f : Name → Name, Function.Injective f → Function.Surjective f →
    ∀ claims, (∀ p ∈ claims, S.Renamed v f p) → S.JointlyPossible w claims

/-- The same fresh substitution is made throughout the finite list of claims. -/
def FreshJointPermissionTransport : Prop :=
  ∀ w claims a b, (∀ p ∈ claims, ¬ p.mentions b) → S.JointlyPossible w claims →
    S.JointlyPossible w (claims.map fun p => p.replace a b)

def AgreesOn (u : World) (theory : Formula 0 → Prop) (probes : List (Formula 0)) : Prop :=
  ∀ p ∈ probes, S.member u p ↔ theory p

/-- Match both membership and nonmembership on each finite list of probes. -/
def FinitePatternTransport : Prop :=
  ∀ w v, S.alternative w v → ∀ f : Name → Name, Function.Injective f → Function.Surjective f →
    ∀ probes, ∃ u, S.alternative w u ∧ S.AgreesOn u (S.Renamed v f) probes

/-- If the alternatives at a world approximate a theory on every finite list,
the theory itself occurs as an alternative there. -/
def PatternClosed : Prop :=
  ∀ w theory, (∀ probes, ∃ u, S.alternative w u ∧ S.AgreesOn u theory probes) →
    ∃ u, S.alternative w u ∧ ∀ p, S.member u p ↔ theory p

/-- Every finitely jointly possible theory is contained in some alternative. -/
def JointlyCompact : Prop :=
  ∀ w (theory : Formula 0 → Prop),
    (∀ claims, (∀ p ∈ claims, theory p) → S.JointlyPossible w claims) →
    ∃ u, S.alternative w u ∧ ∀ p, theory p → S.member u p

def AlternativesDecide : Prop :=
  ∀ w v, S.alternative w v → ∀ p, S.member v p ∨ S.member v (.neg p)

private theorem member_conjunction_iff (rules : S.Conditions) (decides : S.AlternativesDecide)
    {w v : World} (access : S.alternative w v) (p q : Formula 0) :
    S.member v (.conj p q) ↔ S.member v p ∧ S.member v q := by
  refine ⟨rules.conjunction v p q, ?_⟩
  rintro ⟨hp, hq⟩
  cases decides w v access (.conj p q) with
  | inl together => exact together
  | inr denied =>
    rcases rules.negConjunction v p q denied with notP | notQ
    · exact (rules.consistent v p hp notP).elim
    · exact (rules.consistent v q hq notQ).elim

private def conjoin : Formula 0 → List (Formula 0) → Formula 0
  | p, [] => p
  | p, q :: qs => .conj p (conjoin q qs)

private theorem member_conjoin_iff (rules : S.Conditions) (decides : S.AlternativesDecide)
    {w v : World} (access : S.alternative w v) (head : Formula 0) (tail : List (Formula 0)) :
    S.member v (conjoin head tail) ↔ ∀ p ∈ head :: tail, S.member v p := by
  induction tail generalizing head with
  | nil => simp [conjoin]
  | cons p ps ih => rw [conjoin, S.member_conjunction_iff rules decides access,
      ih p, ← List.forall_mem_cons]

private theorem mentions_conjoin (a : Name) (head : Formula 0) (tail : List (Formula 0)) :
    (conjoin head tail).mentions a ↔ ∃ p ∈ head :: tail, p.mentions a := by
  induction tail generalizing head with
  | nil => simp [conjoin]
  | cons p ps ih =>
    rw [conjoin, Formula.mentions, ih p]
    constructor
    · rintro (hh | ⟨q, hq, names⟩)
      · exact ⟨head, List.mem_cons_self, hh⟩
      · exact ⟨q, List.mem_cons_of_mem _ hq, names⟩
    · rintro ⟨q, hq, names⟩
      rcases List.mem_cons.mp hq with rfl | inTail
      · exact Or.inl names
      · exact Or.inr ⟨q, inTail, names⟩

private theorem replace_conjoin (a b : Name) (head : Formula 0) (tail : List (Formula 0)) :
    (conjoin head tail).replace a b =
      conjoin (head.replace a b) (tail.map fun p => p.replace a b) := by
  induction tail generalizing head with
  | nil => rfl
  | cons p ps ih =>
    change Formula.conj (head.replace a b) ((conjoin p ps).replace a b) =
      Formula.conj (head.replace a b) (conjoin (p.replace a b) (ps.map fun q => q.replace a b))
    rw [ih p]

private theorem replace_absent (p : Formula 0) {a : Name} (b : Name)
    (absent : ¬ p.mentions a) : p.replace a b = p := by
  calc
    p.replace a b = p.rename id := by
      unfold Formula.replace
      apply p.rename_congr
      intro name h
      have unequal : name ≠ a := fun eq => absent (eq ▸ h)
      exact ite_eq_right unequal
    _ = p := p.rename_id

theorem freshPossible_implies_freshJoint_of_deciding (rules : S.Conditions)
    (decides : S.AlternativesDecide) (transport : S.FreshPossible) :
    S.FreshJointPermissionTransport := by
  rintro w claims a b fresh ⟨v, access, holds⟩
  cases claims with
  | nil => exact ⟨v, access, holds⟩
  | cons head tail =>
    let combined := conjoin head tail
    have targetAbsent : ¬ combined.mentions b := by
      intro h
      obtain ⟨p, hp, mentions⟩ := (mentions_conjoin b head tail).mp h
      exact fresh p hp mentions
    have possible : S.Possible w combined :=
      ⟨v, access, (S.member_conjoin_iff rules decides access head tail).mpr holds⟩
    have after : S.Possible w (combined.replace a b) := by
      by_cases occurs : combined.mentions a
      · exact transport w combined a b occurs targetAbsent possible
      · rwa [replace_absent combined b occurs]
    obtain ⟨u, alternative, member⟩ := after
    change S.member u ((conjoin head tail).replace a b) at member
    rw [replace_conjoin] at member
    exact ⟨u, alternative, (S.member_conjoin_iff rules decides alternative _ _).mp member⟩

theorem freshJoint_implies_freshPossible (transport : S.FreshJointPermissionTransport) :
    S.FreshPossible := by
  rintro w p a b _ fresh ⟨v, access, holds⟩
  obtain ⟨u, alternative, member⟩ := transport w [p] a b
    (by simpa using fresh) ⟨v, access, by simpa using holds⟩
  exact ⟨u, alternative, member _ (by simp)⟩

theorem freshPossible_iff_freshJoint_of_deciding (rules : S.Conditions)
    (decides : S.AlternativesDecide) : S.FreshPossible ↔ S.FreshJointPermissionTransport :=
  ⟨S.freshPossible_implies_freshJoint_of_deciding rules decides, S.freshJoint_implies_freshPossible⟩

theorem I2_implies_finitePatternTransport (closed : S.I2) : S.FinitePatternTransport := by
  intro w v access f injective surjective probes
  obtain ⟨u, alternative, exactImage⟩ := closed w v access f injective surjective
  exact ⟨u, alternative, fun p _ => exactImage p⟩

theorem finitePatternTransport_implies_joint (transport : S.FinitePatternTransport) :
    S.JointPermissionTransport := by
  intro w v access f injective surjective claims included
  obtain ⟨u, alternative, agrees⟩ := transport w v access f injective surjective claims
  exact ⟨u, alternative, fun p hp => (agrees p hp).mpr (included p hp)⟩

theorem jointTransport_implies_freshJoint (transport : S.JointPermissionTransport) :
    S.FreshJointPermissionTransport := by
  rintro w claims a b fresh ⟨v, access, holds⟩
  let swap := Formula.swapNames a b
  have inv : ∀ x, swap (swap x) = x := Formula.swapNames_involutive a b
  have injective : Function.Injective swap :=
    fun {x y} same => (inv x).symm.trans ((congrArg swap same).trans (inv y))
  apply transport w v access swap injective (fun x => ⟨swap x, inv x⟩)
  intro q hq
  obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hq
  exact ⟨p, holds p hp, p.rename_swap_eq_replace a b (fresh p hp)⟩

private theorem list_name_bound (claims : List (Formula 0)) :
    ∃ bound, ∀ p ∈ claims, ∀ a, p.mentions a → a < bound := by
  induction claims with
  | nil => exact ⟨0, fun _ h => (List.not_mem_nil h).elim⟩
  | cons head tail ih =>
    obtain ⟨headBound, hh⟩ := head.mentions_bound
    obtain ⟨tailBound, ht⟩ := ih
    refine ⟨max headBound tailBound, ?_⟩
    intro p hp a ha
    rcases List.mem_cons.mp hp with rfl | inTail
    · exact Nat.lt_of_lt_of_le (hh a ha) (Nat.le_max_left _ _)
    · exact Nat.lt_of_lt_of_le (ht p inTail a ha) (Nat.le_max_right _ _)

private theorem fresh_step (transport : S.FreshJointPermissionTransport)
    (w : World) (claims : List (Formula 0)) (before after : Name → Name) (source target : Name)
    (fresh : ∀ p ∈ claims, ∀ a, p.mentions a → before a ≠ target)
    (step : ∀ p ∈ claims, ∀ a, p.mentions a →
      (if before a = source then target else before a) = after a)
    (possible : S.JointlyPossible w (claims.map fun p => p.rename before)) :
    S.JointlyPossible w (claims.map fun p => p.rename after) := by
  have targetAbsent : ∀ p ∈ claims.map (fun p => p.rename before), ¬ p.mentions target := by
    intro p hp mentions
    obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hp
    obtain ⟨a, ha, eq⟩ := (q.mentions_rename before target).mp mentions
    exact fresh q hq a ha eq
  have result := transport w _ source target targetAbsent possible
  have same :
      (claims.map fun p => p.rename before).map (fun p => p.replace source target) =
        claims.map (fun p => p.rename after) := by
    rw [List.map_map]
    apply List.map_congr_left
    intro p hp
    change ((p.rename before).rename (fun a => if a = source then target else a)) = _
    rw [Formula.rename_comp]
    exact p.rename_congr _ _ (step p hp)
  rwa [same] at result

private theorem image_bound (f : Name → Name) (limit : Nat) :
    ∃ bound, ∀ a < limit, f a < bound := by
  induction limit with
  | zero => exact ⟨0, fun _ h => (Nat.not_lt_zero _ h).elim⟩
  | succ limit ih =>
    obtain ⟨bound, hb⟩ := ih
    refine ⟨max bound (f limit + 1), fun a ha => ?_⟩
    by_cases atLimit : a = limit
    · subst a
      exact Nat.lt_of_lt_of_le (Nat.lt_succ_self _) (Nat.le_max_right _ _)
    · exact Nat.lt_of_lt_of_le (hb a (Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp ha) atLimit))
        (Nat.le_max_left _ _)

/-- Two passes through the original names. Move them above both finite supports,
then move each temporary name to its final value. -/
theorem freshJoint_transports_renaming (transport : S.FreshJointPermissionTransport)
    (w : World) (claims : List (Formula 0)) (f : Name → Name)
    (injective : Function.Injective f) (possible : S.JointlyPossible w claims) :
    S.JointlyPossible w (claims.map fun p => p.rename f) := by
  obtain ⟨sourceBound, sourceLt⟩ := list_name_bound claims
  obtain ⟨targetBound, targetLt⟩ := image_bound f sourceBound
  let base := max sourceBound targetBound
  let temporary : Name → Name := fun a => base + a
  let temporaryStage (k a : Name) := if a < k then temporary a else a
  let targetStage (k a : Name) := if a < k then f a else temporary a
  have sourceBelow (p) (hp : p ∈ claims) (a) (ha : p.mentions a) : a < base :=
    Nat.lt_of_lt_of_le (sourceLt p hp a ha) (Nat.le_max_left _ _)
  have temporaryAbove (a : Name) : base ≤ temporary a := Nat.le_add_right base a
  have temporaryInjective : Function.Injective temporary := fun {_ _} h =>
    Nat.add_left_cancel h
  have temporaryWitness (k : Nat) (upto : k ≤ sourceBound) :
      S.JointlyPossible w (claims.map fun p => p.rename (temporaryStage k)) := by
    induction k with
    | zero =>
      have temporaryStageZero : temporaryStage 0 = id := funext (fun a => ite_eq_right (Nat.not_lt_zero a))
      have same : (claims.map fun p => p.rename (temporaryStage 0)) = claims := by
        rw [temporaryStageZero, List.map_congr_left (fun p _ => p.rename_id)]
        exact List.map_id claims
      rwa [same]
    | succ k ih =>
      have inSource : k < sourceBound := Nat.lt_of_succ_le upto
      have belowBase := Nat.lt_of_lt_of_le inSource (Nat.le_max_left sourceBound targetBound)
      apply S.fresh_step transport w claims (temporaryStage k) (temporaryStage (k + 1)) k (temporary k) _ _
        (ih (Nat.le_of_lt inSource))
      · intro p hp a ha eq
        by_cases earlier : a < k
        · have collision : temporary a = temporary k := by
            simpa only [temporaryStage, ite_eq_left earlier] using eq
          exact (Nat.ne_of_lt earlier) (temporaryInjective collision)
        · have collision : a = temporary k := by simpa only [temporaryStage, ite_eq_right earlier] using eq
          exact (Nat.not_le_of_lt (sourceBelow p hp a ha)) (collision ▸ temporaryAbove k)
      · intro p hp a ha
        by_cases earlier : a < k
        · have next : a < k + 1 := Nat.lt_succ_of_lt earlier
          have different : temporary a ≠ k := Nat.ne_of_gt
            (Nat.lt_of_lt_of_le belowBase (temporaryAbove a))
          simp only [temporaryStage, ite_eq_left earlier, ite_eq_left next, ite_eq_right different]
        · by_cases current : a = k
          · subst a
            simp [temporaryStage]
          · have next : ¬ a < k + 1 := fun h =>
              earlier (Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp h) current)
            simp only [temporaryStage, ite_eq_right earlier, ite_eq_right current, ite_eq_right next]
  have allTemporary : S.JointlyPossible w (claims.map fun p => p.rename temporary) := by
    have same : (claims.map fun p => p.rename (temporaryStage sourceBound)) =
        claims.map (fun p => p.rename temporary) := by
      exact List.map_congr_left (fun p hp =>
        p.rename_congr _ _ (fun a ha => ite_eq_left (sourceLt p hp a ha)))
    rw [← same]
    exact temporaryWitness sourceBound (Nat.le_refl _)
  have targetWitness (k : Nat) (upto : k ≤ sourceBound) :
      S.JointlyPossible w (claims.map fun p => p.rename (targetStage k)) := by
    induction k with
    | zero =>
      have targetStageZero : targetStage 0 = temporary := funext (fun a => ite_eq_right (Nat.not_lt_zero a))
      rw [targetStageZero]
      exact allTemporary
    | succ k ih =>
      have inSource : k < sourceBound := Nat.lt_of_succ_le upto
      have belowBase := Nat.lt_of_lt_of_le (targetLt k inSource)
        (Nat.le_max_right sourceBound targetBound)
      apply S.fresh_step transport w claims (targetStage k) (targetStage (k + 1))
        (temporary k) (f k) _ _ (ih (Nat.le_of_lt inSource))
      · intro p hp a ha eq
        by_cases earlier : a < k
        · have collision : f a = f k := by simpa only [targetStage, ite_eq_left earlier] using eq
          exact (Nat.ne_of_lt earlier) (injective collision)
        · have collision : temporary a = f k := by simpa only [targetStage, ite_eq_right earlier] using eq
          exact (Nat.not_le_of_lt belowBase) (collision ▸ temporaryAbove a)
      · intro p hp a ha
        by_cases earlier : a < k
        · have next : a < k + 1 := Nat.lt_succ_of_lt earlier
          have imageBelow := Nat.lt_of_lt_of_le
            (targetLt a (Nat.lt_trans earlier inSource)) (Nat.le_max_right sourceBound targetBound)
          have different : f a ≠ temporary k := Nat.ne_of_lt
            (Nat.lt_of_lt_of_le imageBelow (temporaryAbove k))
          simp only [targetStage, ite_eq_left earlier, ite_eq_left next, ite_eq_right different]
        · by_cases current : a = k
          · subst a
            simp [targetStage]
          · have next : ¬ a < k + 1 := fun h =>
              earlier (Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp h) current)
            have different : temporary a ≠ temporary k := fun eq => current (temporaryInjective eq)
            simp only [targetStage, ite_eq_right earlier, ite_eq_right different, ite_eq_right next]
  have same : (claims.map fun p => p.rename (targetStage sourceBound)) =
      claims.map (fun p => p.rename f) := by
    exact List.map_congr_left (fun p hp =>
      p.rename_congr _ _ (fun a ha => ite_eq_left (sourceLt p hp a ha)))
  rw [← same]
  exact targetWitness sourceBound (Nat.le_refl _)

private theorem list_preimages (v : World) (f : Name → Name) (claims : List (Formula 0))
    (included : ∀ p ∈ claims, S.Renamed v f p) :
    ∃ originals : List (Formula 0), (∀ p ∈ originals, S.member v p) ∧
      originals.map (fun p => p.rename f) = claims := by
  induction claims with
  | nil => exact ⟨[], fun _ h => (List.not_mem_nil h).elim, rfl⟩
  | cons head tail ih =>
    obtain ⟨original, member, renamed⟩ := included head (List.mem_cons_self)
    obtain ⟨rest, allMembers, image⟩ := ih (fun p hp => included p (List.mem_cons_of_mem _ hp))
    refine ⟨original :: rest, ?_, ?_⟩
    · intro p hp
      rcases List.mem_cons.mp hp with rfl | inRest
      · exact member
      · exact allMembers p inRest
    · simp only [List.map_cons, renamed, image]

theorem freshJoint_implies_jointTransport (transport : S.FreshJointPermissionTransport) :
    S.JointPermissionTransport := by
  intro w v access f injective _ claims included
  obtain ⟨originals, members, rfl⟩ := S.list_preimages v f claims included
  exact S.freshJoint_transports_renaming transport w originals f injective ⟨v, access, members⟩

theorem freshJoint_iff_jointTransport :
    S.FreshJointPermissionTransport ↔ S.JointPermissionTransport :=
  ⟨S.freshJoint_implies_jointTransport, S.jointTransport_implies_freshJoint⟩

theorem I2_iff_finitePatternTransport (closed : S.PatternClosed) :
    S.I2 ↔ S.FinitePatternTransport := by
  refine ⟨S.I2_implies_finitePatternTransport, ?_⟩
  intro transport w v access f injective surjective
  exact closed w (S.Renamed v f) (transport w v access f injective surjective)

private theorem renamed_decides (decides : S.AlternativesDecide) {w v : World}
    (access : S.alternative w v) (f : Name → Name) (surjective : Function.Surjective f)
    (p : Formula 0) : S.Renamed v f p ∨ S.Renamed v f p.neg := by
  let inverse : Name → Name := fun a => Classical.choose (surjective a)
  let q := p.rename inverse
  have forward : q.rename f = p :=
    p.rename_inverse f inverse (fun a => Classical.choose_spec (surjective a))
  exact (decides w v access q).elim
    (fun hq => Or.inl ⟨q, hq, forward⟩)
    (fun hnq => Or.inr ⟨q.neg, hnq, congrArg Formula.neg forward⟩)

theorem jointTransport_implies_finitePattern_of_deciding (rules : S.Conditions)
    (decides : S.AlternativesDecide) (transport : S.JointPermissionTransport) :
    S.FinitePatternTransport := by
  classical
  intro w v access f injective surjective probes
  let signed := fun p => if S.Renamed v f p then p else Formula.neg p
  have inImage (p : Formula 0) : S.Renamed v f (signed p) := by
    by_cases inRenamed : S.Renamed v f p
    · simpa only [signed, ite_eq_left inRenamed] using inRenamed
    · simpa only [signed, ite_eq_right inRenamed] using
        (S.renamed_decides decides access f surjective p).resolve_left inRenamed
  obtain ⟨u, alt, witnessed⟩ := transport w v access f injective surjective
    (probes.map signed) (by
      intro p hp
      obtain ⟨q, _, rfl⟩ := List.mem_map.mp hp
      exact inImage q)
  refine ⟨u, alt, fun p hp => ?_⟩
  have signedMember := witnessed (signed p) (List.mem_map.mpr ⟨p, hp, rfl⟩)
  by_cases h : S.Renamed v f p
  · exact ⟨fun _ => h, fun _ => by simpa only [signed, ite_eq_left h] using signedMember⟩
  · have negMember : S.member u (.neg p) := by
      simpa only [signed, ite_eq_right h] using signedMember
    exact ⟨fun member => (rules.consistent u p member negMember).elim, fun hp => (h hp).elim⟩

theorem jointTransport_implies_I2_of_compact_deciding (rules : S.Conditions)
    (compact : S.JointlyCompact) (decides : S.AlternativesDecide)
    (transport : S.JointPermissionTransport) : S.I2 := by
  intro w v access f injective surjective
  obtain ⟨u, alternative, covers⟩ :=
    compact w (S.Renamed v f) (transport w v access f injective surjective)
  refine ⟨u, alternative, fun p => ⟨?_, covers p⟩⟩
  intro hu
  exact (S.renamed_decides decides access f surjective p).resolve_right
    (fun negImage => rules.consistent u p hu (covers (.neg p) negImage))

theorem I2_iff_jointTransport_of_compact_deciding (rules : S.Conditions)
    (compact : S.JointlyCompact) (decides : S.AlternativesDecide) :
    S.I2 ↔ S.JointPermissionTransport :=
  ⟨fun closed => S.finitePatternTransport_implies_joint (S.I2_implies_finitePatternTransport closed),
    S.jointTransport_implies_I2_of_compact_deciding rules compact decides⟩

theorem I2_iff_freshJoint_of_compact_deciding (rules : S.Conditions)
    (compact : S.JointlyCompact) (decides : S.AlternativesDecide) :
    S.I2 ↔ S.FreshJointPermissionTransport :=
  (S.I2_iff_jointTransport_of_compact_deciding rules compact decides).trans
    S.freshJoint_iff_jointTransport.symm

theorem I2_iff_freshJoint_of_patternClosed_deciding (rules : S.Conditions)
    (closed : S.PatternClosed) (decides : S.AlternativesDecide) :
    S.I2 ↔ S.FreshJointPermissionTransport := by
  rw [S.I2_iff_finitePatternTransport closed, S.freshJoint_iff_jointTransport]
  exact ⟨S.finitePatternTransport_implies_joint,
    S.jointTransport_implies_finitePattern_of_deciding rules decides⟩

theorem I2_iff_freshPossible_of_compact_deciding (rules : S.Conditions)
    (compact : S.JointlyCompact) (decides : S.AlternativesDecide) :
    S.I2 ↔ S.FreshPossible :=
  (S.I2_iff_freshJoint_of_compact_deciding rules compact decides).trans
    (S.freshPossible_iff_freshJoint_of_deciding rules decides).symm

theorem I2_iff_freshPossible_of_patternClosed_deciding (rules : S.Conditions)
    (closed : S.PatternClosed) (decides : S.AlternativesDecide) :
    S.I2 ↔ S.FreshPossible :=
  (S.I2_iff_freshJoint_of_patternClosed_deciding rules closed decides).trans
    (S.freshPossible_iff_freshJoint_of_deciding rules decides).symm

theorem I2_iff_freshI1_of_compact_deciding (rules : S.Conditions)
    (compact : S.JointlyCompact) (decides : S.AlternativesDecide)
    (decidesPermissions : ∀ w (p : Formula 0),
      S.member w p.permission ∨ S.member w (.neg p.permission)) :
    S.I2 ↔ S.FreshI1 :=
  (S.I2_iff_freshPossible_of_compact_deciding rules compact decides).trans
    (S.freshI1_iff_freshPossible_of_decidesPermissions rules decidesPermissions).symm

end Kant.KroyModelSet.ModelSystem
