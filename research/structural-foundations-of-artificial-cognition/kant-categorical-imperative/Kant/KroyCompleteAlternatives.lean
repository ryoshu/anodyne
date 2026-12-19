import Kant.KroyJointPermissions

namespace Kant.KroyModelSet.CompleteAlternatives

private def parity (a : Name) : Bool := a % 2 == 0

/-- The designated unary predicate may depart from parity at finitely many names. -/
structure World where
  color : Name → Bool
  eventuallyParity : ∃ cutoff : Name, ∀ a ≥ cutoff, color a = parity a

private def baseWorld : World := ⟨parity, ⟨0, fun _ _ => rfl⟩⟩

private def pullback (w : World) (f : Name → Name)
    (eventuallyFixed : ∃ cutoff : Name, ∀ a ≥ cutoff, f a = a) : World where
  color := w.color ∘ f
  eventuallyParity := by
    obtain ⟨cutoff, unchanged⟩ := eventuallyFixed
    obtain ⟨worldCutoff, agrees⟩ := w.eventuallyParity
    refine ⟨max cutoff worldCutoff, fun a ha => ?_⟩
    change w.color (f a) = parity a
    rw [unchanged a (Nat.le_trans (Nat.le_max_left _ _) ha)]
    exact agrees a (Nat.le_trans (Nat.le_max_right _ _) ha)

private theorem pullback_involutive (f : Name → Name)
    (fixed : ∃ cutoff : Name, ∀ a ≥ cutoff, f a = a) (inv : ∀ a, f (f a) = a) (w : World) :
    pullback (pullback w f fixed) f fixed = w := by
  cases w with
  | mk color agrees =>
    have same : (color ∘ f) ∘ f = color := funext (fun a => congrArg color (inv a))
    simp only [pullback, same]

private def atomHolds (w : World) : (arity : Nat) → Nat → (Fin arity → Name) → Prop
  | 1, 0, args => w.color (args 0) = true
  | _, _, _ => False

/-- Each world sees all admitted worlds. Names are rigid across worlds. -/
private def Holds (w : World) : Formula n → (Term n → Name) → Prop
  | .equal a b, value => value a = value b
  | .atom arity symbol args, value => atomHolds w arity symbol (value ∘ args)
  | .neg p, value => ¬ Holds w p value
  | .conj p q, value => Holds w p value ∧ Holds w q value
  | .disj p q, value => Holds w p value ∨ Holds w q value
  | .all p, value => ∀ a, Holds w p (push value a)
  | .ex p, value => ∃ a, Holds w p (push value a)
  | .box _ p, value => ∀ v : World, Holds v p value
  | .diamond _ p, value => ∃ v : World, Holds v p value

def system : ModelSystem World where
  member w p := Holds w p named
  alternative _ _ := True

private theorem holds_mapTerms (w : World) (p : Formula n) (f : Term n → Term m)
    (value : Term m → Name) :
    Holds w (p.mapTerms f) value ↔ Holds w p (value ∘ f) := by
  induction p generalizing w m with
  | equal | atom => rfl
  | all p ih | ex p ih => simp only [Formula.mapTerms, Holds, ih, push_underBinder]
  | neg p ih | box _ p ih | diamond _ p ih => simp only [Formula.mapTerms, Holds, ih]
  | conj p q ihp ihq | disj p q ihp ihq => simp only [Formula.mapTerms, Holds, ihp, ihq]

private theorem holds_instance (w : World) (p : Formula 1) (a : Name) :
    Holds w (p.instanceAt a) named ↔ Holds w p (push named a) := by
  unfold Formula.instanceAt
  rw [holds_mapTerms]
  have same : named ∘ Sum.elim Sum.inl (Fin.cases (Sum.inl a) Sum.inr) = push named a := by
    funext term
    cases term with
    | inl b => rfl
    | inr i => induction i using Fin.cases <;> rfl
  rw [same]

theorem system_conditions : system.Conditions := by
  classical
  refine {
    consistent := fun _ _ hp hnp => hnp hp
    doubleNegation := fun _ _ h => Classical.byContradiction h
    disjunction := fun _ _ _ h => h
    negDisjunction := fun _ _ _ h => ⟨fun hp => h (Or.inl hp), fun hq => h (Or.inr hq)⟩
    conjunction := fun _ _ _ h => h
    negConjunction := ?_
    obligationAtAlternative := fun _ v _ h _ => h v
    negObligation := ?_
    permissionWitness := ?_
    negPermission := fun _ _ h v hv => h ⟨v, hv⟩
    obligationPersists := fun _ _ _ h _ => h
    obligationFulfilled := fun w _ _ h _ => h w
    universalInstance := fun w p a h => (holds_instance w p a).mpr (h a)
    negUniversal := ?_
    existentialWitness := ?_
    negExistential := fun _ _ h a ha => h ⟨a, ha⟩
    identitySubstitution := ?_
    selfIdentity := fun _ _ h => h rfl
  }
  · intro w p q h
    by_cases hp : Holds w p named
    · exact Or.inr (fun hq => h ⟨hp, hq⟩)
    · exact Or.inl hp
  · intro w p h
    by_cases witness : ∃ v, ¬ Holds v p named
    · exact witness
    · exact (h (fun v => Classical.byContradiction (fun notP => witness ⟨v, notP⟩))).elim
  · intro w p h
    obtain ⟨v, holds⟩ := h
    exact ⟨v, trivial, holds⟩
  · intro w p h
    apply Classical.byContradiction
    intro noWitness
    apply h
    intro a
    exact Classical.byContradiction (fun na => noWitness ⟨a, na⟩)
  · intro w p h
    obtain ⟨a, ha⟩ := h
    exact ⟨a, (holds_instance w p a).mpr ha⟩
  · intro w a b p q hab same hp
    have eq : a = b := hab
    subst b
    rw [Formula.replace_self, Formula.replace_self] at same
    exact same ▸ hp

theorem system_decides (w : World) (p : Formula 0) :
    system.member w p ∨ system.member w (.neg p) :=
  Classical.em (Holds w p named)

private theorem holds_pullback (f : Name → Name)
    (fixed : ∃ cutoff : Name, ∀ a ≥ cutoff, f a = a) (inv : ∀ a, f (f a) = a)
    (p : Formula n) (w : World) (value : Term n → Name) :
    Holds w p (f ∘ value) ↔ Holds (pullback w f fixed) p value := by
  have injective : Function.Injective f :=
    fun {a b} eq => (inv a).symm.trans ((congrArg f eq).trans (inv b))
  have allWorlds (P : World → Prop) :
      (∀ v, P (pullback v f fixed)) ↔ ∀ v, P v := by
    refine ⟨fun h v => ?_, fun h v => h _⟩
    simpa only [pullback_involutive f fixed inv] using h (pullback v f fixed)
  have someWorld (P : World → Prop) :
      (∃ v, P (pullback v f fixed)) ↔ ∃ v, P v := by
    constructor
    · rintro ⟨v, h⟩
      exact ⟨pullback v f fixed, h⟩
    · rintro ⟨v, h⟩
      exact ⟨pullback v f fixed, (pullback_involutive f fixed inv v).symm ▸ h⟩
  induction p generalizing w with
  | equal a b => exact ⟨fun h => injective h, fun h => congrArg f h⟩
  | atom arity symbol args =>
    cases arity with
    | zero => rfl
    | succ arity =>
      cases arity with
      | succ _ => rfl
      | zero => cases symbol <;> rfl
  | neg p ih => simp only [Holds, ih]
  | conj p q ihp ihq | disj p q ihp ihq => simp only [Holds, ihp, ihq]
  | all p ih =>
    change (∀ b, Holds w p (push (f ∘ value) b)) ↔
      ∀ a, Holds (pullback w f fixed) p (push value a)
    constructor
    · intro h a
      exact (ih w (push value a)).mp (push_comp f value a ▸ h (f a))
    · intro h b
      have renamed := (ih w (push value (f b))).mpr (h (f b))
      rw [← push_comp, inv b] at renamed
      exact renamed
  | ex p ih =>
    change (∃ b, Holds w p (push (f ∘ value) b)) ↔
      ∃ a, Holds (pullback w f fixed) p (push value a)
    constructor
    · rintro ⟨b, h⟩
      refine ⟨f b, (ih w (push value (f b))).mp ?_⟩
      rw [← push_comp, inv b]
      exact h
    · rintro ⟨a, h⟩
      exact ⟨f a, (push_comp f value a).symm ▸ (ih w (push value a)).mpr h⟩
  | box _ p ih =>
    simp only [Holds, ih]
    exact allWorlds (fun v => Holds v p value)
  | diamond _ p ih =>
    simp only [Holds, ih]
    exact someWorld (fun v => Holds v p value)

private theorem member_renamed (f : Name → Name)
    (fixed : ∃ cutoff : Name, ∀ a ≥ cutoff, f a = a) (inv : ∀ a, f (f a) = a)
    (w : World) (p : Formula 0) :
    system.member w (p.rename f) ↔ system.member (pullback w f fixed) p := by
  change Holds w (p.rename f) named ↔ Holds (pullback w f fixed) p named
  rw [Formula.rename, holds_mapTerms]
  have same : named ∘ Sum.elim (Sum.inl ∘ f) Sum.inr = f ∘ named := by
    funext term
    cases term with
    | inl a => rfl
    | inr i => exact Fin.elim0 i
  rw [same]
  exact holds_pullback f fixed inv p w named

theorem system_freshPossible : system.FreshPossible := by
  rintro w p a b _ fresh ⟨v, _, holds⟩
  let f := Formula.swapNames a b
  have fixed : ∃ cutoff : Name, ∀ x ≥ cutoff, f x = x := by
    refine ⟨max a b + 1, fun x hx => ?_⟩
    have xa : x ≠ a := Ne.symm (Nat.ne_of_lt (Nat.lt_of_lt_of_le
      (Nat.lt_succ_of_le (Nat.le_max_left a b)) hx))
    have xb : x ≠ b := Ne.symm (Nat.ne_of_lt (Nat.lt_of_lt_of_le
      (Nat.lt_succ_of_le (Nat.le_max_right a b)) hx))
    simp [f, Formula.swapNames, xa, xb]
  have inv := Formula.swapNames_involutive a b
  refine ⟨pullback v f fixed, trivial, ?_⟩
  rw [← p.rename_swap_eq_replace a b fresh]
  apply (member_renamed f fixed inv (pullback v f fixed) p).mpr
  rwa [pullback_involutive f fixed inv]

private def adjacentSwap (a : Nat) : Nat :=
  if a % 2 = 0 then a + 1 else a - 1

private theorem adjacentSwap_involutive (a : Nat) : adjacentSwap (adjacentSwap a) = a := by
  by_cases even : a % 2 = 0
  · have oddNext : (a + 1) % 2 ≠ 0 := by omega
    simp [adjacentSwap, even, oddNext]
  · have evenPrev : (a - 1) % 2 = 0 := by omega
    have positive : 1 ≤ a := by omega
    simp [adjacentSwap, even, evenPrev, Nat.sub_add_cancel positive]

private def unary (name : Name) : Formula 0 :=
  .atom 1 0 (fun _ => .inl name)

theorem system_not_I2 : ¬ system.I2 := by
  intro closed
  have inj : Function.Injective adjacentSwap := fun {a b} eq =>
    (adjacentSwap_involutive a).symm.trans ((congrArg adjacentSwap eq).trans
      (adjacentSwap_involutive b))
  have surj : Function.Surjective adjacentSwap :=
    fun a => ⟨adjacentSwap a, adjacentSwap_involutive a⟩
  obtain ⟨u, _, image⟩ := closed baseWorld baseWorld trivial adjacentSwap inj surj
  obtain ⟨cutoff, agrees⟩ := u.eventuallyParity
  let even : Nat := 2 * cutoff
  let odd : Nat := even + 1
  have evenMod : even % 2 = 0 := by dsimp [even]; omega
  have oddMod : odd % 2 ≠ 0 := by dsimp [odd, even]; omega
  have above : cutoff ≤ odd := by
    change cutoff ≤ 2 * cutoff + 1
    rw [Nat.two_mul]
    exact Nat.le_trans (Nat.le_add_right cutoff cutoff) (Nat.le_succ _)
  have source : system.member baseWorld (unary even) := by
    change parity even = true
    simp [parity, evenMod]
  have renamed : (unary even).rename adjacentSwap = unary odd := by
    change unary (adjacentSwap even) = unary odd
    simp [adjacentSwap, evenMod, odd]
  have target := (image (unary odd)).mpr ⟨unary even, source, renamed⟩
  change u.color odd = true at target
  rw [agrees odd above] at target
  simp [parity, oddMod] at target

theorem system_not_jointlyCompact : ¬ system.JointlyCompact := by
  intro compact
  exact system_not_I2
    ((system.I2_iff_freshPossible_of_compact_deciding system_conditions compact
      (fun _ w _ => system_decides w)).mpr system_freshPossible)

theorem system_not_patternClosed : ¬ system.PatternClosed := by
  intro closed
  exact system_not_I2
    ((system.I2_iff_freshPossible_of_patternClosed_deciding system_conditions closed
      (fun _ w _ => system_decides w)).mpr system_freshPossible)

theorem system_freshI1 : system.FreshI1 :=
  (system.freshI1_iff_freshPossible_of_decidesPermissions system_conditions
    (fun w p => system_decides w p.permission)).mpr system_freshPossible

theorem complete_alternatives_counterexample :
    ∃ S : ModelSystem World, S.Conditions ∧ S.AlternativesDecide ∧ S.FreshPossible ∧
      S.FreshI1 ∧ ¬ S.I2 ∧ ¬ S.JointlyCompact ∧ ¬ S.PatternClosed :=
  ⟨system, system_conditions, fun _ w _ => system_decides w, system_freshPossible,
    system_freshI1, system_not_I2, system_not_jointlyCompact, system_not_patternClosed⟩

end Kant.KroyModelSet.CompleteAlternatives
