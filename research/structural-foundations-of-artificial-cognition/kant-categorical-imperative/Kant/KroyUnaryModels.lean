import Kant.KroyModelSet

namespace Kant.KroyModelSet.UnaryModels

variable {World : Type} (color : World → Name → Bool)

private def atomHolds (w : World) : (arity : Nat) → Nat → (Fin arity → Name) → Prop
  | 1, 0, args => color w (args 0) = true
  | _, _, _ => False

/-- Each world sees all admitted worlds. Names are rigid across worlds. -/
def Holds (w : World) : Formula n → (Term n → Name) → Prop
  | .equal a b, value => value a = value b
  | .atom arity symbol args, value => atomHolds color w arity symbol (value ∘ args)
  | .neg p, value => ¬ Holds w p value
  | .conj p q, value => Holds w p value ∧ Holds w q value
  | .disj p q, value => Holds w p value ∨ Holds w q value
  | .all p, value => ∀ a, Holds w p (push value a)
  | .ex p, value => ∃ a, Holds w p (push value a)
  | .box _ p, value => ∀ v : World, Holds v p value
  | .diamond _ p, value => ∃ v : World, Holds v p value

def system : ModelSystem World where
  member w p := Holds color w p named
  alternative _ _ := True

private theorem holds_mapTerms (w : World) (p : Formula n) (f : Term n → Term m)
    (value : Term m → Name) :
    Holds color w (p.mapTerms f) value ↔ Holds color w p (value ∘ f) := by
  induction p generalizing w m with
  | equal | atom => rfl
  | all p ih | ex p ih => simp only [Formula.mapTerms, Holds, ih, push_underBinder]
  | neg p ih | box _ p ih | diamond _ p ih => simp only [Formula.mapTerms, Holds, ih]
  | conj p q ihp ihq | disj p q ihp ihq => simp only [Formula.mapTerms, Holds, ihp, ihq]

private theorem holds_instance (w : World) (p : Formula 1) (a : Name) :
    Holds color w (p.instanceAt a) named ↔ Holds color w p (push named a) := by
  unfold Formula.instanceAt
  rw [holds_mapTerms]
  have same : named ∘ Sum.elim Sum.inl (Fin.cases (Sum.inl a) Sum.inr) = push named a := by
    funext term
    cases term with
    | inl b => rfl
    | inr i => induction i using Fin.cases <;> rfl
  rw [same]

theorem system_conditions : (system color).Conditions := by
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
    universalInstance := fun w p a h => (holds_instance color w p a).mpr (h a)
    negUniversal := ?_
    existentialWitness := ?_
    negExistential := fun _ _ h a ha => h ⟨a, ha⟩
    identitySubstitution := ?_
    selfIdentity := fun _ _ h => h rfl
  }
  · intro w p q h
    by_cases hp : Holds color w p named
    · exact Or.inr (fun hq => h ⟨hp, hq⟩)
    · exact Or.inl hp
  · intro w p h
    by_cases witness : ∃ v, ¬ Holds color v p named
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
    exact ⟨a, (holds_instance color w p a).mpr ha⟩
  · intro w a b p q hab same hp
    have eq : a = b := hab
    subst b
    rw [Formula.replace_self, Formula.replace_self] at same
    exact same ▸ hp

theorem system_decides (w : World) (p : Formula 0) :
    (system color).member w p ∨ (system color).member w (.neg p) :=
  Classical.em (Holds color w p named)

private theorem holds_pullback (f : Name → Name) (injective : Function.Injective f)
    (onto : Function.Surjective f) (pull : World → World) (pullOnto : Function.Surjective pull)
    (colorPull : ∀ w a, color (pull w) a = color w (f a))
    (p : Formula n) (w : World) (value : Term n → Name) :
    Holds color w p (f ∘ value) ↔ Holds color (pull w) p value := by
  have allWorlds (P : World → Prop) :
      (∀ v, P (pull v)) ↔ ∀ v, P v := by
    refine ⟨fun h v => ?_, fun h v => h _⟩
    obtain ⟨u, rfl⟩ := pullOnto v
    exact h u
  have someWorld (P : World → Prop) :
      (∃ v, P (pull v)) ↔ ∃ v, P v := by
    constructor
    · rintro ⟨v, h⟩
      exact ⟨pull v, h⟩
    · rintro ⟨v, h⟩
      obtain ⟨u, rfl⟩ := pullOnto v
      exact ⟨u, h⟩
  induction p generalizing w with
  | equal a b => exact ⟨fun h => injective h, fun h => congrArg f h⟩
  | atom arity symbol args =>
    cases arity with
    | zero => rfl
    | succ arity =>
      cases arity with
      | succ _ => rfl
      | zero =>
        cases symbol with
        | zero =>
          change color w (f (value (args 0))) = true ↔ color (pull w) (value (args 0)) = true
          rw [colorPull]
        | succ _ => rfl
  | neg p ih => simp only [Holds, ih]
  | conj p q ihp ihq | disj p q ihp ihq => simp only [Holds, ihp, ihq]
  | all p ih =>
    change (∀ b, Holds color w p (push (f ∘ value) b)) ↔
      ∀ a, Holds color (pull w) p (push value a)
    constructor
    · intro h a
      exact (ih w (push value a)).mp (push_comp f value a ▸ h (f a))
    · intro h b
      obtain ⟨a, rfl⟩ := onto b
      rw [push_comp]
      exact (ih w (push value a)).mpr (h a)
  | ex p ih =>
    change (∃ b, Holds color w p (push (f ∘ value) b)) ↔
      ∃ a, Holds color (pull w) p (push value a)
    constructor
    · rintro ⟨b, h⟩
      obtain ⟨a, rfl⟩ := onto b
      exact ⟨a, (ih w (push value a)).mp (push_comp f value a ▸ h)⟩
    · rintro ⟨a, h⟩
      exact ⟨f a, (push_comp f value a).symm ▸ (ih w (push value a)).mpr h⟩
  | box _ p ih =>
    simp only [Holds, ih]
    exact allWorlds (fun v => Holds color v p value)
  | diamond _ p ih =>
    simp only [Holds, ih]
    exact someWorld (fun v => Holds color v p value)

theorem member_renamed_of_bijective (f : Name → Name) (injective : Function.Injective f)
    (onto : Function.Surjective f) (pull : World → World) (pullOnto : Function.Surjective pull)
    (colorPull : ∀ w a, color (pull w) a = color w (f a))
    (w : World) (p : Formula 0) :
    (system color).member w (p.rename f) ↔ (system color).member (pull w) p := by
  change Holds color w (p.rename f) named ↔ Holds color (pull w) p named
  rw [Formula.rename, holds_mapTerms]
  have same : named ∘ Sum.elim (Sum.inl ∘ f) Sum.inr = f ∘ named := by
    funext term
    cases term with
    | inl a => rfl
    | inr i => exact Fin.elim0 i
  rw [same]
  exact holds_pullback color f injective onto pull pullOnto colorPull p w named

theorem member_renamed (f : Name → Name) (inv : ∀ a, f (f a) = a)
    (pull : World → World) (pullInv : ∀ w, pull (pull w) = w)
    (colorPull : ∀ w a, color (pull w) a = color w (f a))
    (w : World) (p : Formula 0) :
    (system color).member w (p.rename f) ↔ (system color).member (pull w) p :=
  member_renamed_of_bijective color f
    (fun {a b} eq => (inv a).symm.trans ((congrArg f eq).trans (inv b)))
    (fun a => ⟨f a, inv a⟩) pull (fun v => ⟨pull v, pullInv v⟩) colorPull w p

theorem symmetry_of_pullbacks
    (pullbacks : ∀ f : Name → Name, Function.Injective f → Function.Surjective f →
      ∃ pull : World → World, Function.Surjective pull ∧
        ∀ w a, color (pull w) a = color w (f a)) :
    (system color).I2 := by
  intro w v _ f inj onto
  obtain ⟨pull, pullOnto, preserves⟩ := pullbacks f inj onto
  obtain ⟨u, rfl⟩ := pullOnto v
  have holds := member_renamed_of_bijective color f inj onto pull pullOnto preserves u
  let g := fun a => Classical.choose (onto a)
  have inverse (a : Name) : f (g a) = a := Classical.choose_spec (onto a)
  refine ⟨u, trivial, fun p => ?_⟩
  constructor
  · intro hp
    have preimage := p.rename_inverse f g inverse
    exact ⟨p.rename g, (holds (p.rename g)).mp (preimage.symm ▸ hp), preimage⟩
  · rintro ⟨q, hq, rfl⟩
    exact (holds q).mpr hq

end Kant.KroyModelSet.UnaryModels
