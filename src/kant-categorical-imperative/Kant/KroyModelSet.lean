namespace Kant.KroyModelSet

abbrev Name := Nat
abbrev Term (n : Nat) := Name ⊕ Fin n

inductive Modality (n : Nat) where
  | deontic
  | belief (agent : Term n)
  | wish (agent : Term n)

def Modality.mapTerms (f : Term n → Term m) : Modality n → Modality m
  | .deontic => .deontic
  | .belief agent => .belief (f agent)
  | .wish agent => .wish (f agent)

inductive Formula : Nat → Type where
  | equal : Term n → Term n → Formula n
  | atom (arity symbol : Nat) : (Fin arity → Term n) → Formula n
  | neg : Formula n → Formula n
  | conj : Formula n → Formula n → Formula n
  | disj : Formula n → Formula n → Formula n
  | all : Formula (n + 1) → Formula n
  | ex : Formula (n + 1) → Formula n
  | box : Modality n → Formula n → Formula n
  | diamond : Modality n → Formula n → Formula n

namespace Formula

abbrev obligation (p : Formula n) : Formula n := .box .deontic p
abbrev permission (p : Formula n) : Formula n := .diamond .deontic p

private def weaken : Term n → Term (n + 1) :=
  Sum.elim Sum.inl (fun i => .inr i.succ)

private def underBinder (f : Term n → Term m) : Term (n + 1) → Term (m + 1) :=
  Sum.elim (fun a => weaken (f (.inl a)))
    (Fin.cases (.inr 0) (fun i => weaken (f (.inr i))))

/-- Simultaneous capture-avoiding replacement, with de Bruijn indices for bound variables. -/
def mapTerms : Formula n → (Term n → Term m) → Formula m
  | .equal a b, f => .equal (f a) (f b)
  | .atom arity symbol args, f => .atom arity symbol (fun i => f (args i))
  | .neg p, f => .neg (p.mapTerms f)
  | .conj p q, f => .conj (p.mapTerms f) (q.mapTerms f)
  | .disj p q, f => .disj (p.mapTerms f) (q.mapTerms f)
  | .all p, f => .all (p.mapTerms (underBinder f))
  | .ex p, f => .ex (p.mapTerms (underBinder f))
  | .box modality p, f => .box (modality.mapTerms f) (p.mapTerms f)
  | .diamond modality p, f => .diamond (modality.mapTerms f) (p.mapTerms f)

def rename (p : Formula n) (f : Name → Name) : Formula n :=
  p.mapTerms (Sum.elim (Sum.inl ∘ f) Sum.inr)

def replace (p : Formula n) (source target : Name) : Formula n :=
  p.rename (fun a => if a = source then target else a)

def instanceAt (p : Formula (n + 1)) (name : Name) : Formula n :=
  p.mapTerms (Sum.elim Sum.inl (Fin.cases (.inl name) Sum.inr))

def abstract (p : Formula n) (name : Name) : Formula (n + 1) :=
  p.mapTerms (Sum.elim (fun a => if a = name then .inr 0 else .inl a)
    (fun i => .inr i.succ))

private def termMentions (name : Name) (term : Term n) : Prop := term = .inl name

private def modalityMentions (name : Name) : Modality n → Prop
  | .deontic => False
  | .belief agent | .wish agent => termMentions name agent

def mentions (name : Name) : Formula n → Prop
  | .equal a b => termMentions name a ∨ termMentions name b
  | .atom _ _ args => ∃ i, termMentions name (args i)
  | .neg p => p.mentions name
  | .conj p q | .disj p q => p.mentions name ∨ q.mentions name
  | .all p | .ex p => p.mentions name
  | .box modality p | .diamond modality p => modalityMentions name modality ∨ p.mentions name

private theorem underBinder_comp (f : Term n → Term m) (g : Term m → Term k) :
    underBinder g ∘ underBinder f = underBinder (g ∘ f) := by
  have liftWeaken (term : Term m) : underBinder g (weaken term) = weaken (g term) := by
    cases term <;> rfl
  funext term
  cases term with
  | inl a => exact liftWeaken (f (.inl a))
  | inr i => induction i using Fin.cases with
    | zero => rfl
    | succ i => exact liftWeaken (f (.inr i))

private theorem underBinder_id : underBinder (id : Term n → Term n) = id := by
  funext term
  cases term with
  | inl a => rfl
  | inr i => induction i using Fin.cases <;> rfl

private theorem mapTerms_comp (p : Formula n) (f : Term n → Term m) (g : Term m → Term k) :
    (p.mapTerms f).mapTerms g = p.mapTerms (g ∘ f) := by
  induction p generalizing m k with
  | all p ih | ex p ih =>
    simp only [mapTerms, ih, underBinder_comp]
  | box modality p ih | diamond modality p ih =>
    cases modality <;> simp only [mapTerms, Modality.mapTerms, ih] <;> rfl
  | equal | atom => rfl
  | neg p ih => simp only [mapTerms, ih]
  | conj p q ihp ihq | disj p q ihp ihq => simp only [mapTerms, ihp, ihq]

private theorem mapTerms_id (p : Formula n) : p.mapTerms id = p := by
  induction p with
  | all p ih | ex p ih => simp only [mapTerms, underBinder_id, ih]
  | box modality p ih | diamond modality p ih =>
    cases modality <;> simp only [mapTerms, Modality.mapTerms, ih] <;> rfl
  | equal | atom => rfl
  | neg p ih => simp only [mapTerms, ih]
  | conj p q ihp ihq | disj p q ihp ihq => simp only [mapTerms, ihp, ihq]

theorem rename_id (p : Formula n) : p.rename id = p := by
  unfold rename
  have same : (Sum.elim (Sum.inl ∘ id) Sum.inr : Term n → Term n) = id := by
    funext term
    cases term <;> rfl
  rw [same, mapTerms_id]

theorem rename_comp (p : Formula n) (f g : Name → Name) :
    (p.rename f).rename g = p.rename (g ∘ f) := by
  unfold rename
  have comp : (Sum.elim (Sum.inl ∘ g) Sum.inr : Term n → Term n) ∘
      Sum.elim (Sum.inl ∘ f) Sum.inr = Sum.elim (Sum.inl ∘ (g ∘ f)) Sum.inr := by
    funext term
    cases term <;> rfl
  rw [mapTerms_comp, comp]

theorem rename_instanceAt (p : Formula (n + 1)) (f : Name → Name) (a : Name) :
    (p.instanceAt a).rename f = (p.rename f).instanceAt (f a) := by
  unfold instanceAt rename
  rw [mapTerms_comp, mapTerms_comp]
  apply congrArg (p.mapTerms)
  funext term
  cases term with
  | inl b => rfl
  | inr i => induction i using Fin.cases <;> rfl

theorem rename_inverse (p : Formula n) (f g : Name → Name) (inverse : ∀ a, f (g a) = a) :
    (p.rename g).rename f = p := by
  rw [rename_comp, show f ∘ g = id from funext inverse, rename_id]

theorem replace_self (p : Formula n) (name : Name) : p.replace name name = p := by
  have same : (Sum.elim (Sum.inl ∘ fun a => if a = name then name else a) Sum.inr :
      Term n → Term n) = id := by
    funext term
    cases term with
    | inl a => by_cases h : a = name <;> simp [h]
    | inr i => rfl
  unfold replace rename
  rw [same, mapTerms_id]

private theorem maps_agree_on_term {p : Formula n} {f g : Term n → Term m}
    (names : ∀ a, p.mentions a → f (.inl a) = g (.inl a))
    (variables : ∀ i, f (.inr i) = g (.inr i))
    (term : Term n) (h : ∀ a, termMentions a term → p.mentions a) : f term = g term := by
  cases term with
  | inl a => exact names a (h a rfl)
  | inr i => exact variables i

private theorem mapTerms_congr (p : Formula n) (f g : Term n → Term m)
    (names : ∀ a, p.mentions a → f (.inl a) = g (.inl a))
    (variables : ∀ i, f (.inr i) = g (.inr i)) :
    p.mapTerms f = p.mapTerms g := by
  induction p generalizing m with
  | equal a b =>
    simp only [mapTerms, maps_agree_on_term names variables a (fun _ h => Or.inl h), maps_agree_on_term names variables b (fun _ h => Or.inr h)]
  | atom arity symbol args =>
    have sameArgs : (fun i => f (args i)) = fun i => g (args i) := by
      funext i
      exact maps_agree_on_term names variables (args i) (fun a h => ⟨i, h⟩)
    simp only [mapTerms, sameArgs]
  | neg p ih => simp only [mapTerms, ih f g names variables]
  | conj p q ihp ihq | disj p q ihp ihq =>
    simp only [mapTerms, ihp f g (fun a h => names a (Or.inl h)) variables,
      ihq f g (fun a h => names a (Or.inr h)) variables]
  | all p ih | ex p ih =>
    have underNames (a : Name) (h : p.mentions a) :
        underBinder f (.inl a) = underBinder g (.inl a) := congrArg weaken (names a h)
    have underVariables (i : Fin (_ + 1)) :
        underBinder f (.inr i) = underBinder g (.inr i) := by
      induction i using Fin.cases with
      | zero => rfl
      | succ i => exact congrArg weaken (variables i)
    simp only [mapTerms, ih _ _ underNames underVariables]
  | box modality p ih | diamond modality p ih =>
    have sameModality : modality.mapTerms f = modality.mapTerms g := by
      cases modality with
      | deontic => rfl
      | belief agent | wish agent =>
        simp only [Modality.mapTerms, maps_agree_on_term names variables agent (fun _ h => Or.inl h)]
    simp only [mapTerms, sameModality, ih f g (fun a h => names a (Or.inr h)) variables]

theorem rename_congr (p : Formula n) (f g : Name → Name)
    (agrees : ∀ a, p.mentions a → f a = g a) : p.rename f = p.rename g := by
  unfold rename
  exact mapTerms_congr p _ _ (fun a ha => congrArg Sum.inl (agrees a ha)) (fun _ => rfl)

private theorem termMentions_rename (f : Name → Name) (b : Name) (term : Term n) :
    termMentions b (Sum.elim (Sum.inl ∘ f) Sum.inr term : Term n) ↔
      ∃ a, termMentions a term ∧ f a = b := by
  cases term <;> simp [termMentions, eq_comm]

private theorem modalityMentions_rename (f : Name → Name) (b : Name) (mode : Modality n) :
    modalityMentions b (mode.mapTerms (Sum.elim (Sum.inl ∘ f) Sum.inr) : Modality n) ↔
      ∃ a, modalityMentions a mode ∧ f a = b := by
  cases mode <;> simp [Modality.mapTerms, modalityMentions, termMentions_rename]

private theorem underBinder_rename (f : Name → Name) :
    underBinder (Sum.elim (Sum.inl ∘ f) Sum.inr : Term n → Term n) =
      Sum.elim (Sum.inl ∘ f) Sum.inr := by
  funext term
  cases term with
  | inl a => rfl
  | inr i => induction i using Fin.cases <;> rfl

theorem mentions_rename (p : Formula n) (f : Name → Name) (b : Name) :
    (p.rename f).mentions b ↔ ∃ a, p.mentions a ∧ f a = b := by
  have combine (P Q : Name → Prop) :
      ((∃ a, P a ∧ f a = b) ∨ (∃ a, Q a ∧ f a = b)) ↔
        ∃ a, (P a ∨ Q a) ∧ f a = b := by
    constructor
    · rintro (⟨a, ha, eq⟩ | ⟨a, ha, eq⟩)
      · exact ⟨a, Or.inl ha, eq⟩
      · exact ⟨a, Or.inr ha, eq⟩
    · rintro ⟨a, ha | ha, eq⟩
      · exact Or.inl ⟨a, ha, eq⟩
      · exact Or.inr ⟨a, ha, eq⟩
  induction p with
  | equal a c =>
    simp only [rename, mapTerms, mentions, termMentions_rename, combine]
  | atom arity symbol args =>
    simp only [rename, mapTerms, mentions, termMentions_rename]
    constructor
    · rintro ⟨i, a, ha, eq⟩
      exact ⟨a, ⟨i, ha⟩, eq⟩
    · rintro ⟨a, ⟨i, ha⟩, eq⟩
      exact ⟨i, a, ha, eq⟩
  | neg p ih => exact ih
  | conj p q ihp ihq | disj p q ihp ihq =>
    change ((p.rename f).mentions b ∨ (q.rename f).mentions b) ↔
      ∃ a, (p.mentions a ∨ q.mentions a) ∧ f a = b
    exact (or_congr ihp ihq).trans (combine _ _)
  | all p ih | ex p ih =>
    simp only [rename, mapTerms, mentions, underBinder_rename] at ih ⊢
    exact ih
  | box modality p ih | diamond modality p ih =>
    change (modalityMentions b (modality.mapTerms (Sum.elim (Sum.inl ∘ f) Sum.inr)) ∨
      (p.rename f).mentions b) ↔ ∃ a, (modalityMentions a modality ∨ p.mentions a) ∧ f a = b
    exact (or_congr (modalityMentions_rename f b modality) ih).trans (combine _ _)

private theorem term_bound (term : Term n) : ∃ bound, ∀ a, termMentions a term → a < bound := by
  cases term with
  | inl name =>
    refine ⟨name + 1, ?_⟩
    intro a h
    have eq : name = a := Sum.inl.inj h
    exact eq ▸ Nat.lt_succ_self name
  | inr i => exact ⟨0, fun _ h => nomatch h⟩

private theorem modality_bound (mode : Modality n) :
    ∃ bound, ∀ a, modalityMentions a mode → a < bound := by
  cases mode with
  | deontic => exact ⟨0, fun _ h => h.elim⟩
  | belief agent | wish agent => exact term_bound agent

private theorem finite_bound (terms : Fin k → Term n) :
    ∃ bound, ∀ i a, termMentions a (terms i) → a < bound := by
  induction k with
  | zero => exact ⟨0, fun i => Fin.elim0 i⟩
  | succ k ih =>
    obtain ⟨head, headBound⟩ := term_bound (terms 0)
    obtain ⟨tail, tailBound⟩ := ih (fun i => terms i.succ)
    refine ⟨max head tail, fun i => ?_⟩
    induction i using Fin.cases with
    | zero => exact fun a h => Nat.lt_of_lt_of_le (headBound a h) (Nat.le_max_left _ _)
    | succ i => exact fun a h => Nat.lt_of_lt_of_le (tailBound i a h) (Nat.le_max_right _ _)

theorem mentions_bound (p : Formula n) : ∃ bound, ∀ a, p.mentions a → a < bound := by
  have combine {P Q : Name → Prop} (hp : ∃ bound, ∀ a, P a → a < bound)
      (hq : ∃ bound, ∀ a, Q a → a < bound) : ∃ bound, ∀ a, P a ∨ Q a → a < bound := by
    obtain ⟨bp, hp⟩ := hp
    obtain ⟨bq, hq⟩ := hq
    exact ⟨max bp bq, fun a h => h.elim
      (fun ha => Nat.lt_of_lt_of_le (hp a ha) (Nat.le_max_left _ _))
      (fun ha => Nat.lt_of_lt_of_le (hq a ha) (Nat.le_max_right _ _))⟩
  induction p with
  | equal a b => exact combine (term_bound a) (term_bound b)
  | atom _ _ args =>
    obtain ⟨bound, h⟩ := finite_bound args
    exact ⟨bound, fun a ⟨i, ha⟩ => h i a ha⟩
  | neg p ih | all p ih | ex p ih => exact ih
  | conj p q ihp ihq | disj p q ihp ihq => exact combine ihp ihq
  | box mode p ih | diamond mode p ih => exact combine (modality_bound mode) ih

def swapNames (a b x : Name) : Name :=
  if x = a then b else if x = b then a else x

theorem swapNames_involutive (a b x : Name) : swapNames a b (swapNames a b x) = x := by
  by_cases ab : a = b
  · subst b
    by_cases xa : x = a <;> simp [swapNames, xa]
  · by_cases xa : x = a
    · subst x
      simp [swapNames, Ne.symm ab]
    · by_cases xb : x = b
      · subst x
        simp [swapNames, Ne.symm ab]
      · simp [swapNames, xa, xb]

theorem rename_swap_eq_replace (p : Formula n) (a b : Name) (fresh : ¬ p.mentions b) :
    p.rename (swapNames a b) = p.replace a b := by
  unfold replace rename
  apply mapTerms_congr
  · intro x hx
    have xb : x ≠ b := fun eq => fresh (eq ▸ hx)
    simp [swapNames, xb]
  · intro i
    rfl

end Formula

/-- Indices range over the member model sets. Each alternative stays within this system. -/
structure ModelSystem (World : Type) where
  member : World → Formula 0 → Prop
  alternative : World → World → Prop

namespace ModelSystem

variable {World : Type} (S : ModelSystem World)

/-- Kroy, Part 3, chapter 1, §§5–8. The conditions are stated on sentence membership. -/
structure Conditions : Prop where
  consistent : ∀ w p, S.member w p → ¬ S.member w (.neg p)
  doubleNegation : ∀ w p, S.member w (.neg (.neg p)) → S.member w p
  disjunction : ∀ w p q, S.member w (.disj p q) → S.member w p ∨ S.member w q
  negDisjunction : ∀ w p q, S.member w (.neg (.disj p q)) →
    S.member w (.neg p) ∧ S.member w (.neg q)
  conjunction : ∀ w p q, S.member w (.conj p q) → S.member w p ∧ S.member w q
  negConjunction : ∀ w p q, S.member w (.neg (.conj p q)) →
    S.member w (.neg p) ∨ S.member w (.neg q)
  obligationAtAlternative : ∀ w v (p : Formula 0), S.member w p.obligation →
    S.alternative w v → S.member v p
  negObligation : ∀ w (p : Formula 0), S.member w (.neg p.obligation) → S.member w p.neg.permission
  permissionWitness : ∀ w (p : Formula 0), S.member w p.permission →
    ∃ v, S.alternative w v ∧ S.member v p
  negPermission : ∀ w (p : Formula 0), S.member w (.neg p.permission) → S.member w p.neg.obligation
  obligationPersists : ∀ w v (p : Formula 0), S.member w p.obligation →
    S.alternative w v → S.member v p.obligation
  obligationFulfilled : ∀ w v (p : Formula 0), S.member w p.obligation →
    S.alternative v w → S.member w p
  universalInstance : ∀ w (p : Formula 1) a, S.member w (.all p) → S.member w (p.instanceAt a)
  negUniversal : ∀ w (p : Formula 1), S.member w (.neg (.all p)) → S.member w (.ex (.neg p))
  existentialWitness : ∀ w (p : Formula 1), S.member w (.ex p) →
    ∃ a, S.member w (p.instanceAt a)
  negExistential : ∀ w (p : Formula 1), S.member w (.neg (.ex p)) → S.member w (.all (.neg p))
  identitySubstitution : ∀ w a b p q, S.member w (.equal (.inl a) (.inl b)) →
    p.replace a b = q.replace a b → S.member w p → S.member w q
  selfIdentity : ∀ w a, ¬ S.member w (.neg (.equal (.inl a) (.inl a)))

def I1 : Prop :=
  ∀ w (p : Formula 0) name, p.mentions name → S.member w p.permission →
    S.member w (.all (p.abstract name).permission)

def I2 : Prop :=
  ∀ w v, S.alternative w v → ∀ f : Name → Name, Function.Injective f → Function.Surjective f →
    ∃ u, S.alternative w u ∧
      ∀ p, S.member u p ↔ ∃ q, S.member v q ∧ q.rename f = p

/-- Reading permission as truth at some deontic alternative. -/
def Possible (w : World) (p : Formula 0) : Prop :=
  ∃ v, S.alternative w v ∧ S.member v p

def FreshPossible : Prop :=
  ∀ w (p : Formula 0) a b, p.mentions a → ¬ p.mentions b →
    S.Possible w p → S.Possible w (p.replace a b)

def FreshI1 : Prop :=
  ∀ w (p : Formula 0) a b, p.mentions a → ¬ p.mentions b →
    S.member w p.permission → S.member w (p.replace a b).permission

theorem I2_implies_freshPossible (closed : S.I2) : S.FreshPossible := by
  rintro w p a b _ fresh ⟨v, relation, hp⟩
  let swap := Formula.swapNames a b
  have inv : ∀ x, swap (swap x) = x := Formula.swapNames_involutive a b
  have injective : Function.Injective swap := fun {x y} same =>
    calc
      x = swap (swap x) := (inv x).symm
      _ = swap (swap y) := congrArg swap same
      _ = y := inv y
  obtain ⟨u, alternative, image⟩ := closed w v relation swap injective
    (fun x => ⟨swap x, inv x⟩)
  exact ⟨u, alternative, (image _).mpr ⟨p, hp, p.rename_swap_eq_replace a b fresh⟩⟩

theorem possible_excludes_denial (rules : S.Conditions) {w : World} {p : Formula 0}
    (possible : S.Possible w p) : ¬ S.member w (.neg p.permission) := by
  intro denied
  obtain ⟨u, relation, holds⟩ := possible
  have prohibited := rules.negPermission w p denied
  exact rules.consistent u p holds
    (rules.obligationAtAlternative w u p.neg prohibited relation)

theorem possible_iff_permission_of_decision (rules : S.Conditions) {w : World} {p : Formula 0}
    (decision : S.member w p.permission ∨ S.member w (.neg p.permission)) :
    S.Possible w p ↔ S.member w p.permission :=
  ⟨fun possible => decision.resolve_right (S.possible_excludes_denial rules possible),
    rules.permissionWitness w p⟩

theorem freshI1_iff_freshPossible_of_decidesPermissions (rules : S.Conditions)
    (decides : ∀ w (p : Formula 0), S.member w p.permission ∨ S.member w (.neg p.permission)) :
    S.FreshI1 ↔ S.FreshPossible := by
  constructor
  · intro transport w p a b occurs fresh possible
    have admitted := (S.possible_iff_permission_of_decision rules (decides w p)).mp possible
    exact rules.permissionWitness w (p.replace a b) (transport w p a b occurs fresh admitted)
  · intro transport w p a b occurs fresh admitted
    have possible := transport w p a b occurs fresh (rules.permissionWitness w p admitted)
    exact (S.possible_iff_permission_of_decision rules (decides w (p.replace a b))).mp possible

/-- A transported permission cannot be explicitly denied in a model set. -/
theorem I2_excludes_fresh_denial (rules : S.Conditions) (closed : S.I2)
    (w : World) (p : Formula 0) (a b : Name) (occurs : p.mentions a)
    (fresh : ¬ p.mentions b) (permitted : S.member w p.permission) :
    ¬ S.member w (.neg (p.replace a b).permission) :=
  S.possible_excludes_denial rules (S.I2_implies_freshPossible closed w p a b occurs fresh
    (rules.permissionWitness w p permitted))

theorem I2_implies_freshI1_of_decidesPermissions (rules : S.Conditions) (closed : S.I2)
    (decides : ∀ w (p : Formula 0), S.member w p.permission ∨ S.member w (.neg p.permission)) :
    S.FreshI1 := by
  intro w p a b occurs fresh permitted
  exact (decides w (p.replace a b)).resolve_right
    (S.I2_excludes_fresh_denial rules closed w p a b occurs fresh permitted)

end ModelSystem

/-- Interpret one binary predicate as inequality. Every other predicate is empty. -/
private def atomTruth : (arity : Nat) → Nat → (Fin arity → Name) → Prop
  | 2, 0, args => args 0 ≠ args 1
  | _, _, _ => False

def push (value : Term n → Name) (individual : Name) : Term (n + 1) → Name :=
  Sum.elim (fun a => value (.inl a)) (Fin.cases individual (fun i => value (.inr i)))

/-- Truth at the singleton reflexive world. All modalities consult the same world. -/
def Truth : Formula n → (Term n → Name) → Prop
  | .equal a b, value => value a = value b
  | .atom arity symbol args, value => atomTruth arity symbol (value ∘ args)
  | .neg p, value => ¬ Truth p value
  | .conj p q, value => Truth p value ∧ Truth q value
  | .disj p q, value => Truth p value ∨ Truth q value
  | .all p, value => ∀ a, Truth p (push value a)
  | .ex p, value => ∃ a, Truth p (push value a)
  | .box _ p, value | .diamond _ p, value => Truth p value

def named : Term 0 → Name := Sum.elim id Fin.elim0

def singleton : ModelSystem Unit where
  member _ p := Truth p named
  alternative _ _ := True

theorem push_underBinder (f : Term n → Term m) (value : Term m → Name) (a : Name) :
    push (value ∘ f) a = push value a ∘ Formula.underBinder f := by
  have pushWeaken (term : Term m) : push value a (Formula.weaken term) = value term := by
    cases term <;> rfl
  funext term
  cases term with
  | inl b => exact (pushWeaken (f (.inl b))).symm
  | inr i => induction i using Fin.cases with
    | zero => rfl
    | succ i => exact (pushWeaken (f (.inr i))).symm

private theorem truth_mapTerms (p : Formula n) (f : Term n → Term m) (value : Term m → Name) :
    Truth (p.mapTerms f) value ↔ Truth p (value ∘ f) := by
  induction p generalizing m with
  | equal | atom => rfl
  | all p ih | ex p ih =>
    simp only [Formula.mapTerms, Truth, ih, push_underBinder]
  | neg p ih | box modality p ih | diamond modality p ih =>
    simp only [Formula.mapTerms, Truth, ih]
  | conj p q ihp ihq | disj p q ihp ihq =>
    simp only [Formula.mapTerms, Truth, ihp, ihq]

private theorem truth_instanceAt (p : Formula 1) (a : Name) :
    Truth (p.instanceAt a) named ↔ Truth p (push named a) := by
  unfold Formula.instanceAt
  rw [truth_mapTerms]
  have same : named ∘ Sum.elim Sum.inl (Fin.cases (Sum.inl a) Sum.inr) = push named a := by
    funext term
    cases term with
    | inl b => rfl
    | inr i => induction i using Fin.cases <;> rfl
  rw [same]

theorem push_comp (f : Name → Name) (value : Term n → Name) (a : Name) :
    push (f ∘ value) (f a) = f ∘ push value a := by
  funext term
  cases term with
  | inl b => rfl
  | inr i => induction i using Fin.cases <;> rfl

private theorem truth_permutation (f : Name → Name) (injective : Function.Injective f)
    (surjective : Function.Surjective f) (p : Formula n) (value : Term n → Name) :
    Truth p (f ∘ value) ↔ Truth p value := by
  induction p with
  | equal a b =>
    exact ⟨fun h => injective h, fun h => congrArg f h⟩
  | atom arity symbol args =>
    cases arity with
    | zero => rfl
    | succ arity =>
      cases arity with
      | zero => rfl
      | succ arity =>
        cases arity with
        | succ _ => rfl
        | zero =>
          cases symbol with
          | succ _ => rfl
          | zero => exact not_congr ⟨fun h => injective h, fun h => congrArg f h⟩
  | all p ih =>
    change (∀ b, Truth p (push (f ∘ value) b)) ↔ ∀ a, Truth p (push value a)
    constructor
    · intro h a
      exact (ih (push value a)).mp (push_comp f value a ▸ h (f a))
    · intro h b
      obtain ⟨a, rfl⟩ := surjective b
      rw [push_comp]
      exact (ih (push value a)).mpr (h a)
  | ex p ih =>
    change (∃ b, Truth p (push (f ∘ value) b)) ↔ ∃ a, Truth p (push value a)
    constructor
    · rintro ⟨b, h⟩
      obtain ⟨a, rfl⟩ := surjective b
      exact ⟨a, (ih (push value a)).mp (push_comp f value a ▸ h)⟩
    · rintro ⟨a, h⟩
      refine ⟨f a, ?_⟩
      rw [push_comp]
      exact (ih (push value a)).mpr h
  | neg p ih | box modality p ih | diamond modality p ih => simp only [Truth, ih]
  | conj p q ihp ihq | disj p q ihp ihq => simp only [Truth, ihp, ihq]

theorem singleton_rename (f : Name → Name) (injective : Function.Injective f)
    (surjective : Function.Surjective f) (p : Formula 0) :
    singleton.member () (p.rename f) ↔ singleton.member () p := by
  change Truth (p.rename f) named ↔ Truth p named
  rw [Formula.rename, truth_mapTerms]
  have same : named ∘ Sum.elim (Sum.inl ∘ f) Sum.inr = f ∘ named := by
    funext term
    cases term with
    | inl a => rfl
    | inr i => exact Fin.elim0 i
  rw [same]
  exact truth_permutation f injective surjective p named

theorem singleton_conditions : singleton.Conditions := by
  classical
  refine {
    consistent := fun _ _ hp hnp => hnp hp
    doubleNegation := fun _ _ h => Classical.byContradiction h
    disjunction := fun _ _ _ h => h
    negDisjunction := fun _ _ _ h => ⟨fun hp => h (Or.inl hp), fun hq => h (Or.inr hq)⟩
    conjunction := fun _ _ _ h => h
    negConjunction := ?_
    obligationAtAlternative := fun _ _ _ h _ => h
    negObligation := fun _ _ h => h
    permissionWitness := fun _ _ h => ⟨(), trivial, h⟩
    negPermission := fun _ _ h => h
    obligationPersists := fun _ _ _ h _ => h
    obligationFulfilled := fun _ _ _ h _ => h
    universalInstance := fun _ p a h => (truth_instanceAt p a).mpr (h a)
    negUniversal := ?_
    existentialWitness := ?_
    negExistential := fun _ _ h a ha => h ⟨a, ha⟩
    identitySubstitution := ?_
    selfIdentity := fun _ _ h => h rfl
  }
  · intro _ p q h
    by_cases hp : Truth p named
    · exact Or.inr (fun hq => h ⟨hp, hq⟩)
    · exact Or.inl hp
  · intro _ p h
    apply Classical.byContradiction
    intro noWitness
    apply h
    intro a
    exact Classical.byContradiction (fun na => noWitness ⟨a, na⟩)
  · intro _ p h
    obtain ⟨a, ha⟩ := h
    exact ⟨a, (truth_instanceAt p a).mpr ha⟩
  · intro _ a b p q hab same hp
    have eq : a = b := hab
    subst b
    rw [Formula.replace_self, Formula.replace_self] at same
    exact same ▸ hp

theorem singleton_I2 : singleton.I2 := by
  intro w v _ f injective surjective
  let inverse : Name → Name := fun a => Classical.choose (surjective a)
  have rightInverse (a : Name) : f (inverse a) = a := Classical.choose_spec (surjective a)
  refine ⟨(), trivial, fun p => ?_⟩
  constructor
  · intro hp
    refine ⟨p.rename inverse, ?_, p.rename_inverse f inverse rightInverse⟩
    apply (singleton_rename f injective surjective _).mp
    rw [p.rename_inverse f inverse rightInverse]
    exact hp
  · rintro ⟨q, hq, rfl⟩
    exact (singleton_rename f injective surjective q).mpr hq

def distinct : Formula 0 := .neg (.equal (.inl 0) (.inl 1))

theorem distinct_permitted : singleton.member () distinct.permission :=
  Nat.zero_ne_one

theorem distinct_generalization_fails :
    ¬ singleton.member () (.all (distinct.abstract 1).permission) := by
  intro generalized
  exact generalized 0 rfl

theorem singleton_not_I1 : ¬ singleton.I1 := by
  intro generalizes
  have mentions : distinct.mentions 1 := Or.inr rfl
  exact distinct_generalization_fails (generalizes () distinct 1 mentions distinct_permitted)

/-- The designated binary predicate also supplies a counterexample without identity in the formula. -/
def binaryClaim : Formula 0 :=
  .atom 2 0 (Fin.cases (.inl 0) (fun _ => .inl 1))

theorem binary_counterexample :
    singleton.member () binaryClaim.permission ∧
    ¬ singleton.member () (.all (binaryClaim.abstract 1).permission) :=
  ⟨Nat.zero_ne_one, fun generalized => generalized 0 rfl⟩

theorem modelSetCounterexample :
    ∃ S : ModelSystem Unit, S.Conditions ∧ S.I2 ∧ ¬ S.I1 :=
  ⟨singleton, singleton_conditions, singleton_I2, singleton_not_I1⟩

end Kant.KroyModelSet
