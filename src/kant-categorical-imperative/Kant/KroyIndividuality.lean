import Kant.KroyModelSet

namespace Kant.KroyModelSet.Individuality

def unequal (a b : Name) : Formula 0 := .neg (.equal (.inl a) (.inl b))

private theorem unequal_diagonal (a b : Name) :
    ((unequal a b).abstract b).permission.instanceAt a = (unequal a a).permission := by
  by_cases same : a = b
  · subst b
    simp [unequal, Formula.abstract, Formula.instanceAt, Formula.mapTerms, Modality.mapTerms]
  · simp [unequal, Formula.abstract, Formula.instanceAt, Formula.mapTerms, Modality.mapTerms, same]

variable {World : Type} (S : ModelSystem World)

/-- The proof uses these three rules and I1, even for a partial model set. -/
theorem no_permitted_inequality (i1 : S.I1)
    (instantiate : ∀ w (p : Formula 1) a, S.member w (.all p) → S.member w (p.instanceAt a))
    (witness : ∀ w (p : Formula 0), S.member w p.permission → S.Possible w p)
    (selfIdentity : ∀ w a, ¬ S.member w (unequal a a))
    (w : World) (a b : Name) : ¬ S.member w (unequal a b).permission := by
  intro permitted
  have generalized := i1 w (unequal a b) b (Or.inr rfl) permitted
  have diagonal := instantiate w ((unequal a b).abstract b).permission a generalized
  rw [unequal_diagonal] at diagonal
  obtain ⟨v, _, impossible⟩ := witness w (unequal a a) diagonal
  exact selfIdentity v a impossible

theorem denies_inequality_of_decision (rules : S.Conditions) (i1 : S.I1)
    (w : World) (a b : Name)
    (decides : S.member w (unequal a b).permission ∨
      S.member w (.neg (unequal a b).permission)) :
    S.member w (.neg (unequal a b).permission) :=
  decides.resolve_left
    (no_permitted_inequality S i1 rules.universalInstance rules.permissionWitness rules.selfIdentity
      w a b)

/-- Only the two semantic bridges for name inequalities are needed at the chosen edge. -/
theorem accessible_names_codenote (rules : S.Conditions) (i1 : S.I1)
    {w v : World} (access : S.alternative w v) {D : Type} (denotes : Name → D)
    (identityTruth : ∀ a b, denotes a ≠ denotes b → S.member v (unequal a b))
    (permissionIntro : ∀ a b, S.Possible w (unequal a b) →
      S.member w (unequal a b).permission) :
    ∀ a b, denotes a = denotes b := by
  intro a b
  apply Classical.byContradiction
  intro different
  exact no_permitted_inequality S i1 rules.universalInstance rules.permissionWitness
    rules.selfIdentity w a b (permissionIntro a b ⟨v, access, identityTruth a b different⟩)

theorem domain_subsingleton_of_name_coverage {D : Type} (denotes : Name → D)
    (codenote : ∀ a b, denotes a = denotes b) (coverage : Function.Surjective denotes) :
    Subsingleton D where
  allEq x y := by
    obtain ⟨a, rfl⟩ := coverage x
    obtain ⟨b, rfl⟩ := coverage y
    exact codenote a b

/-- Total designation and the name 0 already give the required inhabitant here. -/
theorem accessible_domain_exactly_one (rules : S.Conditions) (i1 : S.I1)
    {w v : World} (access : S.alternative w v) {D : Type} (denotes : Name → D)
    (identityTruth : ∀ a b, denotes a ≠ denotes b → S.member v (unequal a b))
    (permissionIntro : ∀ a b, S.Possible w (unequal a b) →
      S.member w (unequal a b).permission)
    (coverage : Function.Surjective denotes) :
    ∃ x : D, ∀ y : D, y = x := by
  have single := domain_subsingleton_of_name_coverage denotes
    (accessible_names_codenote S rules i1 access denotes identityTruth permissionIntro) coverage
  exact ⟨denotes 0, fun y => single.allEq y (denotes 0)⟩

def differentFrom (a : Name) : Formula 1 :=
  .neg (.equal (.inr 0) (.inl a))

/-- In full truth semantics the witness rule supplies the coverage needed here.
Only the existential asserting an individual different from the denotation of 0 is used. -/
theorem domain_exactly_one_of_existential_witness (rules : S.Conditions)
    (v : World) {D : Type} (denotes : Name → D) (codenote : ∀ a b, denotes a = denotes b)
    (existentialTruth : (∃ x, x ≠ denotes 0) → S.member v (.ex (differentFrom 0)))
    (identitySound : ∀ a b, S.member v (unequal a b) → denotes a ≠ denotes b) :
    ∃ x : D, ∀ y : D, y = x := by
  refine ⟨denotes 0, fun y => Classical.byContradiction fun different => ?_⟩
  obtain ⟨a, member⟩ := rules.existentialWitness v (differentFrom 0)
    (existentialTruth ⟨y, different⟩)
  exact identitySound a 0 member (codenote a 0)

/-- I1 forces a permitted diagonal instance for a binary predicate, independently of identity. -/
def binary (symbol : Nat) (a b : Name) : Formula 0 :=
  .atom 2 symbol (Fin.cases (.inl a) (fun _ => .inl b))

theorem binary_diagonal_permitted (rules : S.Conditions) (i1 : S.I1)
    (w : World) (symbol : Nat) (a b : Name) (h : S.member w (binary symbol a b).permission) :
    S.member w (binary symbol a a).permission := by
  have occurs : (binary symbol a b).mentions b := ⟨1, rfl⟩
  have generalized := i1 w (binary symbol a b) b occurs h
  have instance_ := rules.universalInstance w ((binary symbol a b).abstract b).permission a generalized
  have same : ((binary symbol a b).abstract b).permission.instanceAt a =
      (binary symbol a a).permission := by
    unfold binary Formula.abstract Formula.instanceAt
    simp only [Formula.permission, Formula.mapTerms, Modality.mapTerms]
    congr 2
    funext i
    induction i using Fin.cases with
    | zero => by_cases h : a = b <;> simp [h]
    | succ i => simp
  exact same ▸ instance_

/-- Full truth at a reflexive, one-individual world. Quantifiers range over Unit.
Names and variables all denote (), and nonlogical predicates are empty. -/
def oneTruth : Formula n → Prop
  | .equal .. => True
  | .atom .. => False
  | .neg p => ¬ oneTruth p
  | .conj p q => oneTruth p ∧ oneTruth q
  | .disj p q => oneTruth p ∨ oneTruth q
  | .all p | .ex p | .box _ p | .diamond _ p => oneTruth p

private theorem oneTruth_mapTerms (p : Formula n) (f : Term n → Term m) :
    oneTruth (p.mapTerms f) ↔ oneTruth p := by
  induction p generalizing m <;> simp [Formula.mapTerms, oneTruth, *]

def oneIndividual : ModelSystem Unit where
  member _ p := oneTruth p
  alternative _ _ := True

theorem oneIndividual_conditions : oneIndividual.Conditions := by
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
    universalInstance := fun _ p _ h => (oneTruth_mapTerms p _).mpr h
    negUniversal := fun _ _ h => h
    existentialWitness := fun _ p h => ⟨0, (oneTruth_mapTerms p _).mpr h⟩
    negExistential := fun _ _ h => h
    identitySubstitution := ?_
    selfIdentity := fun _ _ h => h trivial
  }
  · intro _ p q h
    by_cases hp : oneTruth p
    · exact Or.inr (fun hq => h ⟨hp, hq⟩)
    · exact Or.inl hp
  · intro _ a b p q _ same hp
    have hp' : oneTruth (p.replace a b) := (oneTruth_mapTerms p _).mpr hp
    rw [same] at hp'
    exact (oneTruth_mapTerms q _).mp hp'

theorem oneIndividual_I1 : oneIndividual.I1 := by
  intro _ p a _ h
  exact (oneTruth_mapTerms p _).mpr h

theorem oneIndividual_control :
    oneIndividual.Conditions ∧ oneIndividual.I1 ∧ oneIndividual.alternative () () ∧
      oneIndividual.member () (Formula.equal (.inl 0) (.inl 1)).permission :=
  ⟨oneIndividual_conditions, oneIndividual_I1, trivial, trivial⟩

/-- Empty sentence sets allow I1 even when accessibility is present. -/
def emptySentences (accessible : Bool) : ModelSystem Unit where
  member _ _ := False
  alternative _ _ := accessible = true

theorem emptySentences_conditions (accessible : Bool) : (emptySentences accessible).Conditions := by
  constructor <;> intros <;> first | contradiction | exact id

theorem emptySentences_I1 (accessible : Bool) : (emptySentences accessible).I1 :=
  fun _ _ _ _ h => h.elim

theorem empty_and_partial_controls :
    (¬ (emptySentences false).alternative () ()) ∧
      (emptySentences true).alternative () () ∧
      ¬ (emptySentences true).member () (unequal 0 1).permission ∧
      ¬ (emptySentences true).member () (.neg (unequal 0 1).permission) :=
  ⟨Bool.noConfusion, rfl, id, id⟩

/-- At the denotation layer, co-denotation allows unnamed individuals. -/
theorem unnamed_individual_control :
    ∃ denotes : Name → Bool, (∀ a b, denotes a = denotes b) ∧
      ¬ Function.Surjective denotes ∧ ¬ Subsingleton Bool := by
  refine ⟨fun _ => false, fun _ _ => rfl, ?_, ?_⟩
  · intro coverage
    obtain ⟨_, eq⟩ := coverage true
    contradiction
  · intro single
    exact Bool.noConfusion (single.allEq false true)

end Kant.KroyModelSet.Individuality
