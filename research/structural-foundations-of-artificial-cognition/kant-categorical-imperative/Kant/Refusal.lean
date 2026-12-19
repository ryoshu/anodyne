namespace Kant.Refusal

inductive Role
  | organizer | participant
  deriving DecidableEq, Repr

inductive Choice
  | join | decline
  deriving DecidableEq, Repr

/-- The second route can be established only when the participant also adopts. -/
inductive Institution
  | exclusive | reciprocal
  deriving DecidableEq, Repr

inductive Scope
  | organizerOnly | allAffected
  deriving DecidableEq, Repr

inductive Commitment
  | attainableAccess | accessWhenDeclining
  deriving DecidableEq, Repr

abbrev Profile := Role → Bool

def actualProfile : Profile
  | .organizer => true
  | .participant => false

def universalProfile : Profile := fun _ => true

structure Terms where
  conditionsPrimaryAccess : Bool
  hasSecondRoute : Bool

/-- Adopting in the organizer role ties primary access to participation.
In a reciprocal institution, adoption in the participant role opens a second route. -/
def institute (institution : Institution) (adopts : Profile) : Terms :=
  ⟨adopts .organizer, decide (institution = .reciprocal) && adopts .participant⟩

def canAccess (terms : Terms) (role : Role) (choice : Choice) : Bool :=
  match role with
  | .organizer => true
  | .participant =>
    !terms.conditionsPrimaryAccess || decide (choice = .join) || terms.hasSecondRoute

def completesProject (adopts : Profile) (choice : Choice) : Bool :=
  adopts .organizer && decide (choice = .join)

def meaningfulRefusal (terms : Terms) (role : Role) : Prop :=
  canAccess terms role .decline = true

/-- Compare against an intervention disabling the organizer's adoption while
keeping the participant's policy and background institution fixed. -/
def removeCondition (adopts : Profile) : Profile
  | .organizer => false
  | .participant => adopts .participant

def refusalLost (institution : Institution) (adopts : Profile) : Prop :=
  meaningfulRefusal (institute institution (removeCondition adopts)) .participant ∧
    ¬ meaningfulRefusal (institute institution adopts) .participant

def covers : Scope → Role → Bool
  | .allAffected, _ => true
  | .organizerOnly, .organizer => true
  | .organizerOnly, .participant => false

def preserves (terms : Terms) (commitment : Commitment) (role : Role) : Bool :=
  match commitment with
  | .attainableAccess => canAccess terms role .join || canAccess terms role .decline
  | .accessWhenDeclining => canAccess terms role .decline

def canWill (institution : Institution) (scope : Scope) (commitment : Commitment) : Bool :=
  let terms := institute institution universalProfile
  ([.organizer, .participant] : List Role).all fun role =>
    !covers scope role || preserves terms commitment role

def UniversalWilling (institution : Institution) (scope : Scope) (commitment : Commitment) : Prop :=
  canWill institution scope commitment = true

theorem willing_iff_everyCoveredRole (institution : Institution) (scope : Scope)
    (commitment : Commitment) :
    UniversalWilling institution scope commitment ↔
      ∀ role, covers scope role = true → preserves (institute institution universalProfile)
        commitment role = true := by
  have clause (role : Role) :
      (!covers scope role || preserves (institute institution universalProfile) commitment role) = true ↔
        (covers scope role = true →
          preserves (institute institution universalProfile) commitment role = true) := by
    cases covers scope role <;> simp
  simp only [UniversalWilling, canWill, List.all_cons, List.all_nil, Bool.and_true,
    Bool.and_eq_true, clause]
  constructor
  · rintro ⟨organizer, participant⟩ role
    cases role
    · exact organizer
    · exact participant
  · intro every
    exact ⟨every .organizer, every .participant⟩

theorem projectUsesParticipation :
    completesProject actualProfile .join = true ∧ completesProject actualProfile .decline = false ∧
    completesProject universalProfile .join = true := by
  decide

theorem actualRefusalLoss (institution : Institution) : refusalLost institution actualProfile := by
  cases institution <;> exact ⟨rfl, Bool.noConfusion⟩

theorem universalizationKeepsLoss_iff (institution : Institution) :
    refusalLost institution universalProfile ↔ institution = .exclusive := by
  cases institution <;> simp [refusalLost, meaningfulRefusal, institute, removeCondition,
    canAccess, universalProfile]

/-- Within the declared family, each of the three assumptions is necessary,
and their conjunction is sufficient, for universal willing to fail. -/
theorem incompatible_iff (institution : Institution) (scope : Scope) (commitment : Commitment) :
    ¬ UniversalWilling institution scope commitment ↔
      institution = .exclusive ∧ scope = .allAffected ∧ commitment = .accessWhenDeclining := by
  unfold UniversalWilling
  cases institution <;> cases scope <;> cases commitment <;> decide

theorem incompatible_iff_persistentCoveredProtected (institution : Institution)
    (scope : Scope) (commitment : Commitment) :
    ¬ UniversalWilling institution scope commitment ↔
      refusalLost institution universalProfile ∧ covers scope .participant = true ∧
        commitment = .accessWhenDeclining := by
  rw [incompatible_iff, universalizationKeepsLoss_iff]
  cases scope <;> simp [covers]

theorem refusalLossObstructsUnderConditions (institution : Institution) (scope : Scope)
    (commitment : Commitment)
    (persisted : refusalLost institution universalProfile)
    (covered : covers scope .participant = true)
    (protectsRefusal : commitment = .accessWhenDeclining) :
    refusalLost institution actualProfile ∧ ¬ UniversalWilling institution scope commitment := by
  refine ⟨actualRefusalLoss institution, ?_⟩
  intro willing
  have available := (willing_iff_everyCoveredRole institution scope commitment).mp willing
    .participant covered
  subst commitment
  exact persisted.2 available

theorem repairAllowsWillingDespiteActualLoss :
    refusalLost .reciprocal actualProfile ∧ UniversalWilling .reciprocal .allAffected .accessWhenDeclining :=
  ⟨actualRefusalLoss _, rfl⟩

theorem organizerOnlyAllowsWillingDespitePersistentLoss :
    refusalLost .exclusive universalProfile ∧ UniversalWilling .exclusive .organizerOnly .accessWhenDeclining :=
  ⟨⟨rfl, Bool.noConfusion⟩, rfl⟩

theorem weakCommitmentAllowsWillingDespitePersistentLoss :
    refusalLost .exclusive universalProfile ∧ UniversalWilling .exclusive .allAffected .attainableAccess :=
  ⟨⟨rfl, Bool.noConfusion⟩, rfl⟩

end Kant.Refusal
