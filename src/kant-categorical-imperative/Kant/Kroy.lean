namespace Kant.Kroy

/-- A finite semantic fragment with fixed individuals and varying name assignments.
Permission is truth at some deontic alternative. -/
def Permitted {N D : Type} (alternatives : (N → D) → Prop) (claim : (N → D) → Prop) : Prop :=
  ∃ names, alternatives names ∧ claim names

/-- Closure of alternatives under a uniform renaming of all name occurrences. -/
def ClosedUnder {N D : Type} (alternatives : (N → D) → Prop) (rename : N → N) : Prop :=
  ∀ names, alternatives names → alternatives (names ∘ rename)

theorem permissionTransport_iff_closure {N D : Type}
    (alternatives : (N → D) → Prop) (rename : N → N) :
    (∀ claim, Permitted alternatives (fun names => claim (names ∘ rename)) →
      Permitted alternatives claim) ↔
      ClosedUnder alternatives rename := by
  constructor
  · intro transport names admitted
    obtain ⟨other, hOther, agrees⟩ :=
      transport (fun v => v = names ∘ rename)
        ⟨names, admitted, rfl⟩
    exact agrees ▸ hOther
  · rintro closed claim ⟨names, admitted, trueHere⟩
    exact ⟨names ∘ rename, closed names admitted, trueHere⟩

/-- The two names denote distinct individuals at every alternative. -/
def alternatives (names : Bool → Bool) : Prop := Function.Injective names

theorem closedUnderBijections (rename : Bool → Bool) (injective : Function.Injective rename) :
    ClosedUnder alternatives rename :=
  fun _ admitted => admitted.comp injective

def distinctNames (names : Bool → Bool) : Prop := names false ≠ names true

def replaceFalseByTrue (name : Bool) : Bool := if name then name else true

theorem permittedBeforeSubstitution : Permitted alternatives distinctNames :=
  ⟨id, fun _ _ same => same, Bool.noConfusion⟩

/-- A swap preserves the distinctness claim. Replacing just one name can collapse it. -/
theorem swapAndSubstitutionDisagree :
    Permitted alternatives (fun names => distinctNames (names ∘ Bool.not)) ∧
    ¬ Permitted alternatives (fun names => distinctNames (names ∘ replaceFalseByTrue)) := by
  constructor
  · exact ⟨id, fun _ _ same => same, Bool.noConfusion⟩
  · rintro ⟨names, _, distinct⟩
    exact distinct rfl

theorem arbitrarySubstitutionBreaksClosure : ¬ ClosedUnder alternatives replaceFalseByTrue := by
  intro closed
  have collapsed := closed id (fun _ _ same => same) (a₁ := false) (a₂ := true) rfl
  contradiction

/-- With a one-name claim, permuting that name to the other one is sufficient
to realize every instance. No other occurrence can be collapsed. -/
theorem swapSupportsOneNameGeneralization (claim : Bool → Prop)
    (permitted : Permitted alternatives (fun names => claim (names false))) :
    ∀ name, Permitted alternatives (fun names => claim (names name)) := by
  intro name
  cases name
  · exact permitted
  · obtain ⟨names, admitted, holds⟩ := permitted
    have injectiveNot : Function.Injective Bool.not := by
      intro a b same
      cases a <;> cases b <;> simp_all
    exact ⟨names ∘ Bool.not, closedUnderBijections Bool.not injectiveNot names admitted, holds⟩

end Kant.Kroy
