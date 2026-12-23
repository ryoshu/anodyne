import Lean

namespace KantCausality

/-- Both models observe R = U. Their action equations differ. -/
def reasonModel (reason : Bool) (_latent : Bool) : Bool := reason
def latentModel (_reason : Bool) (latent : Bool) : Bool := latent

theorem observational_agreement (latent : Bool) :
    reasonModel latent latent = latentModel latent latent := rfl

theorem intervention_separates :
    ∃ reason latent, reasonModel reason latent ≠ latentModel reason latent := by
  exact ⟨true, false, by decide⟩

def controlsReason (mechanism : Bool → Bool → Bool) : Prop :=
  ∃ latent, mechanism false latent ≠ mechanism true latent

theorem reason_has_control : controlsReason reasonModel :=
  ⟨false, by decide⟩

theorem latent_has_no_reason_control : ¬ controlsReason latentModel := by
  intro ⟨latent, difference⟩
  exact difference rfl

/-- No function of the observed action table alone identifies causal control. -/
theorem observational_control_not_identifiable
    (identify : (Bool → Bool) → Bool)
    (correct : ∀ mechanism : Bool → Bool → Bool,
      identify (fun u => mechanism u u) = true ↔ controlsReason mechanism) : False := by
  have yes := (correct reasonModel).2 reason_has_control
  have no := (correct latentModel).1
  have same : (fun u => reasonModel u u) = (fun u => latentModel u u) := rfl
  rw [same] at yes
  exact latent_has_no_reason_control (no yes)

#print axioms observational_control_not_identifiable

end KantCausality
