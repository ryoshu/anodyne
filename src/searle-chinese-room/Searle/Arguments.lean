namespace Searle.Arguments

/-- The bridge says that understanding by this whole implies understanding by this part. -/
theorem wholeFailsWithBridge {Entity : Type} (understands : Entity → Prop)
    (operator room : Entity) (operatorFails : ¬ understands operator)
    (bridge : understands room → understands operator) :
    ¬ understands room :=
  fun roomUnderstands => operatorFails (bridge roomUnderstands)

/-- Internalization needs a bridge preserving the relevant property in one direction. -/
theorem originalFailsWithInternalization {Entity : Type} (understands : Entity → Prop)
    (original internalized : Entity) (internalizedFails : ¬ understands internalized)
    (preservation : understands original → understands internalized) :
    ¬ understands original :=
  fun originalUnderstands => internalizedFails (preservation originalUnderstands)

inductive Bearer
  | operator | room | functionalSystem
  deriving DecidableEq

def PartOf : Bearer → Bearer → Prop
  | .operator, .room => True
  | .functionalSystem, .room => True
  | _, _ => False

def toyUnderstands (bearer : Bearer) : Prop := bearer = .room

theorem partWholeCountermodel :
    PartOf .operator .room ∧ PartOf .functionalSystem .room ∧
      ¬ toyUnderstands .operator ∧ toyUnderstands .room := by
  refine ⟨True.intro, True.intro, ?_, rfl⟩
  intro impossible
  exact Bearer.noConfusion impossible

theorem bridgePremisesSatisfiable :
    ∃ understands : Bearer → Prop,
      PartOf .operator .room ∧ ¬ understands .operator ∧
        (understands .room → understands .operator) :=
  ⟨fun _ => False, True.intro, id, id⟩

def Sufficient {Program Realization : Type} (implements : Realization → Program → Prop)
    (understands : Realization → Prop) (program : Program) : Prop :=
  ∀ realization, implements realization program → understands realization

theorem failedRealizationRefutesSufficiency {Program Realization : Type}
    {implements : Realization → Program → Prop} {understands : Realization → Prop}
    {program : Program} {realization : Realization}
    (runsProgram : implements realization program) (fails : ¬ understands realization) :
    ¬ Sufficient implements understands program :=
  fun sufficient => fails (sufficient realization runsProgram)

theorem oneFailureCompatibleWithAnotherProgramSufficient :
    let implements (realization program : Bool) := realization = program
    let understands (realization : Bool) := realization = true
    ((∃ program realization, implements realization program ∧ ¬ understands realization) ∧
      (∃ program, Sufficient implements understands program)) := by
  exact ⟨⟨false, false, rfl, by decide⟩, ⟨true, fun _ runsProgram => runsProgram⟩⟩

end Searle.Arguments
