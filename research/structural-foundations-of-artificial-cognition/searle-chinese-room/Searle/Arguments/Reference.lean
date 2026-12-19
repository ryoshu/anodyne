namespace Searle.Arguments.Reference

/-- Origin and transmission are evidence about a causal chain. Reference at the
end of that chain is a further claim about a use in context. -/
inductive HasProvenance {Token Referent : Type}
    (origin : Token → Referent → Prop) (transmits : Token → Token → Prop) :
    Token → Referent → Prop
  | source {token referent} : origin token referent → HasProvenance origin transmits token referent
  | copy {earlier later referent} : HasProvenance origin transmits earlier referent →
      transmits earlier later → HasProvenance origin transmits later referent

theorem referenceWithTransmissionBridge {Token Referent : Type}
    {origin : Token → Referent → Prop} {transmits : Token → Token → Prop}
    (denotes : Token → Referent → Prop)
    (sourceRefers : ∀ token referent, origin token referent → denotes token referent)
    (preservesReference : ∀ earlier later referent,
      transmits earlier later → denotes earlier referent → denotes later referent)
    {token : Token} {referent : Referent}
    (history : HasProvenance origin transmits token referent) : denotes token referent := by
  induction history with
  | source origin => exact sourceRefers _ _ origin
  | copy _ transmission earlierRefers => exact preservesReference _ _ _ transmission earlierRefers

inductive Token
  | original | nameUse | quotation
  deriving DecidableEq

def origin (token : Token) (object : Bool) : Prop := token = .original ∧ object = true

inductive CopiedFrom : Token → Token → Prop
  | names : CopiedFrom .original .nameUse
  | quotes : CopiedFrom .original .quotation

/-- This model distinguishes using a name of the object from quoting its spelling. -/
def denotes (token : Token) (object : Bool) : Prop := object = true ∧ token ≠ .quotation

theorem sourceRefers (token : Token) (object : Bool) (source : origin token object) :
    denotes token object := by
  rcases source with ⟨rfl, rfl⟩
  exact ⟨rfl, by decide⟩

theorem sharedHistoryDifferentUse :
    HasProvenance origin CopiedFrom .nameUse true ∧
    HasProvenance origin CopiedFrom .quotation true ∧
    denotes .nameUse true ∧ ¬ denotes .quotation true :=
  ⟨.copy (.source ⟨rfl, rfl⟩) .names, .copy (.source ⟨rfl, rfl⟩) .quotes,
    ⟨rfl, by decide⟩, fun claim => claim.2 rfl⟩

theorem copyingNeedNotPreserveReference :
    ¬ ∀ earlier later object, CopiedFrom earlier later →
      denotes earlier object → denotes later object := by
  intro bridge
  exact sharedHistoryDifferentUse.2.2.2
    (bridge .original .quotation true .quotes (sourceRefers _ _ ⟨rfl, rfl⟩))

/-- A deictic expression can use one conventional rule in two speaker contexts. -/
def here (speakerLocation : Bool) : Bool := speakerLocation

theorem sameExpressionDifferentContext : here false ≠ here true := by
  decide

theorem bridgePremisesSatisfiable :
    ∃ refers : Token → Bool → Prop,
      (∀ token object, origin token object → refers token object) ∧
      ∀ earlier later object, CopiedFrom earlier later →
        refers earlier object → refers later object :=
  ⟨fun _ object => object = true, fun _ _ isOrigin => isOrigin.2,
    fun _ _ _ _ earlierRefers => earlierRefers⟩

end Searle.Arguments.Reference
