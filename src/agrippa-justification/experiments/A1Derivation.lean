import Lean

namespace Agrippa

/-- A finite derivation uses supplied claims or a rule with all its premises. -/
inductive Derives {α : Type} (roots : α → Prop)
    (rule : List α → α → Prop) : α → Prop where
  | root {p} : roots p → Derives roots rule p
  | step (premises : List α) {p} : rule premises p →
      (∀ q ∈ premises, Derives roots rule q) → Derives roots rule p

theorem monotone {α : Type} {roots larger : α → Prop}
    {rule : List α → α → Prop}
    (includeRoots : ∀ p, roots p → larger p) {p}
    (proof : Derives roots rule p) : Derives larger rule p := by
  induction proof with
  | root hp => exact .root (includeRoots _ hp)
  | step premises hr _ ih =>
    exact .step premises hr (fun q hq => ih q hq)

/-- A derived lemma can be expanded into its original derivation. -/
theorem expand {α : Type} {roots : α → Prop}
    {rule : List α → α → Prop} {p}
    (proof : Derives (Derives roots rule) rule p) : Derives roots rule p := by
  induction proof with
  | root hp => exact hp
  | step premises hr _ ih =>
    exact .step premises hr (fun q hq => ih q hq)

theorem adding_derived_lemmas {α : Type} (roots : α → Prop)
    (rule : List α → α → Prop) (p : α) :
    Derives (Derives roots rule) rule p ↔ Derives roots rule p := by
  exact ⟨expand, fun hp => .root hp⟩

/-- Every finite derivation with nonempty rule premises reaches a root. -/
theorem reaches_root {α : Type} {roots : α → Prop}
    {rule : List α → α → Prop}
    (nonemptyRule : ∀ premises p, rule premises p → ∃ q, q ∈ premises)
    {p} (proof : Derives roots rule p) : ∃ q, roots q := by
  induction proof with
  | root hp => exact ⟨_, hp⟩
  | step premises hr _ ih =>
    obtain ⟨q, hq⟩ := nonemptyRule premises _ hr
    exact ih q hq

def cycleRule (premises : List Bool) (p : Bool) : Prop :=
  premises = [!p]

theorem ungrounded_cycle (p : Bool) :
    ¬ Derives (fun _ => False) cycleRule p := by
  intro proof
  have nonemptyRule : ∀ premises p, cycleRule premises p → ∃ q, q ∈ premises := by
    intro premises p hr
    unfold cycleRule at hr
    subst premises
    exact ⟨!p, by simp⟩
  obtain ⟨_, impossible⟩ := reaches_root nonemptyRule proof
  exact impossible

def axiomRule (premises : List Bool) (p : Bool) : Prop :=
  premises = [] ∧ p = true

theorem empty_rule_control : Derives (fun _ => False) axiomRule true := by
  exact .step [] ⟨rfl, rfl⟩ (by simp)

abbrev FiniteRules := List (List Nat × Nat)

def listedRule (rules : FiniteRules) (premises : List Nat) (conclusion : Nat) : Prop :=
  (premises, conclusion) ∈ rules

def forward (rules : FiniteRules) : Nat → List Nat → List Nat
  | 0, roots => roots
  | fuel + 1, roots =>
    let known := forward rules fuel roots
    known ++ rules.filterMap (fun (premises, conclusion) =>
      if premises.all known.contains then some conclusion else none)

theorem forward_sound (roots : List Nat) (rules : FiniteRules) (fuel : Nat) {p : Nat}
    (hp : p ∈ forward rules fuel roots) :
    Derives (· ∈ roots) (listedRule rules) p := by
  induction fuel generalizing p with
  | zero => exact .root hp
  | succ fuel ih =>
    simp only [forward, List.mem_append, List.mem_filterMap] at hp
    rcases hp with known | ⟨⟨premises, conclusion⟩, inRules, hp⟩
    · exact ih known
    · split at hp
      next allKnown =>
        simp only [Option.some.injEq] at hp
        subst p
        exact .step premises inRules (fun q hq => ih
          (List.contains_iff_mem.mp (List.all_eq_true.mp allKnown q hq)))
      next => contradiction

theorem closed_contains_derivation (roots closed : List Nat) (rules : FiniteRules)
    (includeRoots : roots.all closed.contains = true)
    (closedUnderRules : rules.all (fun (premises, conclusion) =>
      !premises.all closed.contains || closed.contains conclusion) = true)
    {p : Nat} (proof : Derives (· ∈ roots) (listedRule rules) p) : p ∈ closed := by
  apply List.contains_iff_mem.mp
  induction proof with
  | root hp => exact List.all_eq_true.mp includeRoots _ hp
  | step premises rule _ ih =>
    have allKnown : premises.all closed.contains = true := List.all_eq_true.mpr ih
    have stepOK := List.all_eq_true.mp closedUnderRules _ rule
    simpa [allKnown] using stepOK

#print axioms adding_derived_lemmas
#print axioms reaches_root
#print axioms ungrounded_cycle

end Agrippa
