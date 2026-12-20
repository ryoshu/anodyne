import Kant.KroyJointPermissions
import Kant.KroyUnaryModels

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

def system : ModelSystem World := UnaryModels.system World.color

theorem system_conditions : system.Conditions := UnaryModels.system_conditions World.color

theorem system_decides (w : World) (p : Formula 0) :
    system.member w p ∨ system.member w (.neg p) :=
  UnaryModels.system_decides World.color w p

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
  apply (UnaryModels.member_renamed World.color f inv (fun w => pullback w f fixed)
    (pullback_involutive f fixed inv) (fun _ _ => rfl) (pullback v f fixed) p).mpr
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
